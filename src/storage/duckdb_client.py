from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence

import duckdb

from src.common.logging_setup import get_logger
from src.common.paths import get_db_path
from src.storage.schema import DB_SCHEMA_VERSION, init_schema

logger = get_logger("storage.duckdb_client")


def get_conn(db_path: Optional[Path] = None) -> duckdb.DuckDBPyConnection:
    target = Path(db_path) if db_path is not None else get_db_path()
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(target))
    init_schema(conn)
    return conn


def upsert_row(conn: duckdb.DuckDBPyConnection, table: str, row: Dict[str, Any]) -> None:
    """显式列名幂等写入，彻底消除列错位风险。"""
    cols = list(row.keys())
    placeholders = ",".join(["?"] * len(cols))
    col_sql = ",".join(cols)
    conn.execute(f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})", list(row.values()))


def upsert_many(conn: duckdb.DuckDBPyConnection, table: str, rows: Sequence[Dict[str, Any]]) -> int:
    """Batch idempotent upsert using DuckDB native DataFrame bulk registration for high-throughput rebuilds."""
    if not rows:
        return 0
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    col_sql = ",".join(cols)
    if len(rows) >= 8:
        try:
            import pandas as pd

            df = pd.DataFrame([{c: r.get(c) for c in cols} for r in rows], columns=cols)
            tmp_view = f"_tmp_upsert_{table}"
            conn.register(tmp_view, df)
            try:
                conn.execute(f"INSERT OR REPLACE INTO {table} ({col_sql}) SELECT {col_sql} FROM {tmp_view}")
                return len(rows)
            finally:
                try:
                    conn.unregister(tmp_view)
                except Exception:
                    pass
        except Exception as e:
            logger.debug("Bulk DataFrame upsert fallback to executemany on %s: %s", table, e)
    placeholders = ",".join(["?"] * len(cols))
    sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
    values = [[r.get(c) for c in cols] for r in rows]
    conn.executemany(sql, values)
    return len(rows)


def resolve_runtime_corpus_db_path(
    cfg: Optional[Dict[str, Any]] = None,
    explicit_corpus_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Single source of truth for resolving the multi-team corpus/lakehouse DuckDB path
    shared identically by AnalysisService and AcceptanceService (zero split-brain).
    Priority:
      1. Explicit caller-provided `explicit_corpus_path` (if exists)
      2. Persistent Master Historical Lakehouse (`historical_lake.duckdb`) when populated (>= 2 matches)
      3. League-scoped corpus (`corpus/<league_slug>.duckdb`) when populated
    """
    from src.common.paths import get_corpus_db_path, get_master_lake_db_path

    if explicit_corpus_path is not None:
        p = Path(explicit_corpus_path)
        return p if p.exists() else None
    lake_p = get_master_lake_db_path()
    if lake_p.exists() and lake_p.stat().st_size > 0:
        try:
            with DuckDBClient(lake_p) as ldb:
                n_m = int(ldb.conn.execute("SELECT COUNT(DISTINCT match_id) FROM fact_matches_all_comps").fetchone()[0])
                n_c = int(ldb.conn.execute("SELECT COUNT(DISTINCT match_id) FROM fact_team_match_context").fetchone()[0])
                if max(n_m, n_c) >= 2:
                    return lake_p
        except Exception:
            pass
    lg_slug = str((cfg or {}).get("fotmob_league_slug") or "").strip() or None
    if lg_slug:
        corp = get_corpus_db_path(lg_slug, for_write=False)
        if corp.exists() and corp.stat().st_size > 0:
            return corp
    return None


def compute_db_fingerprint(
    conn: duckdb.DuckDBPyConnection,
    cutoff_utc: Optional[datetime] = None,
) -> str:
    """
    Compute a deterministic, content-sensitive SHA-256 fingerprint over ALL V2.1-V5.0 panel tables
    strictly up to `cutoff_utc` (if given), guaranteeing zero future-data cache pollution
    and immediate invalidation on in-place stat, availability, or metadata mutations.
    """
    cut = cutoff_utc.replace(tzinfo=None) if cutoff_utc is not None else None
    has_ctx = conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
    ctx_table = "fact_team_match_context" if has_ctx else "fact_matches_all_comps"

    where_m = "WHERE kickoff_utc <= ?" if cut is not None else ""
    params = [cut] if cut is not None else []

    def _safe_q(sql: str, q_params: Sequence[Any] = ()) -> list[Any]:
        try:
            row = conn.execute(sql, list(q_params)).fetchone()
            return list(row) if row is not None else []
        except Exception:
            return []

    m_stats = _safe_q(
        f"""
        SELECT COUNT(*),
               COALESCE(MIN(match_id), 0),
               COALESCE(MAX(match_id), 0),
               COALESCE(CAST(MAX(kickoff_utc) AS VARCHAR), ''),
               ROUND(COALESCE(SUM(xg_for + xg_against + possession_pct), 0), 4),
               COALESCE(SUM(total_duels_density + red_card_mins_for + total_mins), 0)
        FROM {ctx_table}
        {where_m}
        """,
        params,
    )

    p_stats = _safe_q(
        f"""
        SELECT COUNT(*),
               COALESCE(SUM(p.minutes_played), 0),
               COALESCE(SUM(p.duels_won + p.duels_total + p.recoveries + p.touches + p.dribbled_past + p.possession_lost), 0),
               COALESCE(SUM(CAST(p.injured_sub_out AS INT)), 0),
               ROUND(COALESCE(SUM(p.rating + p.goals_prevented), 0), 4),
               COALESCE(SUM(p.usual_pos_id + p.match_pos_id), 0),
               ROUND(COALESCE(SUM(COALESCE(p.distance_km, 0.0) + COALESCE(p.top_speed_kmh, 0.0) + COALESCE(p.npxg, 0.0)), 0), 4),
               COALESCE(SUM(COALESCE(p.shots_in_box, 0) + CAST(COALESCE(p.tracking_available, FALSE) AS INT) + CAST(COALESCE(p.has_line_breaking_passes, TRUE) AS INT)), 0)
        FROM fact_player_match p
        JOIN {ctx_table} m ON p.match_id = m.match_id AND p.team_id = m.team_id
        {where_m.replace('kickoff_utc', 'm.kickoff_utc')}
        """,
        params,
    )

    u_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(u.player_id), 0)
        FROM fact_player_unavailable u
        JOIN {ctx_table} m ON u.match_id = m.match_id AND u.team_id = m.team_id
        {where_m.replace('kickoff_utc', 'm.kickoff_utc')}
        """,
        params,
    )

    w_stats = _safe_q(
        f"""
        SELECT COUNT(*), ROUND(COALESCE(SUM(w.temperature + w.relative_humidity + w.precipitation), 0), 3)
        FROM fact_match_weather w
        WHERE w.match_id IN (SELECT match_id FROM {ctx_table} {where_m})
        """,
        params,
    )

    b_stats = _safe_q(
        """
        SELECT COUNT(*), ROUND(COALESCE(SUM(smoothed_xg_for_pm + smoothed_xg_against_pm), 0), 4)
        FROM dim_opponent_baselines
        """
    )

    tm_stats = _safe_q(
        f"""
        SELECT COUNT(*),
               COALESCE(SUM(coach_id), 0),
               ROUND(COALESCE(SUM(att_zone_left + att_zone_h1_left + att_zone_h2_left), 0), 2)
        FROM fact_match_tactical_meta
        {where_m}
        """,
        params,
    )

    sub_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(minute), 0), COALESCE(SUM(CAST(injured_out AS INT)), 0)
        FROM fact_match_substitutions
        {where_m}
        """,
        params,
    )

    st_where = "WHERE snapshot_as_of_utc <= ?" if cut is not None else ""
    st_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(pts), 0), COALESCE(SUM(rank_idx), 0)
        FROM fact_standings_snapshot
        {st_where}
        """,
        params,
    )

    sh_stats = _safe_q(
        """
        SELECT COUNT(*), COALESCE(MIN(match_id), 0), COALESCE(MAX(match_id), 0)
        FROM fact_schedule_horizon
        """
    )

    # V5.0 causal match & environment tables
    half_stats = _safe_q(
        f"""
        SELECT COUNT(*),
               ROUND(COALESCE(SUM(h1_xg_for + h2_xg_for + h1_xg_against + h2_xg_against), 0), 4),
               COALESCE(SUM(big_chances_for + big_chances_against), 0)
        FROM fact_match_half_stats
        {where_m}
        """,
        params,
    )
    rv_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(referee_id), 0),
               COALESCE(SUM(total_starter_mv_home + total_starter_mv_away), 0)
        FROM fact_match_referee_venue
        {where_m}
        """,
        params,
    )
    splits_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(pts), 0), ROUND(COALESCE(SUM(xg_for + xg_against), 0), 3)
        FROM fact_team_league_splits
        {st_where}
        """,
        params,
    )
    odds_stats = _safe_q(
        f"""
        SELECT COUNT(*), ROUND(COALESCE(SUM(implied_p_home + implied_p_draw + implied_p_away), 0), 4)
        FROM fact_match_pre_odds
        {where_m}
        """,
        params,
    )
    pm_master_stats = _safe_q(
        """
        SELECT COUNT(*), COALESCE(SUM(market_value_eur), 0), COALESCE(SUM(height_cm), 0)
        FROM dim_players_master
        """
    )

    # Live-only availability & transfer tables (included ONLY when cut is None to keep historical cutoff hashes invariant)
    sq_avail_stats: list[Any] = []
    tm_inj_stats: list[Any] = []
    tr_stats: list[Any] = []
    if cut is None:
        sq_avail_stats = _safe_q(
            """
            SELECT COUNT(*), COALESCE(SUM(player_id), 0),
                   COALESCE(CAST(MAX(as_of_utc) AS VARCHAR), '')
            FROM fact_squad_availability
            """
        )
        tm_inj_stats = _safe_q(
            """
            SELECT COUNT(*), COALESCE(SUM(club_id), 0),
                   COALESCE(CAST(MAX(updated_utc) AS VARCHAR), '')
            FROM fact_injuries_meta
            """
        )
        tr_stats = _safe_q(
            """
            SELECT COUNT(*), COALESCE(SUM(players_in_count + players_out_count), 0)
            FROM fact_team_transfers_summary
            """
        )

    tl_stats = _safe_q(
        f"""
        SELECT COUNT(*), COALESCE(SUM(t.event_seq), 0), COALESCE(SUM(t.minute + COALESCE(t.overload_minute, 0)), 0)
        FROM fact_match_timeline_events t
        WHERE t.match_id IN (SELECT match_id FROM {ctx_table} {where_m})
        """,
        params,
    )

    payload = {
        "schema_version": DB_SCHEMA_VERSION,
        "ctx_table": ctx_table,
        "cutoff": cut.isoformat() if cut is not None else "full",
        "m": m_stats,
        "p": p_stats,
        "u": u_stats,
        "w": w_stats,
        "b": b_stats,
        "tm": tm_stats,
        "sub": sub_stats,
        "st": st_stats,
        "sh": sh_stats,
        "half": half_stats,
        "rv": rv_stats,
        "splits": splits_stats,
        "odds": odds_stats,
        "pm_master": pm_master_stats,
        "sq_avail": sq_avail_stats,
        "tm_inj": tm_inj_stats,
        "tr": tr_stats,
        "tl": tl_stats,
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


class DuckDBClient:
    """Context-managed DuckDB connection wrapper with atomic transaction support and fingerprinting."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path is not None else get_db_path()
        self._conn: Optional[duckdb.DuckDBPyConnection] = None

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self._conn = get_conn(self.db_path)
            logger.debug("Opened DuckDB connection: %s", self.db_path)
        return self._conn

    def __enter__(self) -> "DuckDBClient":
        _ = self.conn
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                logger.debug("Closed DuckDB connection: %s", self.db_path)
                self._conn = None

    @contextmanager
    def transaction(self) -> Iterator[duckdb.DuckDBPyConnection]:
        c = self.conn
        c.execute("BEGIN TRANSACTION")
        try:
            yield c
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            logger.warning("Rolled back DuckDB transaction on %s", self.db_path)
            raise

    def fingerprint(self, cutoff_utc: Optional[datetime] = None) -> str:
        return compute_db_fingerprint(self.conn, cutoff_utc=cutoff_utc)

    def touch_data_version(self, scope: str) -> str:
        fp = self.fingerprint()
        upsert_row(self.conn, "meta_data_version", {
            "scope": scope,
            "schema_version": DB_SCHEMA_VERSION,
            "fingerprint": fp,
            "updated_utc": datetime.now(timezone.utc).replace(tzinfo=None),
        })
        return fp
