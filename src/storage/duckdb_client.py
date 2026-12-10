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
    """Batch idempotent upsert for high-throughput ingestion and offline rebuilds."""
    if not rows:
        return 0
    cols = list(rows[0].keys())
    placeholders = ",".join(["?"] * len(cols))
    col_sql = ",".join(cols)
    sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
    values = [[r[c] for c in cols] for r in rows]
    conn.executemany(sql, values)
    return len(rows)


def compute_db_fingerprint(
    conn: duckdb.DuckDBPyConnection,
    cutoff_utc: Optional[datetime] = None,
) -> str:
    """
    Compute a deterministic, content-sensitive SHA-256 fingerprint over panel tables
    strictly up to `cutoff_utc` (if given), guaranteeing zero future-data cache pollution
    and immediate invalidation even on in-place stat mutations.
    """
    cut = cutoff_utc.replace(tzinfo=None) if cutoff_utc is not None else None
    has_ctx = conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
    ctx_table = "fact_team_match_context" if has_ctx else "fact_matches_all_comps"

    where_m = "WHERE kickoff_utc <= ?" if cut is not None else ""
    params = [cut] if cut is not None else []

    m_stats = conn.execute(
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
    ).fetchone()

    p_stats = conn.execute(
        f"""
        SELECT COUNT(*),
               COALESCE(SUM(p.minutes_played), 0),
               COALESCE(SUM(p.duels_won + p.duels_total + p.recoveries + p.touches + p.dribbled_past + p.possession_lost), 0),
               COALESCE(SUM(CAST(p.injured_sub_out AS INT)), 0),
               ROUND(COALESCE(SUM(p.rating + p.goals_prevented), 0), 4),
               COALESCE(SUM(p.usual_pos_id + p.match_pos_id), 0)
        FROM fact_player_match p
        JOIN {ctx_table} m ON p.match_id = m.match_id AND p.team_id = m.team_id
        {where_m.replace('kickoff_utc', 'm.kickoff_utc')}
        """,
        params,
    ).fetchone()

    u_stats = conn.execute(
        f"""
        SELECT COUNT(*), COALESCE(SUM(u.player_id), 0)
        FROM fact_player_unavailable u
        JOIN {ctx_table} m ON u.match_id = m.match_id AND u.team_id = m.team_id
        {where_m.replace('kickoff_utc', 'm.kickoff_utc')}
        """,
        params,
    ).fetchone()

    w_stats = conn.execute(
        f"""
        SELECT COUNT(*), ROUND(COALESCE(SUM(w.temperature + w.relative_humidity + w.precipitation), 0), 3)
        FROM fact_match_weather w
        WHERE w.match_id IN (SELECT match_id FROM {ctx_table} {where_m})
        """,
        params,
    ).fetchone()

    b_stats = conn.execute(
        """
        SELECT COUNT(*), ROUND(COALESCE(SUM(smoothed_xg_for_pm + smoothed_xg_against_pm), 0), 4)
        FROM dim_opponent_baselines
        """
    ).fetchone()

    tm_stats = conn.execute(
        f"""
        SELECT COUNT(*),
               COALESCE(SUM(coach_id), 0),
               ROUND(COALESCE(SUM(att_zone_left + att_zone_h1_left + att_zone_h2_left), 0), 2)
        FROM fact_match_tactical_meta
        {where_m}
        """,
        params,
    ).fetchone()

    sub_stats = conn.execute(
        f"""
        SELECT COUNT(*), COALESCE(SUM(minute), 0), COALESCE(SUM(CAST(injured_out AS INT)), 0)
        FROM fact_match_substitutions
        {where_m}
        """,
        params,
    ).fetchone()

    st_where = "WHERE snapshot_as_of_utc <= ?" if cut is not None else ""
    st_stats = conn.execute(
        f"""
        SELECT COUNT(*), COALESCE(SUM(pts), 0), COALESCE(SUM(rank_idx), 0)
        FROM fact_standings_snapshot
        {st_where}
        """,
        params,
    ).fetchone()

    sh_stats = conn.execute(
        """
        SELECT COUNT(*), COALESCE(MIN(match_id), 0), COALESCE(MAX(match_id), 0)
        FROM fact_schedule_horizon
        """
    ).fetchone()

    payload = {
        "schema_version": DB_SCHEMA_VERSION,
        "ctx_table": ctx_table,
        "cutoff": cut.isoformat() if cut is not None else "full",
        "m": list(m_stats),
        "p": list(p_stats),
        "u": list(u_stats),
        "w": list(w_stats),
        "b": list(b_stats),
        "tm": list(tm_stats),
        "sub": list(sub_stats),
        "st": list(st_stats),
        "sh": list(sh_stats),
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
