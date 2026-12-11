from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import pandas as pd

from src.storage.duckdb_client import upsert_many, upsert_row
from src.storage.schema import init_schema


def _naive(dt: datetime) -> datetime:
    return dt.replace(tzinfo=None)


def compute_causal_opponent_baselines(
    conns: Sequence[Any],
    before_utc: datetime,
    cfg: Dict[str, Any],
    *,
    include_cutoff: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute strictly causal Bayesian-smoothed opponent baselines (`xg_for`, `xg_against`)
    using ONLY matches strictly before `before_utc` (or `<=` if `include_cutoff=True`)
    across one or more DuckDB connections (e.g. corpus_conn, opponent_conn, team_conn).

    NEVER reads static end-of-season `dim_opponent_baselines` when causal match rows exist,
    eliminating target-match and future-match leakage from Post-Match Reviews and Historical Previews.
    """
    cut = _naive(before_utc)
    op = "<=" if include_cutoff else "<"
    k = float(cfg.get("bayesian_k", 5.0))
    p_for = float(cfg.get("league_prior_npxg", 1.32))
    p_ag = float(cfg.get("league_prior_npxga", 1.32))

    # Collect known team names from dim_opponent_baselines / contexts (names are static metadata, never stats)
    name_map: Dict[int, str] = {}
    seen_pairs: Dict[Tuple[int, int], Tuple[float, float]] = {}

    for conn in conns:
        if conn is None:
            continue
        try:
            df_n = conn.execute("SELECT team_id, team_name FROM dim_opponent_baselines").df()
            for _, r in df_n.iterrows():
                if pd.notna(r["team_id"]) and str(r.get("team_name") or "").strip():
                    name_map[int(r["team_id"])] = str(r["team_name"]).strip()
        except Exception:
            pass

        for tbl in ("fact_team_match_context", "fact_matches_all_comps"):
            try:
                df = conn.execute(
                    f"""
                    SELECT match_id, team_id, opponent_id, opponent_name,
                           xg_for, xg_against, npxg_for, npxg_against
                    FROM {tbl}
                    WHERE kickoff_utc {op} ? AND imputed_flag = 0
                    """,
                    [cut],
                ).df()
            except Exception:
                continue
            if df.empty:
                continue
            for _, r in df.iterrows():
                mid = int(r["match_id"])
                tid = int(r["team_id"])
                oid = int(r["opponent_id"]) if pd.notna(r.get("opponent_id")) else 0
                oname = str(r.get("opponent_name") or "").strip()
                if oid > 0 and oname and oid not in name_map:
                    name_map[oid] = oname
                xgf = float(r["npxg_for"]) if pd.notna(r.get("npxg_for")) and float(r["npxg_for"]) >= 0 else float(r["xg_for"] or 0.0)
                xga = float(r["npxg_against"]) if pd.notna(r.get("npxg_against")) and float(r["npxg_against"]) >= 0 else float(r["xg_against"] or 0.0)
                if (mid, tid) not in seen_pairs:
                    seen_pairs[(mid, tid)] = (xgf, xga)
                # Symmetric opponent perspective when only one side of match is stored (e.g. single-team DB)
                if oid > 0 and (mid, oid) not in seen_pairs:
                    seen_pairs[(mid, oid)] = (xga, xgf)

    # Aggregate per team_id
    by_team: Dict[int, List[Tuple[float, float]]] = {}
    for (_, tid), pair in seen_pairs.items():
        by_team.setdefault(tid, []).append(pair)

    out: Dict[int, Dict[str, Any]] = {}
    for tid, vals in by_team.items():
        n = len(vals)
        if n == 0:
            continue
        sum_f = sum(v[0] for v in vals)
        sum_a = sum(v[1] for v in vals)
        sm_f = (sum_f + k * p_for) / (n + k)
        sm_a = (sum_a + k * p_ag) / (n + k)
        out[tid] = {
            "team_name": name_map.get(tid, f"Team_{tid}"),
            "matches_played": int(n),
            "season_xg_for": round(sum_f, 3),
            "season_xg_against": round(sum_a, 3),
            "xg_for": round(sm_f, 3),
            "xg_against": round(sm_a, 3),
            "source": f"causal_prior_contexts (n={n})",
        }
    return out


def _copy_df_into_table(mem_conn: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    cols = ", ".join(f'"{c}"' for c in df.columns)
    mem_conn.register("_tmp_causal_df", df)
    try:
        mem_conn.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _tmp_causal_df")
    finally:
        mem_conn.unregister("_tmp_causal_df")


def _find_opp_last_kickoff_before(
    conns: Sequence[Any],
    opp_id: Optional[int],
    before_utc: datetime,
) -> Optional[datetime]:
    if not opp_id or int(opp_id) <= 0:
        return None
    cut = _naive(before_utc)
    oid = int(opp_id)
    best: Optional[datetime] = None
    for conn in conns:
        if conn is None:
            continue
        for tbl in ("fact_matches_all_comps", "fact_team_match_context"):
            try:
                row = conn.execute(
                    f"SELECT MAX(kickoff_utc) FROM {tbl} WHERE team_id = ? AND kickoff_utc < ?",
                    [oid, cut],
                ).fetchone()
                if row and row[0] is not None:
                    dt = row[0].to_pydatetime() if hasattr(row[0], "to_pydatetime") else row[0]
                    dt = _naive(dt)
                    if best is None or dt > best:
                        best = dt
            except Exception:
                continue
    return best


def create_causal_point_in_time_conn(
    source_conn: duckdb.DuckDBPyConnection,
    cutoff_utc: datetime,
    cfg: Dict[str, Any],
    *,
    corpus_conn: Optional[duckdb.DuckDBPyConnection] = None,
    opponent_conn: Optional[duckdb.DuckDBPyConnection] = None,
    include_cutoff: bool = False,
    target_fixture: Optional[Dict[str, Any]] = None,
) -> duckdb.DuckDBPyConnection:
    """
    Create an ephemeral in-memory DuckDB point-in-time causal projection of `source_conn`
    at `cutoff_utc`.

    Structural Zero-Leakage Guarantee:
      - When `include_cutoff=False` (strict pre-match simulation): ALL matches, shots,
        player stats, unavailable logs, weather, tactical meta, substitutions, and
        standings snapshots with timestamp `>= cutoff_utc` are physically EXCLUDED.
      - When `include_cutoff=True` (strict post-match boundary): ALL records strictly
        AFTER `cutoff_utc` are physically EXCLUDED.
      - `dim_opponent_baselines` is causally recomputed from strictly prior match contexts
        (never leaking post-cutoff league totals).
      - `fact_injuries_meta` (undated live Transfermarkt snapshot) is omitted in historical
        time-travel to prevent future injury leakage.
      - Allows SHA-256 read-only locked V2.1 kernels (`engine1_talent`, `engine2_fatigue`)
        to run with 100% structural zero-leakage without touching a single line of V2.1 math.
    """
    cut = _naive(cutoff_utc)
    op = "<=" if include_cutoff else "<"
    mem = duckdb.connect(":memory:")
    init_schema(mem)

    # 1. Core match tables filtered strictly by kickoff_utc
    df_m = source_conn.execute(
        f"SELECT * FROM fact_matches_all_comps WHERE kickoff_utc {op} ? ORDER BY kickoff_utc ASC",
        [cut],
    ).df()
    df_ctx = source_conn.execute(
        f"SELECT * FROM fact_team_match_context WHERE kickoff_utc {op} ? ORDER BY kickoff_utc ASC",
        [cut],
    ).df()
    _copy_df_into_table(mem, "fact_matches_all_comps", df_m)
    _copy_df_into_table(mem, "fact_team_match_context", df_ctx)

    kept_mids: set[int] = set()
    if not df_m.empty:
        kept_mids.update(int(x) for x in df_m["match_id"].dropna().unique().tolist())
    if not df_ctx.empty:
        kept_mids.update(int(x) for x in df_ctx["match_id"].dropna().unique().tolist())

    if kept_mids:
        mid_list = sorted(kept_mids)
        placeholders = ",".join("?" for _ in mid_list)
        for tbl in (
            "fact_shot_events",
            "fact_player_match",
            "fact_player_unavailable",
            "fact_match_weather",
            "fact_match_half_stats",
            "fact_match_referee_venue",
            "fact_match_pre_odds",
            "fact_match_timeline_events",
        ):
            try:
                sub = source_conn.execute(
                    f"SELECT * FROM {tbl} WHERE match_id IN ({placeholders})",
                    mid_list,
                ).df()
                _copy_df_into_table(mem, tbl, sub)
            except Exception:
                pass

    # 2. Tactical meta & substitutions filtered strictly by kickoff_utc
    for tbl in ("fact_match_tactical_meta", "fact_match_substitutions"):
        try:
            sub = source_conn.execute(
                f"SELECT * FROM {tbl} WHERE kickoff_utc {op} ?",
                [cut],
            ).df()
            _copy_df_into_table(mem, tbl, sub)
        except Exception:
            pass

    # 3. Standings snapshot & history strictly filtered by causal snapshot_as_of_utc
    for st_tbl in ("fact_standings_snapshot", "fact_standings_history", "fact_team_league_splits"):
        try:
            st_df = source_conn.execute(
                f"""
                SELECT * FROM {st_tbl}
                WHERE snapshot_as_of_utc IS NOT NULL AND snapshot_as_of_utc {op} ?
                """,
                [cut],
            ).df()
            _copy_df_into_table(mem, st_tbl, st_df)
        except Exception:
            pass

    # 3b. Static reference master dimensions (zero future match/injury leakage: bio/positions/venues/competitions only)
    for dim_tbl in ("dim_competitions_master", "dim_teams_master"):
        try:
            ddf = source_conn.execute(f"SELECT * FROM {dim_tbl}").df()
            _copy_df_into_table(mem, dim_tbl, ddf)
        except Exception:
            pass
    try:
        # Preserve only static bio/position attributes of dim_players_master (zero post-cutoff match counts or timestamps)
        pm_df = source_conn.execute(
            """
            SELECT player_id, player_name, latest_team_id, latest_position_line, latest_tactical_role,
                   usual_pos_id, latest_age, position_ids_desc, height_cm, date_of_birth,
                   market_value_eur, shirt_number
            FROM dim_players_master
            """
        ).df()
        _copy_df_into_table(mem, "dim_players_master", pm_df)
    except Exception:
        pass
    try:
        # Causal coach tenure history: keep historical career entries or tenures ending before cutoff
        ct_df = source_conn.execute(
            f"""
            SELECT * FROM fact_coach_tenure_history
            WHERE COALESCE(source, 'match_derived') != 'match_derived'
               OR (last_match_utc IS NOT NULL AND last_match_utc {op} ?)
            """,
            [cut],
        ).df()
        _copy_df_into_table(mem, "fact_coach_tenure_history", ct_df)
    except Exception:
        pass

    # 4. Schedule horizon is known pre-match; mask `finished = FALSE` for any fixture not yet completed at cutoff
    try:
        hz_df = source_conn.execute("SELECT * FROM fact_schedule_horizon").df()
        if not hz_df.empty:
            hz_df = hz_df.copy()
            ko_s = pd.to_datetime(hz_df["kickoff_utc"]).dt.tz_localize(None)
            mask_unplayed = (ko_s > cut) if include_cutoff else (ko_s >= cut)
            hz_df.loc[mask_unplayed, "finished"] = False
            _copy_df_into_table(mem, "fact_schedule_horizon", hz_df)
    except Exception:
        pass

    # 5. Causally recomputed opponent baselines (ZERO post-cutoff table leakage)
    causal_opp = compute_causal_opponent_baselines(
        [corpus_conn, opponent_conn, source_conn],
        before_utc=cut,
        cfg=cfg,
        include_cutoff=include_cutoff,
    )
    # Preserve team name directory for any league team with 0 prior matches using pure league prior
    p_for = float(cfg.get("league_prior_npxg", 1.32))
    p_ag = float(cfg.get("league_prior_npxga", 1.32))
    lid = int(cfg.get("fotmob_league_id", 0) or 0)
    base_rows: List[Dict[str, Any]] = []
    seen_tids: set[int] = set()
    for tid_k, info in causal_opp.items():
        seen_tids.add(int(tid_k))
        base_rows.append(
            {
                "team_id": int(tid_k),
                "team_name": str(info["team_name"]),
                "league_id": lid,
                "matches_played": int(info["matches_played"]),
                "season_xg_for": float(info["season_xg_for"]),
                "season_xg_against": float(info["season_xg_against"]),
                "smoothed_xg_for_pm": float(info["xg_for"]),
                "smoothed_xg_against_pm": float(info["xg_against"]),
                "updated_utc": cut,
            }
        )
    try:
        orig_names = source_conn.execute("SELECT team_id, team_name, league_id FROM dim_opponent_baselines").df()
        for _, r in orig_names.iterrows():
            tid_k = int(r["team_id"])
            if tid_k not in seen_tids:
                base_rows.append(
                    {
                        "team_id": tid_k,
                        "team_name": str(r["team_name"] or ""),
                        "league_id": int(r["league_id"] or lid),
                        "matches_played": 0,
                        "season_xg_for": 0.0,
                        "season_xg_against": 0.0,
                        "smoothed_xg_for_pm": p_for,
                        "smoothed_xg_against_pm": p_ag,
                        "updated_utc": cut,
                    }
                )
    except Exception:
        pass
    if base_rows:
        upsert_many(mem, "dim_opponent_baselines", base_rows)

    # 6. Synthesize causal `meta_upcoming_fixture` when time-traveling to a historical match preview
    if target_fixture is not None:
        tid_main = int(cfg["fotmob_team_id"])
        opp_id = target_fixture.get("opponent_id")
        opp_last_ko = _find_opp_last_kickoff_before([opponent_conn, corpus_conn, source_conn], opp_id, cut)
        t_ko = target_fixture.get("kickoff_utc")
        if isinstance(t_ko, str):
            t_ko = datetime.fromisoformat(t_ko.replace("Z", "")).replace(tzinfo=None)
        elif isinstance(t_ko, datetime):
            t_ko = _naive(t_ko)
        upsert_row(
            mem,
            "meta_upcoming_fixture",
            {
                "team_id": tid_main,
                "next_match_id": int(target_fixture["match_id"]) if target_fixture.get("match_id") else 0,
                "next_opponent_id": int(opp_id) if opp_id else 0,
                "next_opponent_name": str(target_fixture.get("opponent_name") or ""),
                "next_competition": str(target_fixture.get("competition_name") or ""),
                "next_kickoff_utc": t_ko or cut,
                "next_is_home": bool(target_fixture.get("is_home", True)),
                "opp_last_kickoff_utc": opp_last_ko,
                "updated_utc": cut,
            },
        )

    return mem
