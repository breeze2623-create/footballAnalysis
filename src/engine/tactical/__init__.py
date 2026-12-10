from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from src.common.logging_setup import get_logger
from src.contracts.engine_protocol import EngineRequest, FactorContribution
from src.engine.tactical.backtest import run_tactical_walk_forward_backtest
from src.engine.tactical.coach_profiler import build_coach_tactical_profile, formation_family
from src.engine.tactical.cross_matchup import build_cross_matchup_state
from src.engine.tactical.drift_audit import build_post_match_tactical_drift, decompose_player_two_stage_delta
from src.engine.tactical.environment import build_environment_context
from src.storage.repositories import StorageFacade

logger = get_logger("engine.tactical")


def _parse_dt(val: Any) -> Optional[datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    try:
        return pd.to_datetime(val).to_pydatetime().replace(tzinfo=None)
    except Exception:
        return None


def _resolve_target_competition_id(
    conn,
    team_id: int,
    target_match_id: Optional[int],
    comp_id_req: Optional[int],
    comp_name_req: str,
    cfg: Dict[str, Any],
) -> int:
    if comp_id_req and int(comp_id_req) > 0:
        return int(comp_id_req)
    store = StorageFacade(conn)
    if target_match_id:
        tm = store.tactical.get_match_tactical_meta(int(target_match_id), team_id=team_id)
        if not tm.empty and int(tm.iloc[0]["competition_id"]) > 0:
            return int(tm.iloc[0]["competition_id"])
        cid_sh = store.environment.get_match_competition_id(team_id, int(target_match_id))
        if cid_sh > 0:
            return cid_sh
    cname = str(comp_name_req or "").lower()
    if "europa" in cname:
        return 73
    if "champions" in cname:
        return 42
    if "conference" in cname:
        return 10216
    if "premier" in cname:
        return 47
    return int(cfg.get("fotmob_league_id", 55))


def run_engine3_tactical(
    conn,
    cfg: Dict[str, Any],
    request: EngineRequest,
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    opponent_conn=None,
    review_opponent_conn=None,
    corpus_conn=None,
) -> Dict[str, Any]:
    """
    Unified Pass 1 entrypoint for Engine 3 (Coach + Environment + Bidirectional Cross-Matchup + Post-Match Drift).
    Called automatically by `EngineCoordinator`; returns pure domain payload, active capabilities, and factors.
    """
    tid = int(cfg["fotmob_team_id"])
    our_name = str(cfg.get("team_name") or "")
    store = StorageFacade(conn)
    up = (engine2 or {}).get("upcoming_schedule") or {}

    capabilities: Set[str] = set()
    factors: List[FactorContribution] = []

    # 1. Pre-match / preview tactical & environment bundle
    # When scenario == "post_match", lock ALL pre-match Engine 3 priors strictly to `< reviewed_match.kickoff_utc`
    # so zero data from the reviewed match (or any subsequent match) can contaminate review["engine3_tactical"].
    rev_row = None
    if request.scenario in ("full_suite", "post_match"):
        df_m_rev = store.matches.get_team_matches(tid, ascending=True)
        if not df_m_rev.empty:
            if request.match_id is not None:
                m_sub = df_m_rev[df_m_rev["match_id"].astype(int) == int(request.match_id)]
                if not m_sub.empty:
                    rev_row = m_sub.iloc[0]
            else:
                rev_row = df_m_rev.iloc[-1]

    df_up = store.matches.get_upcoming_fixture(tid)
    up_row = df_up.iloc[0] if not df_up.empty else None
    up_opp_id = int(up_row["next_opponent_id"]) if (up_row is not None and pd.notna(up_row.get("next_opponent_id"))) else None
    up_mid = int(up_row["next_match_id"]) if (up_row is not None and pd.notna(up_row.get("next_match_id")) and int(up_row["next_match_id"]) > 0) else None
    up_opp_name = str(up_row["next_opponent_name"] or "") if up_row is not None else ""
    up_comp_name = str(up_row["next_competition"] or "") if up_row is not None else ""
    up_ko = _parse_dt(up_row["next_kickoff_utc"]) if (up_row is not None and pd.notna(up_row.get("next_kickoff_utc"))) else None

    if request.scenario == "post_match" and rev_row is not None:
        from datetime import timedelta

        prev_opp_id = int(rev_row["opponent_id"]) if pd.notna(rev_row.get("opponent_id")) else None
        prev_opp_name = str(rev_row.get("opponent_name") or "")
        prev_ko = _parse_dt(rev_row["kickoff_utc"])
        prev_mid = int(rev_row["match_id"])
        prev_comp_name = str(rev_row.get("competition") or "")
        prev_cutoff = (prev_ko - timedelta(seconds=1)) if prev_ko is not None else None
    else:
        if request.opponent_name and request.opponent_id is None:
            # Resolve opponent_id from opponent baseline map when overridden by name
            opp_map = store.baselines.get_opponent_map()
            low_t = str(request.opponent_name).strip().lower()
            prev_opp_id = None
            for oid_c, oinfo in opp_map.items():
                tn = str(oinfo.get("team_name") or "").strip().lower()
                if tn == low_t or low_t in tn:
                    prev_opp_id = int(oid_c)
                    break
            if prev_opp_id is None and up_opp_name.strip().lower() == low_t:
                prev_opp_id = up_opp_id
        else:
            prev_opp_id = request.opponent_id if request.opponent_id is not None else up_opp_id

        is_opp_override = bool(
            (request.opponent_name and up_opp_name and request.opponent_name.strip().lower() != up_opp_name.strip().lower())
            or (request.opponent_id is not None and up_opp_id is not None and int(request.opponent_id) != int(up_opp_id))
        )

        prev_opp_name = str(request.opponent_name or up.get("next_opponent") or up_opp_name or "")
        if is_opp_override:
            prev_ko = request.target_kickoff_utc
            prev_mid = request.match_id
            prev_comp_name = str(request.competition_name or "")
        else:
            prev_ko = request.target_kickoff_utc or _parse_dt(up.get("next_kickoff_utc")) or up_ko
            prev_mid = request.match_id or up_mid
            prev_comp_name = str(request.competition_name or up.get("next_competition") or up_comp_name or "")
        prev_cutoff = request.cutoff_utc.replace(tzinfo=None) if request.cutoff_utc is not None else None

    # Resolve target competition ID cleanly (handles Europa League 73 vs Serie A 55)
    prev_comp_id = _resolve_target_competition_id(
        conn, tid, prev_mid, request.competition_id, prev_comp_name, cfg
    )

    our_coach = build_coach_tactical_profile(conn, tid, cutoff_utc=prev_cutoff, team_name=our_name)
    opp_source_conn = (
        (review_opponent_conn if request.scenario == "post_match" and review_opponent_conn is not None else opponent_conn)
        if (opponent_conn is not None or (request.scenario == "post_match" and review_opponent_conn is not None))
        else (corpus_conn if corpus_conn is not None else conn)
    )
    opp_coach = (
        build_coach_tactical_profile(opp_source_conn, int(prev_opp_id), cutoff_utc=prev_cutoff, team_name=prev_opp_name)
        if prev_opp_id
        else {"available": False, "reason": "no_opponent_id"}
    )
    if our_coach.get("available"):
        capabilities.add("tactical.coach_profile")
        if our_coach.get("tempo_15m"):
            capabilities.add("tactical.tempo_15m")

    env_ctx, env_factors = build_environment_context(
        team_conn=conn,
        cfg=cfg,
        opponent_conn=opp_source_conn if opp_source_conn is not conn else opponent_conn,
        opponent_id=int(prev_opp_id) if prev_opp_id else None,
        target_comp_id=prev_comp_id,
        target_comp_name=prev_comp_name,
        target_kickoff_utc=prev_ko,
        target_match_id=int(prev_mid) if prev_mid else None,
        cutoff_utc=prev_cutoff,
    )
    if env_ctx.get("available"):
        capabilities.add("tactical.environment")
    factors.extend(env_factors)

    tact_field, tact_factors, what_if_candidates = build_cross_matchup_state(
        team_conn=conn,
        cfg=cfg,
        our_coach=our_coach,
        opp_coach=opp_coach,
        environment_ctx=env_ctx,
        engine2_ml=engine2_ml,
        opponent_conn=opp_source_conn if opp_source_conn is not conn else opponent_conn,
        corpus_conn=corpus_conn,
        opponent_id=int(prev_opp_id) if prev_opp_id else None,
        cutoff_utc=prev_cutoff,
    )
    if tact_field.get("available"):
        capabilities.add("tactical.cross_matchup")
    factors.extend(tact_factors)

    # 2. Post-match tactical execution & coach drift audit (when scenario is full_suite or post_match)
    post_drift: Dict[str, Any] = {"available": False}
    if request.scenario in ("full_suite", "post_match") and rev_row is not None:
        r_mid = int(rev_row["match_id"])
        r_oid = int(rev_row["opponent_id"])
        r_oname = str(rev_row["opponent_name"] or "")
        r_ko = _parse_dt(rev_row["kickoff_utc"])
        rev_opp_conn = review_opponent_conn if review_opponent_conn is not None else (
            opponent_conn if opponent_conn is not None else corpus_conn
        )
        our_prior_coach = our_coach if request.scenario == "post_match" else build_coach_tactical_profile(conn, tid, cutoff_utc=r_ko, team_name=our_name)
        opp_prior_coach = opp_coach if request.scenario == "post_match" else build_coach_tactical_profile(
            rev_opp_conn if rev_opp_conn is not None else conn,
            r_oid,
            cutoff_utc=r_ko,
            team_name=r_oname,
        )
        post_drift = build_post_match_tactical_drift(
            team_conn=conn,
            match_id=r_mid,
            our_team_id=tid,
            opp_team_id=r_oid,
            our_coach_prior=our_prior_coach,
            opp_coach_prior=opp_prior_coach,
            expected_channels=(our_prior_coach.get("five_channels") or (engine1.get("team_engine1") or {}).get("five_channels")),
        )
        if post_drift.get("available"):
            capabilities.add("tactical.post_drift")

    payload = {
        "available": True,
        "our_coach_profile": our_coach,
        "opp_coach_profile": opp_coach,
        "environment": env_ctx,
        "tactical_field": tact_field,
        "what_if_candidates": what_if_candidates,
        "post_match_drift": post_drift,
    }
    logger.info(
        "Engine 3 complete: team=%s coach=%s(%s) vs opp_coach=%s(%s) clash=%s env_posture=%s",
        our_name,
        our_coach.get("coach_name"),
        our_coach.get("primary_formation"),
        opp_coach.get("coach_name"),
        opp_coach.get("primary_formation"),
        tact_field.get("clash_code"),
        (env_ctx.get("our_environment") or {}).get("strategic_posture"),
    )
    return {
        "payload": payload,
        "capabilities": capabilities,
        "factors": factors,
    }


__all__ = [
    "run_engine3_tactical",
    "build_coach_tactical_profile",
    "build_environment_context",
    "build_cross_matchup_state",
    "build_post_match_tactical_drift",
    "decompose_player_two_stage_delta",
    "run_tactical_walk_forward_backtest",
    "formation_family",
]
