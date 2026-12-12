from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.common.logging_setup import get_logger
from src.contracts.engine_protocol import EngineRequest, FactorContribution
from src.engine.tactical.action_metrics import build_action_metrics_payload, build_story_facts_payload
from src.engine.tactical.backtest import run_tactical_walk_forward_backtest
from src.engine.tactical.coach_profiler import build_coach_tactical_profile, formation_family
from src.engine.tactical.cross_matchup import build_cross_matchup_state
from src.engine.tactical.drift_audit import build_post_match_tactical_drift, decompose_player_two_stage_delta
from src.engine.tactical.environment import build_environment_context
from src.engine.tactical.patterns import build_tactical_patterns_payload, compute_spatial_grid_5x4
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
    cname = str(comp_name_req or "").strip().lower()
    if cname:
        try:
            for c_rec in store.lake.get_all_competitions_master():
                cm_name = str(c_rec.get("competition_name") or "").strip().lower()
                if cm_name and (cname == cm_name or cname in cm_name or cm_name in cname):
                    return int(c_rec["competition_id"])
        except Exception:
            pass
    if "europa" in cname:
        return 73
    if "champions" in cname:
        return 42
    if "conference" in cname:
        return 10216
    if "premier" in cname:
        return 47
    return int(cfg.get("fotmob_league_id") or 0)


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
    tactical_params: Optional[Dict[str, Any]] = None,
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
        prev_opp_name = str(rev_row["opponent_name"] or "")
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
            sched_hit = store.environment.find_scheduled_fixture_vs_opponent(
                tid,
                opponent_id=prev_opp_id,
                opponent_name=prev_opp_name or None,
                after_utc=request.ref_utc,
            )
            prev_ko = request.target_kickoff_utc or (sched_hit.get("kickoff_utc") if sched_hit else None)
            prev_mid = request.match_id or (sched_hit.get("match_id") if sched_hit else None)
            prev_comp_name = str(request.competition_name or (sched_hit.get("competition_name") if sched_hit else "") or "")
            if prev_opp_id is None and sched_hit and sched_hit.get("opponent_id"):
                prev_opp_id = int(sched_hit["opponent_id"])
        else:
            prev_ko = request.target_kickoff_utc or _parse_dt(up.get("next_kickoff_utc")) or up_ko
            prev_mid = request.match_id or up_mid
            prev_comp_name = str(request.competition_name or up.get("next_competition") or up_comp_name or "")
        prev_cutoff = request.cutoff_utc.replace(tzinfo=None) if request.cutoff_utc is not None else None

    # Resolve target competition ID cleanly (handles Europa League 73 vs domestic leagues dynamically)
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

    env_ctx, _raw_env_factors = build_environment_context(
        team_conn=conn,
        cfg=cfg,
        opponent_conn=opp_source_conn if opp_source_conn is not conn else opponent_conn,
        opponent_id=int(prev_opp_id) if prev_opp_id else None,
        target_comp_id=prev_comp_id,
        target_comp_name=prev_comp_name,
        target_kickoff_utc=prev_ko,
        target_match_id=int(prev_mid) if prev_mid else None,
        cutoff_utc=prev_cutoff,
        tactical_params=tactical_params,
    )
    if env_ctx.get("available"):
        capabilities.add("tactical.environment")

    # 1a. Engine 3.5: Adaptive 2D Tactical Slot Projected Lineup & Symmetric Personnel/Rotation Impact
    from src.common.math_utils import clamp as _clamp
    from src.contracts.engine_protocol import ConfidenceTier, FactorDomain
    from src.engine.tactical.lineup_projector import project_match_lineup_and_impact

    ov = request.tactical_overrides
    eff_our_form = str(
        (ov.formation if ov and ov.formation else None)
        or our_coach.get("primary_formation")
        or "3-4-2-1"
    )
    our_lineup, pers_factors = project_match_lineup_and_impact(
        conn=conn,
        team_id=tid,
        target_formation=eff_our_form,
        environment_ctx=env_ctx,
        engine2_ml=engine2_ml,
        engine1=engine1,
        cutoff_utc=prev_cutoff,
        target_kickoff_utc=prev_ko,
        rest_players=(ov.rest_players if ov else None),
        tactical_params=tactical_params,
        tm_club_id=cfg.get("transfermarkt_club_id"),
        domestic_league_id=int(cfg.get("fotmob_league_id", 0)),
    )
    if our_lineup.get("available"):
        capabilities.add("tactical.projected_lineup")
        capabilities.add("tactical.availability_truth")
    if pers_factors:
        capabilities.add("tactical.personnel_impact")
        factors.extend(pers_factors)

    # Project opponent starting XI symmetrically when opponent DB is populated
    opp_lineup: Dict[str, Any] = {"available": False}
    if prev_opp_id and opp_source_conn is not None and opp_coach.get("available"):
        opp_lineup, _ = project_match_lineup_and_impact(
            conn=opp_source_conn,
            team_id=int(prev_opp_id),
            target_formation=str(opp_coach.get("primary_formation") or "4-2-3-1"),
            environment_ctx={"our": (env_ctx.get("opponent_environment") or {})},
            cutoff_utc=prev_cutoff,
            target_kickoff_utc=prev_ko,
            tactical_params=tactical_params,
        )

    # 1b. Symmetric Bidirectional Anti-Double-Counting: absorb projected lineup rotation drop from raw env intensity_mod
    our_env_side = dict(env_ctx.get("our_environment") or {})
    opp_env_side = dict(env_ctx.get("opponent_environment") or {})
    our_raw_int = float(our_env_side.get("intensity_mod", 1.0))
    opp_raw_int = float(opp_env_side.get("intensity_mod", 1.0))

    our_rot_pi = our_lineup.get("rotation_lineup_impact") or {}
    opp_rot_pi = opp_lineup.get("rotation_lineup_impact") or {}
    our_rot_att_d = float(our_rot_pi.get("attack_delta", 0.0)) if our_lineup.get("available") else 0.0
    our_rot_def_d = float(our_rot_pi.get("defense_delta", 0.0)) if our_lineup.get("available") else 0.0
    opp_rot_att_d = float(opp_rot_pi.get("attack_delta", 0.0)) if opp_lineup.get("available") else 0.0
    opp_rot_def_d = float(opp_rot_pi.get("defense_delta", 0.0)) if opp_lineup.get("available") else 0.0

    def _residual_env_delta(raw_int: float, rot_att_d: float, rot_def_d: float) -> Tuple[float, float]:
        raw_d = raw_int - 1.0
        r_lineup = max(0.0, -rot_att_d, 0.5 * (-rot_att_d + max(0.0, rot_def_d)))
        if raw_d < 0.0:
            res_d = _clamp(min(0.0, raw_d + r_lineup), -0.05, 0.0)
        else:
            res_d = _clamp(raw_d, 0.0, 0.03)
        return round(res_d, 4), round(r_lineup, 4)

    our_res_d, our_absorbed = _residual_env_delta(our_raw_int, our_rot_att_d, our_rot_def_d)
    opp_res_d, opp_absorbed = _residual_env_delta(opp_raw_int, opp_rot_att_d, opp_rot_def_d)
    our_res_int = round(1.0 + our_res_d, 4)
    opp_res_int = round(1.0 + opp_res_d, 4)
    net_res_int = round(_clamp(our_res_int / max(opp_res_int, 0.90), 0.95, 1.05), 4)

    env_deltas_rec = dict(env_ctx.get("environment_deltas") or {})
    env_deltas_rec.update(
        {
            "intensity_mod": net_res_int,
            "our_raw_intensity_mod": round(our_raw_int, 4),
            "opp_raw_intensity_mod": round(opp_raw_int, 4),
            "our_residual_intensity_mod": our_res_int,
            "opp_residual_intensity_mod": opp_res_int,
            "our_rotation_absorbed": our_absorbed,
            "opp_rotation_absorbed": opp_absorbed,
        }
    )
    env_ctx["environment_deltas"] = env_deltas_rec

    # Emit reconciled ENV_OUR_* and ENV_OPP_* factors matching compute_match_expectation 1:1
    if abs(our_res_int - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"ENV_OUR_{our_env_side.get('strategic_posture', 'FULL_STRENGTH')}",
                domain=FactorDomain.ENVIRONMENT,
                target_metric="expected_npxg_for",
                value=our_res_int,
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if our_env_side.get("standings_tier") == "CAUSAL_READY" else ConfidenceTier.MEDIUM,
                sample_n=int((our_env_side.get("historical_cup_rotation") or {}).get("cup_matches", 0) or 1),
                unit="ratio",
                higher_is_better=True,
                evidence={
                    "competition_tier": our_env_side.get("competition_tier"),
                    "sandwich_code": our_env_side.get("sandwich_code"),
                    "rotation_propensity": our_env_side.get("rotation_propensity"),
                    "raw_intensity_mod": round(our_raw_int, 4),
                    "rotation_absorbed": our_absorbed,
                },
            )
        )
    if abs(opp_res_int - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"ENV_OPP_{opp_env_side.get('strategic_posture', 'FULL_STRENGTH')}",
                domain=FactorDomain.ENVIRONMENT,
                target_metric="expected_npxg_against",
                value=opp_res_int,
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if opp_env_side.get("standings_tier") == "CAUSAL_READY" else ConfidenceTier.MEDIUM,
                sample_n=1,
                unit="ratio",
                higher_is_better=False,
                evidence={
                    "opp_sandwich_code": opp_env_side.get("sandwich_code"),
                    "opp_rotation_propensity": opp_env_side.get("rotation_propensity"),
                    "raw_intensity_mod": round(opp_raw_int, 4),
                    "rotation_absorbed": opp_absorbed,
                },
            )
        )

    # 1c. Build tactical cross-matchup field state using reconciled env_ctx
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
        tactical_params=tactical_params,
    )
    if tact_field.get("available"):
        capabilities.add("tactical.cross_matchup")
    factors.extend(tact_factors)

    # 1d. Sync starting_goalkeepers with actual projected [GK] slot for Dixon-Coles scoreline parity
    def _sync_projected_gk(lineup_dict: Dict[str, Any], side_conn, side_tid: int, prefix: str) -> None:
        if not lineup_dict.get("available") or side_conn is None or side_tid <= 0:
            return
        gk_slot = next((r for r in (lineup_dict.get("projected_xi") or []) if r.get("slot_code") == "GK" or r.get("expected_role") == "GK"), None)
        if not gk_slot:
            return
        gk_pid = int(gk_slot.get("player_id") or 0)
        gk_name = str(gk_slot.get("player_name") or "")
        if gk_pid <= 0:
            return
        sgk = dict(tact_field.get("starting_goalkeepers") or {})
        if sgk.get(f"{prefix}_gk_name") == gk_name and sgk.get(f"{prefix}_gk_goals_prevented_p90") is not None:
            if sgk.get(f"{prefix}_gk_player_id") != gk_pid:
                sgk[f"{prefix}_gk_player_id"] = gk_pid
                tact_field["starting_goalkeepers"] = sgk
            return
        st_s = StorageFacade(side_conn)
        pm_s = st_s.players.get_team_player_history_before(side_tid, prev_cutoff, only_played=True) if prev_cutoff is not None else st_s.players.get_team_appearances(side_tid, only_played=True)
        if not pm_s.empty:
            sub_gk = pm_s[pm_s["player_id"].astype(int) == gk_pid]
            tot_m = float(sub_gk["minutes_played"].astype(float).sum()) if not sub_gk.empty else 0.0
            tot_gp = float(sub_gk["goals_prevented"].astype(float).sum()) if (not sub_gk.empty and "goals_prevented" in sub_gk.columns) else 0.0
            eb_gp_p90 = round((tot_gp / max(tot_m / 90.0, 1.0)) * (tot_m / (tot_m + 360.0)), 3) if tot_m > 0 else 0.0
            sgk[f"{prefix}_gk_player_id"] = gk_pid
            sgk[f"{prefix}_gk_name"] = gk_name
            sgk[f"{prefix}_gk_matches"] = int(len(sub_gk))
            sgk[f"{prefix}_gk_goals_prevented_p90"] = eb_gp_p90
            tact_field["starting_goalkeepers"] = sgk

    _sync_projected_gk(our_lineup, conn, tid, "our")
    if prev_opp_id:
        _sync_projected_gk(opp_lineup, opp_source_conn if opp_source_conn is not conn else opponent_conn, int(prev_opp_id), "opp")

    # 1e. Apply symmetric injury + rotation impacts in INDEPENDENT personnel slot (no 0.85 style-clash clamp collision!)
    our_pi = our_lineup.get("personnel_impact") or {}
    opp_pi = opp_lineup.get("personnel_impact") or {}
    our_inj_att = float(our_pi.get("attack_mod", 1.0)) if our_lineup.get("available") else 1.0
    our_inj_def = float(our_pi.get("defense_mod", 1.0)) if our_lineup.get("available") else 1.0
    our_rot_att = float(our_rot_pi.get("attack_mod", 1.0)) if our_lineup.get("available") else 1.0
    our_rot_def = float(our_rot_pi.get("defense_mod", 1.0)) if our_lineup.get("available") else 1.0

    opp_inj_def = float(opp_pi.get("defense_mod", 1.0)) if opp_lineup.get("available") else 1.0
    opp_inj_att = float(opp_pi.get("attack_mod", 1.0)) if opp_lineup.get("available") else 1.0
    opp_rot_def = float(opp_rot_pi.get("defense_mod", 1.0)) if opp_lineup.get("available") else 1.0
    opp_rot_att = float(opp_rot_pi.get("attack_mod", 1.0)) if opp_lineup.get("available") else 1.0

    opp_total_att_gain = opp_inj_def * opp_rot_def
    opp_total_def_gain = opp_inj_att * opp_rot_att

    base_pers_att = round(_clamp(our_inj_att * our_rot_att * opp_total_att_gain, 0.85, 1.15), 4)
    base_pers_def = round(_clamp(our_inj_def * our_rot_def * opp_total_def_gain, 0.85, 1.15), 4)
    no_our_rot_pers_att = round(_clamp(our_inj_att * opp_total_att_gain, 0.85, 1.15), 4)
    no_our_rot_pers_def = round(_clamp(our_inj_def * opp_total_def_gain, 0.85, 1.15), 4)

    if abs(opp_inj_def - 1.0) >= 0.005:
        opp_miss = [m["missing_player_name"] for m in (opp_lineup.get("missing_first_choice_starters") or [])]
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="OPP_PERSONNEL_INJURY_ATT_GAIN",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_for",
                value=round(opp_inj_def, 4),
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if len(opp_miss) >= 2 else ConfidenceTier.MEDIUM,
                sample_n=len(opp_miss),
                higher_is_better=True,
                evidence={"opp_missing_starters": opp_miss, "delta": round(opp_inj_def - 1.0, 4)},
            )
        )
    if abs(opp_inj_att - 1.0) >= 0.005:
        opp_miss = [m["missing_player_name"] for m in (opp_lineup.get("missing_first_choice_starters") or [])]
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="OPP_PERSONNEL_INJURY_DEF_GAIN",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_against",
                value=round(opp_inj_att, 4),
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if len(opp_miss) >= 2 else ConfidenceTier.MEDIUM,
                sample_n=len(opp_miss),
                higher_is_better=False,
                evidence={"opp_missing_starters": opp_miss, "delta": round(opp_inj_att - 1.0, 4)},
            )
        )
    if abs(opp_rot_def - 1.0) >= 0.005:
        opp_rot_names = [r["player_name"] for r in (opp_lineup.get("rotated_out_healthy_starters") or [])]
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="OPP_ROTATION_ATT_GAIN",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_for",
                value=round(opp_rot_def, 4),
                mode="multiplier",
                confidence=ConfidenceTier.MEDIUM,
                sample_n=max(len(opp_rot_names), 1),
                higher_is_better=True,
                evidence={"opp_rotated_starters": opp_rot_names, "delta": round(opp_rot_def - 1.0, 4)},
            )
        )
    if abs(opp_rot_att - 1.0) >= 0.005:
        opp_rot_names = [r["player_name"] for r in (opp_lineup.get("rotated_out_healthy_starters") or [])]
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="OPP_ROTATION_DEF_GAIN",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_against",
                value=round(opp_rot_att, 4),
                mode="multiplier",
                confidence=ConfidenceTier.MEDIUM,
                sample_n=max(len(opp_rot_names), 1),
                higher_is_better=False,
                evidence={"opp_rotated_starters": opp_rot_names, "delta": round(opp_rot_att - 1.0, 4)},
            )
        )

    # Store personnel multipliers cleanly in independent keys on tactical_deltas (style-clash stays unclipped in [0.85, 1.15]!)
    td = dict(tact_field.get("tactical_deltas") or {})
    td["personnel_att_mod"] = base_pers_att
    td["personnel_def_mod"] = base_pers_def
    tact_field["tactical_deltas"] = td

    # Reconcile every What-If candidate cleanly AFTER lineup_projector (injured players NEVER resurrected!)
    reconciled_what_ifs: List[Dict[str, Any]] = []
    our_rot_names = [r["player_name"] for r in (our_lineup.get("rotated_out_healthy_starters") or [])]
    for w_cand in what_if_candidates:
        w_code = str(w_cand.get("scenario_code") or "")
        w_td = dict(w_cand.get("tactical_deltas") or {})
        w_ed = dict(env_deltas_rec)
        w_meta = dict(w_cand.get("meta") or {})
        if w_code == "FULL_STRENGTH_NO_ROTATION":
            # Keep our_injury + opponent total impact; release ONLY our rotation & restore our_residual_intensity_mod = 1.0!
            w_td["personnel_att_mod"] = no_our_rot_pers_att
            w_td["personnel_def_mod"] = no_our_rot_pers_def
            w_ed["our_residual_intensity_mod"] = 1.0
            w_ed["intensity_mod"] = round(_clamp(1.0 / max(opp_res_int, 0.90), 0.95, 1.05), 4)
            w_meta["restored_starters"] = our_rot_names
            w_meta["rotation_att_restored"] = round(1.0 - our_rot_att, 4)
            w_meta["rotation_def_restored"] = round(our_rot_def - 1.0, 4)
        elif w_code == "PROTECTIVE_ROTATION_3_STARTERS":
            w_td["personnel_att_mod"] = round(_clamp(base_pers_att * 0.955, 0.85, 1.15), 4)
            w_td["personnel_def_mod"] = round(_clamp(base_pers_def * 1.035, 0.85, 1.15), 4)
            w_ed["our_residual_intensity_mod"] = round(_clamp(our_res_int - 0.025, 0.95, 1.03), 4)
            w_ed["intensity_mod"] = round(_clamp(w_ed["our_residual_intensity_mod"] / max(opp_res_int, 0.90), 0.95, 1.05), 4)
            # Restrict rested_candidates strictly to projected outfield starters (never bench players!)
            xi_out_recs = [
                r for r in (our_lineup.get("projected_xi") or [])
                if str(r.get("slot_code") or "").upper() != "GK"
                and str(r.get("expected_role") or "").upper() != "GK"
                and r.get("player_name")
            ]
            xi_out_l = {str(r["player_name"]).strip().lower(): str(r["player_name"]) for r in xi_out_recs}
            if xi_out_l:
                ml_by_nm = {
                    str(p.get("player_name") or "").strip().lower(): p
                    for p in ((engine2_ml or {}).get("players") or [])
                    if p.get("player_name")
                }
                filtered_cands: List[str] = []
                seen_c: set[str] = set()
                for nm in (w_meta.get("rested_candidates") or []):
                    nl = str(nm or "").strip().lower()
                    if nl in xi_out_l and nl not in seen_c:
                        filtered_cands.append(xi_out_l[nl])
                        seen_c.add(nl)
                # Supplement with Q2/Q4/A2/highest-14d-load projected outfield starters
                def _starter_prot_key(r: Dict[str, Any]) -> Tuple[int, float, float]:
                    mp = ml_by_nm.get(str(r["player_name"]).strip().lower()) or {}
                    q = str(mp.get("quadrant") or "")
                    act = str(mp.get("rl_recommended_action_base") or "")
                    prio = 0 if q in ("Q3_FATIGUE_COLLAPSE", "Q2_OVERLOAD_RISK", "Q4_NON_LOAD_DECLINE") or act in ("A0_REST", "A1_BENCH_SUB", "A2_STARTER_TACTICAL_CAP") else 1
                    exp_p = float(mp.get("expected_physical_score") if mp.get("expected_physical_score") is not None else mp.get("readiness_score", 75.0))
                    m14 = float(mp.get("raw_mins_14d") or 0.0)
                    return (prio, exp_p, -m14)
                for r in sorted(xi_out_recs, key=_starter_prot_key):
                    nl = str(r["player_name"]).strip().lower()
                    mp = ml_by_nm.get(nl) or {}
                    q = str(mp.get("quadrant") or "")
                    act = str(mp.get("rl_recommended_action_base") or "")
                    is_flagged = q in ("Q3_FATIGUE_COLLAPSE", "Q2_OVERLOAD_RISK", "Q4_NON_LOAD_DECLINE") or act in ("A0_REST", "A1_BENCH_SUB", "A2_STARTER_TACTICAL_CAP")
                    if nl not in seen_c and (is_flagged or len(filtered_cands) < 2):
                        filtered_cands.append(xi_out_l[nl])
                        seen_c.add(nl)
                    if len(filtered_cands) >= 3:
                        break
                w_meta["rested_candidates"] = filtered_cands[:3]
        else:
            # ALT_COACH_SECONDARY_FORMATION and any other tactical What-If inherit full baseline personnel & residual env
            w_td["personnel_att_mod"] = base_pers_att
            w_td["personnel_def_mod"] = base_pers_def
        reconciled_what_ifs.append(
            {
                "scenario_code": w_code,
                "tactical_deltas": w_td,
                "env_deltas": w_ed,
                "meta": w_meta,
            }
        )
    what_if_candidates = reconciled_what_ifs

    if (our_coach.get("half_and_momentum_profile") or {}).get("available"):
        capabilities.add("tactical.half_stats_drift")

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

    # 3. Universal offensive/defensive pattern & Net EV analysis (L1_ADDITIVE, strictly causal)
    pat_mode = "review" if request.scenario == "post_match" else "preview"
    pat_is_home = (
        bool(rev_row.get("is_home", True))
        if (request.scenario == "post_match" and rev_row is not None)
        else (bool(request.is_home) if request.is_home is not None else bool(up.get("next_is_home", True)))
    )
    pat_match_id = int(rev_row["match_id"]) if (request.scenario == "post_match" and rev_row is not None) else prev_mid
    tactical_patterns = build_tactical_patterns_payload(
        conn=conn,
        our_team_id=tid,
        opp_team_id=prev_opp_id,
        cutoff_utc=prev_cutoff,
        our_coach=our_coach,
        opp_coach=opp_coach,
        env_ctx=env_ctx,
        tact_field=tact_field,
        our_lineup=our_lineup,
        is_home=pat_is_home,
        mode=pat_mode,
        match_id=pat_match_id,
        eb_k_shrink=float((tactical_params or {}).get("eb_k_shrink", 8.0)),
    )
    if tactical_patterns.get("available"):
        capabilities.add("tactical.patterns_net_ev")
        if (tactical_patterns.get("dual_track_summary") or {}).get("available"):
            capabilities.add("tactical.patterns_dual_track")

    action_metrics = build_action_metrics_payload(
        conn=conn,
        our_team_id=tid,
        cutoff_utc=prev_cutoff,
        our_lineup=our_lineup,
        tact_field=tact_field,
        mode=pat_mode,
        match_id=pat_match_id,
    )
    if action_metrics.get("available"):
        capabilities.add("tactical.action_metrics")

    story_facts = build_story_facts_payload(
        conn=conn,
        opp_conn=opp_source_conn,
        cfg=cfg,
        our_team_id=tid,
        opp_team_id=prev_opp_id,
        cutoff_utc=prev_cutoff,
        tact_field=tact_field,
        our_lineup=our_lineup,
        opp_lineup=opp_lineup,
        env_ctx=env_ctx,
        is_home=pat_is_home,
    )

    payload = {
        "available": True,
        "our_coach_profile": our_coach,
        "opp_coach_profile": opp_coach,
        "environment": env_ctx,
        "tactical_field": tact_field,
        "projected_lineup": our_lineup,
        "opp_projected_lineup": opp_lineup,
        "what_if_candidates": what_if_candidates,
        "post_match_drift": post_drift,
        "tactical_patterns": tactical_patterns,
        "action_metrics": action_metrics,
        "story_facts": story_facts,
    }
    logger.info(
        "Engine 3.5 complete: team=%s coach=%s(%s) vs opp_coach=%s(%s) clash=%s env_posture=%s unavail=%d missing_starters=%d",
        our_name,
        our_coach.get("coach_name"),
        our_coach.get("primary_formation"),
        opp_coach.get("coach_name"),
        opp_coach.get("primary_formation"),
        tact_field.get("clash_code"),
        (env_ctx.get("our_environment") or {}).get("strategic_posture"),
        len(our_lineup.get("unavailable_ledger") or []),
        len(our_lineup.get("missing_first_choice_starters") or []),
    )
    return {
        "payload": payload,
        "capabilities": capabilities,
        "factors": factors,
    }


__all__ = [
    "run_engine3_tactical",
    "build_action_metrics_payload",
    "build_story_facts_payload",
    "build_coach_tactical_profile",
    "build_environment_context",
    "build_cross_matchup_state",
    "build_post_match_tactical_drift",
    "build_tactical_patterns_payload",
    "compute_spatial_grid_5x4",
    "decompose_player_two_stage_delta",
    "run_tactical_walk_forward_backtest",
    "formation_family",
    "project_match_lineup_and_impact",
]
