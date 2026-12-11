from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.app.rendering.theme import fmt_context_tag_zh, fmt_divergence_code_zh
from src.common.math_utils import clamp
from src.engine.facade import (
    TACTICAL_ROLE_PRIORS,
    allocate_990m_five_sub_minutes,
    compute_fixture_importance,
    compute_injury_excluded_start_share,
    compute_mc_timeline_15m,
    compute_player_conservation_elasticity,
    compute_player_eb_rates_and_consistency,
    compute_player_multidim_radar,
    compute_postmatch_player_context,
    compute_prematch_mc_player_context,
    conserve_team_xg_xa_budget,
    decompose_player_two_stage_delta,
    estimate_causal_xa_to_npxg_ratio,
    resolve_budget_role,
)
from src.storage.repositories import StorageFacade

POSITION_PRIORS: Dict[str, Dict[str, float]] = {
    "GK": {
        "rating": 6.85,
        "xg_p90": 0.0,
        "xa_p90": 0.01,
        "chances_p90": 0.05,
        "def_p90": 0.2,
        "duel_pct": 60.0,
        "pass_acc": 72.0,
        "gp_p90": 0.0,
    },
    "DEF": {
        "rating": 6.90,
        "xg_p90": 0.06,
        "xa_p90": 0.07,
        "chances_p90": 0.55,
        "def_p90": 3.8,
        "duel_pct": 56.0,
        "pass_acc": 84.0,
        "gp_p90": 0.0,
    },
    "MID": {
        "rating": 6.95,
        "xg_p90": 0.14,
        "xa_p90": 0.16,
        "chances_p90": 1.35,
        "def_p90": 3.2,
        "duel_pct": 52.0,
        "pass_acc": 83.0,
        "gp_p90": 0.0,
    },
    "FWD": {
        "rating": 6.95,
        "xg_p90": 0.38,
        "xa_p90": 0.16,
        "chances_p90": 1.25,
        "def_p90": 1.3,
        "duel_pct": 45.0,
        "pass_acc": 75.0,
        "gp_p90": 0.0,
    },
}


def _parse_formation_slots(formation: Optional[str]) -> Dict[str, int]:
    """Map FotMob formation string (e.g. '4-2-3-1', '3-5-2') into GK/DEF/MID/FWD starter quotas."""
    if not formation:
        return {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}
    parts = [int(x) for x in str(formation).replace(" ", "").split("-") if x.isdigit()]
    if len(parts) == 3 and sum(parts) == 10:
        return {"GK": 1, "DEF": parts[0], "MID": parts[1], "FWD": parts[2]}
    if len(parts) == 4 and sum(parts) == 10:
        # Map 4-tier formations (e.g. 4-2-3-1 -> 1/4/3/3, 4-4-1-1 -> 1/4/4/2, 3-4-2-1 -> 1/3/4/3) strictly summing to 11
        if parts[2] >= 3:
            mid_n = parts[1] + (parts[2] - 2)
            fwd_n = 2 + parts[3]
        elif parts[2] == 2:
            mid_n = parts[1]
            fwd_n = 2 + parts[3]
        else:
            mid_n = parts[1]
            fwd_n = parts[2] + parts[3]
        return {"GK": 1, "DEF": parts[0], "MID": mid_n, "FWD": fwd_n}
    return {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}


def _infer_team_primary_formation(conn, team_id: int, before_utc: Optional[datetime] = None) -> Optional[str]:
    try:
        df_rec = StorageFacade(conn).players.get_recent_team_players(team_id, limit_matches=5, before_utc=before_utc)
        if df_rec.empty or "formation" not in df_rec.columns:
            return None
        starters = df_rec[df_rec["is_starter"] == True]  # noqa: E712
        forms = [str(f).strip() for f in starters["formation"].dropna().tolist() if str(f).strip()]
        if not forms:
            return None
        return Counter(forms).most_common(1)[0][0]
    except Exception:
        return None


def build_pre_match_player_dossier(
    conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    preview_core: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    tactical_field: Optional[Dict[str, Any]] = None,
    formation_override: Optional[str] = None,
    rest_players_override: Optional[List[str]] = None,
    projected_lineup: Optional[Dict[str, Any]] = None,
    ref_utc: Optional[datetime] = None,
    sim_params: Optional[Dict[str, Any]] = None,
    player_ctx_params: Optional[Dict[str, Any]] = None,
    match_simulation: Optional[Dict[str, Any]] = None,
    engine3_tactical: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build detailed Pre-Match Player Technical Dossier & Per-Player Match Expectations.
    Delegates statistical EB shrinkage, IFAB <=5-sub 990m allocation, and Hamilton npxG/xA
    budget conservation to pure engine kernels exposed via `src.engine.facade`.
    """
    tid = int(cfg["fotmob_team_id"])
    store = StorageFacade(conn)
    tf = tactical_field if isinstance(tactical_field, dict) else {}
    e35 = projected_lineup if (isinstance(projected_lineup, dict) and projected_lineup.get("available")) else None
    tf_form = str((e35.get("formation") if e35 else "") or tf.get("projected_our_formation") or "").strip()
    primary_formation = (
        str(formation_override).strip()
        if formation_override and str(formation_override).strip()
        else (tf_form or _infer_team_primary_formation(conn, tid) or "4-3-3")
    )
    slots = _parse_formation_slots(primary_formation)

    rest_tokens = [str(x).strip().lower() for x in (rest_players_override or []) if str(x).strip()]

    def _is_custom_rested(pname: str) -> bool:
        if not rest_tokens:
            return False
        low = pname.strip().lower()
        return any((tok == low or tok in low) for tok in rest_tokens)

    # Zero-centered 5-channel leverage & PPDA pressure transmission from Engine 3
    ch_lev = ((tf.get("channel_coupling") or {}).get("channel_leverage") or {}) if tf.get("available") else {}

    def _ch_val(canonical: str, legacy: str) -> float:
        if canonical in ch_lev:
            return float(ch_lev[canonical])
        return float(ch_lev.get(legacy, 1.0))

    left_wing_lev = _ch_val("Left_Wing", "left_wing") if ch_lev else 1.0
    left_hs_lev = _ch_val("Left_HalfSpace", "left_half_space") if ch_lev else 1.0
    right_wing_lev = _ch_val("Right_Wing", "right_wing") if ch_lev else 1.0
    right_hs_lev = _ch_val("Right_HalfSpace", "right_half_space") if ch_lev else 1.0
    wide_lev = 0.25 * (left_wing_lev + left_hs_lev + right_wing_lev + right_hs_lev) if ch_lev else 1.0
    center_lev = _ch_val("Center", "center") if ch_lev else 1.0
    opp_ppda_pressure_scale = float(tf.get("opp_ppda_pressure_scale", 1.0)) if tf.get("available") else 1.0
    opp_is_low_block_press = bool(
        tf.get("available")
        and (
            str(tf.get("expected_block_height") or "") == "LOW_BLOCK"
            or float(tf.get("opp_avg_tilt", 0.50)) < 0.44
        )
    )

    # Derive effective reference timestamp (fixture kickoff_utc if ref_utc omitted)
    eff_ref_utc = ref_utc
    if eff_ref_utc is None:
        ko_str = (preview_core.get("fixture") or {}).get("kickoff_utc")
        if ko_str:
            try:
                eff_ref_utc = datetime.fromisoformat(str(ko_str).replace("Z", "")).replace(tzinfo=None)
            except Exception:
                eff_ref_utc = None

    # Causal team player history & penalty xG map for pure-engine EB shrinkage & consistency
    df_team_hist = pd.DataFrame()
    pen_xg_map: Dict[Tuple[int, int], float] = {}
    master_profiles: Dict[int, Dict[str, Any]] = {}
    try:
        if eff_ref_utc is not None:
            df_team_hist = store.players.get_team_player_history_before(tid, eff_ref_utc, only_played=True)
        if df_team_hist.empty:
            df_team_hist = store.players.get_team_appearances(tid, only_played=True)
        pen_xg_map = store.matches.get_team_penalty_xg_by_player_match(tid, before_utc=eff_ref_utc)
        master_profiles = store.players.get_player_master_profiles(team_id=tid)
    except Exception:
        df_team_hist = pd.DataFrame()
        pen_xg_map = {}
        master_profiles = {}

    causal_xa_ratio = estimate_causal_xa_to_npxg_ratio(df_team_hist, penalty_xg_map=pen_xg_map)

    # V5.0 Unified Multi-Source Availability Truth (FotMob squad + lastLineup + injured_sub_out + TM)
    unavail_ids: Dict[int, Dict[str, Any]] = {}
    unavail_names: Dict[str, Dict[str, Any]] = {}
    name_to_pid: Dict[str, int] = {}
    try:
        df_app = store.players.get_team_appearances(tid, only_played=False)
        for _, ap_r in df_app.iterrows():
            nm = str(ap_r["player_name"] or "").strip().lower()
            if nm and pd.notna(ap_r["player_id"]):
                name_to_pid[nm] = int(ap_r["player_id"])
    except Exception:
        pass
    try:
        eff_avail = store.players.get_effective_availability(
            tid,
            include_live_squad=True,
            ref_utc=eff_ref_utc,
            tm_club_id=cfg.get("transfermarkt_club_id"),
        )
        for av_pid, av_info in eff_avail.items():
            if not av_info.get("is_hard_excluded"):
                continue
            unavail_ids[int(av_pid)] = av_info
            if av_info.get("player_name"):
                unavail_names[str(av_info["player_name"]).strip().lower()] = av_info
    except Exception:
        pass

    # Merge Engine 2 14d workload & Engine 2.5 ML readiness
    wl_by_name: Dict[str, Dict[str, Any]] = {}
    for w in (engine2.get("player_14d_workload_board") or []) if isinstance(engine2, dict) else []:
        wl_by_name[str(w.get("player_name", "")).strip().lower()] = w

    ml_by_pid: Dict[int, Dict[str, Any]] = {}
    ml_by_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
        for mp in engine2_ml.get("players", []):
            if mp.get("player_id") is not None:
                ml_by_pid[int(mp["player_id"])] = mp
            if mp.get("player_name"):
                k_nm = str(mp["player_name"]).strip().lower()
                ml_by_name[k_nm] = mp
                if mp.get("player_id") is not None and k_nm not in name_to_pid:
                    name_to_pid[k_nm] = int(mp["player_id"])

    # Match-level scaling factors relative to our own season baseline
    baseline = preview_core.get("season_baseline") or {}
    expected = preview_core.get("match_expected") or {}
    hl = expected.get("headline") or {}
    fat = expected.get("fatigue_adjustment") or {}
    ml_gk_delta = float((fat.get("ml_orthogonal_deltas") or {}).get("ml_gk_delta", 0.0))
    sgk = (tf.get("starting_goalkeepers") or {}) if tf else {}
    eff_gk_shrink = float((sim_params or {}).get("gk_shot_stopping_shrink", 0.25))

    base_npxg_f = max(float(baseline.get("smoothed_npxg_for", cfg.get("league_prior_npxg", 1.32))), 0.35)
    base_npxg_a = max(float(baseline.get("smoothed_npxg_against", cfg.get("league_prior_npxga", 1.32))), 0.35)
    exp_npxg_f = float(hl.get("expected_npxg_for", base_npxg_f))
    exp_npxg_a = float(hl.get("expected_npxg_against", base_npxg_a))

    att_scale = clamp(exp_npxg_f / base_npxg_f, 0.65, 1.45)
    def_pressure_scale = clamp(exp_npxg_a / base_npxg_a, 0.65, 1.55)
    net_npxg_shift = (exp_npxg_f - exp_npxg_a) - (base_npxg_f - base_npxg_a)

    raw_core = list(engine1.get("core_players_by_9dims") or []) if isinstance(engine1, dict) else []
    raw_small = list(engine1.get("small_sample_watch") or []) if isinstance(engine1, dict) else []

    # Index Engine 3.5 Hungarian slot assignments & strategic rotated-out starters
    e35_xi_by_pid: Dict[int, Dict[str, Any]] = {}
    rot_out_by_pid: Dict[int, Dict[str, Any]] = {}
    if e35 is not None:
        for slot_r in (e35.get("projected_xi") or []):
            spid = int(slot_r.get("player_id") or 0)
            if spid > 0:
                e35_xi_by_pid[spid] = slot_r
        for rot_r in (e35.get("rotated_out_healthy_starters") or []):
            rpid = int(rot_r.get("player_id") or 0)
            if rpid > 0:
                rot_out_by_pid[rpid] = rot_r

    def _format_unavail_zh(av_info: Optional[Dict[str, Any]], tm_inj: str) -> str:
        if av_info:
            st_code = str(av_info.get("status") or "UNAVAILABLE_INJURED")
            st_zh = {
                "UNAVAILABLE_INJURED": "伤病缺阵",
                "UNAVAILABLE_SUSPENDED": "停赛缺阵",
                "UNAVAILABLE_INTERNATIONAL": "国家队征召缺阵",
                "DOUBTFUL_INJURY_SUB": "上场伤退待评估",
            }.get(st_code, "伤停缺阵")
            ret = str(av_info.get("expected_return") or "").strip()
            return f"{st_zh}（预计复出: {ret}）" if ret else st_zh
        if tm_inj and tm_inj != "None":
            return f"伤病（TM: {tm_inj}）"
        return "健康可用"

    enriched: List[Dict[str, Any]] = []
    seen_pids: set[int] = set()
    for tier_tag, plist in (("CORE", raw_core), ("SMALL_SAMPLE", raw_small)):
        for p in plist:
            pname = str(p.get("player_name", ""))
            key_n = pname.strip().lower()
            pid = int(p["player_id"]) if p.get("player_id") is not None else name_to_pid.get(key_n, 0)
            if pid > 0:
                seen_pids.add(pid)
            p_key = str(pid) if pid > 0 else key_n
            line = str(p.get("line", "MID"))
            mp = ml_by_pid.get(pid) or ml_by_name.get(key_n)
            wl = wl_by_name.get(key_n)

            tm_inj = str(p.get("current_tm_injury", "None"))
            fm_unavail = unavail_ids.get(pid) or unavail_names.get(key_n)
            ml_unavail = bool(mp and (not mp.get("is_available_for_selection", True) or mp.get("risk_tier") == "UNAVAILABLE_OUT"))
            is_injured = (tm_inj != "None") or (fm_unavail is not None) or ml_unavail
            is_rested = _is_custom_rested(pname)
            inj_reason = _format_unavail_zh(fm_unavail, tm_inj)
            if is_injured and inj_reason == "健康可用" and mp:
                inj_reason = str(mp.get("recommended_minutes_cap") or "伤停/缺阵")

            ml_score = float(mp["readiness_score"]) if mp else None
            ml_tier = str(mp["risk_tier"]) if mp else ("UNAVAILABLE_OUT" if is_injured else "GREEN_READY")
            ml_quad = str(mp["quadrant"]) if mp else ("UNAVAILABLE_OUT" if is_injured else "Q1_FRESH_STRONG")
            ml_role = resolve_budget_role(mp.get("tactical_role") if mp else None, line)
            ml_cap = str(mp["recommended_minutes_cap"]) if mp else ("伤停/缺阵不可出战" if is_injured else "正常90m")
            ml_fresh = float(mp["physiological_freshness"]) if mp else None
            ml_trend = float(mp["athletic_trend_score"]) if mp else None
            atl_eq = float(mp.get("atl_eq", 0.0)) if mp else 0.0
            age_val = float(mp.get("age", 26.0)) if mp else 26.0
            mins_14d = int(wl["mins_14d"]) if wl else (int(mp["raw_mins_14d"]) if mp else 0)
            load_light = str(wl["load_light"]) if wl else "GREEN_OK"

            avail_pct = float(p.get("availability_squad_pct", 0.0))
            win_mins = int(p.get("window_mins", 0))
            rating_15 = float(p.get("rating_avg_15m", 6.5))
            sel_score = (
                (win_mins / 90.0) * 1.4
                + (rating_15 - 6.0) * 3.0
                + (avail_pct / 100.0) * 1.5
                + (0.8 if tier_tag == "CORE" else 0.0)
            )
            if is_injured:
                sel_score -= 1000.0
            elif is_rested:
                sel_score -= 800.0
            elif ml_tier == "RED_HIGH_RISK" and line != "GK":
                sel_score -= 6.5

            slot_info = e35_xi_by_pid.get(pid)
            rot_meta = rot_out_by_pid.get(pid)
            p_hist = df_team_hist[df_team_hist["player_id"] == pid] if (not df_team_hist.empty and pid > 0) else None
            eb_stats = compute_player_eb_rates_and_consistency(
                p_hist,
                penalty_xg_map=pen_xg_map,
                tactical_role=ml_role,
                position_line=line,
                fallback_xg_p90=float(p.get("gs_weighted_xg_p90", 0.0)),
                fallback_xa_p90=float(p.get("gs_weighted_xa_p90", 0.0)),
                fallback_chances_p90=float(p.get("chances_created_p90", 0.0)),
                fallback_rating=rating_15 if rating_15 > 0.1 else None,
                fallback_mins=float(win_mins),
            )

            rec = dict(p)
            rec.update({
                "player_id": pid,
                "_p_key": p_key,
                "_is_custom_rested": is_rested,
                "sample_tier": tier_tag,
                "is_injured_or_unavail": is_injured,
                "availability_status": str((fm_unavail or {}).get("status") or (mp or {}).get("availability_status") or ("CUSTOM_RESTED" if is_rested else "AVAILABLE")),
                "expected_return": str((fm_unavail or {}).get("expected_return") or (mp or {}).get("expected_return") or ""),
                "injury_status_label": inj_reason,
                "mins_14d": mins_14d,
                "load_light": load_light,
                "atl_eq": round(atl_eq, 1),
                "age": round(age_val, 1),
                "ml_readiness_score": round(ml_score, 1) if (ml_score is not None and not is_injured) else (0.0 if is_injured else None),
                "ml_risk_tier": ml_tier if (mp or is_injured) else None,
                "ml_quadrant": ml_quad if (mp or is_injured) else None,
                "ml_tactical_role": ml_role,
                "ml_freshness": round(ml_fresh, 1) if ml_fresh is not None else None,
                "ml_trend": round(ml_trend, 1) if ml_trend is not None else None,
                "recommended_minutes_cap": ml_cap,
                "tactical_slot": str(slot_info["slot_code"]) if slot_info else "",
                "tactical_slot_idx": int(slot_info["slot_idx"]) if slot_info else 99,
                "p_start": float(slot_info["p_start"]) if slot_info else None,
                "slot_backups": [b["player_name"] for b in (slot_info.get("backups") or [])] if slot_info else [],
                "is_strategic_rotated_starter": bool(rot_meta is not None),
                "rotation_reason_codes": list(rot_meta.get("reason_codes") or []) if rot_meta else [],
                "eb_npxg_p90": eb_stats["eb_npxg_p90"],
                "eb_xa_p90": eb_stats["eb_xa_p90"],
                "eb_chances_p90": eb_stats["eb_chances_p90"],
                "eb_rating": eb_stats["eb_rating"],
                "hit_rate": eb_stats["hit_rate"],
                "n_apps_30m": eb_stats["n_apps_30m"],
                "top3_xg_share": eb_stats["top3_xg_share"],
                "low_xg_match_rate": eb_stats["low_xg_match_rate"],
                "high_concentration_volatility": eb_stats["high_concentration_volatility"],
                "consistency_score": eb_stats["consistency_score"],
                "season_goals": eb_stats["total_goals"],
                "season_assists": eb_stats["total_assists"],
                "recent_start_affinity": float((slot_info or {}).get("p_start") or (rot_meta or {}).get("league_start_share") or 0.0),
                "_sel_score": sel_score,
            })
            enriched.append(rec)

    # Include any Engine 3.5 projected XI or strategically rotated starter not yet in Engine 1 lists
    if e35 is not None:
        extra_sources = list(e35.get("projected_xi") or []) + [
            {
                "player_id": r["player_id"],
                "player_name": r["player_name"],
                "position_line": {"GK": "GK", "CB": "DEF", "WB_FB": "DEF", "CM_DM": "MID", "AM_W": "FWD", "ST": "FWD"}.get(
                    str(r.get("tactical_role") or "MID"), "MID"
                ),
                "tactical_role": r.get("tactical_role") or "CM_DM",
                "slot_code": "",
                "slot_idx": 99,
                "p_start": 0.25,
                "rating_avg": 6.9,
                "assignment_score": 45.0,
            }
            for r in (e35.get("rotated_out_healthy_starters") or [])
        ]
        for slot_r in extra_sources:
            spid = int(slot_r.get("player_id") or 0)
            if spid <= 0 or spid in seen_pids:
                continue
            seen_pids.add(spid)
            ln = str(slot_r.get("position_line") or slot_r.get("line_group") or "MID")
            ml_role = resolve_budget_role(slot_r.get("tactical_role") or slot_r.get("expected_role"), ln)
            pri_r = TACTICAL_ROLE_PRIORS[ml_role]
            pr = POSITION_PRIORS.get(ln, POSITION_PRIORS["MID"])
            mp = ml_by_pid.get(spid)
            rot_meta = rot_out_by_pid.get(spid)
            p_hist = df_team_hist[df_team_hist["player_id"] == spid] if (not df_team_hist.empty) else None
            eb_stats = compute_player_eb_rates_and_consistency(
                p_hist,
                penalty_xg_map=pen_xg_map,
                tactical_role=ml_role,
                position_line=ln,
                fallback_xg_p90=pri_r["xg_p90"],
                fallback_xa_p90=pri_r["xa_p90"],
                fallback_chances_p90=pri_r["chances_p90"],
                fallback_rating=float(slot_r.get("rating_avg") or pri_r["rating"]),
                fallback_mins=0.0,
            )
            enriched.append({
                "player_id": spid,
                "player_name": str(slot_r["player_name"]),
                "line": ln,
                "_p_key": str(spid),
                "_is_custom_rested": False,
                "sample_tier": "ROTATION_POOL",
                "window_mins": int(eb_stats["total_mins"]),
                "availability_squad_pct": 0.0,
                "rating_avg_15m": float(slot_r.get("rating_avg") or eb_stats["eb_rating"]),
                "gs_weighted_xg_p90": eb_stats["eb_npxg_p90"],
                "gs_weighted_xa_p90": eb_stats["eb_xa_p90"],
                "finishing_xgot_minus_xg": 0.0,
                "chances_created_p90": eb_stats["eb_chances_p90"],
                "progression_passes_p90": 8.0,
                "pass_acc_pct": pr["pass_acc"],
                "def_actions_p90": pr["def_p90"],
                "aerials_won_p90": 1.2,
                "dribbled_past_p90": 0.8,
                "dribbles_succ_p90": 0.8,
                "errors_led_shot": 0,
                "gk_goals_prevented": 0.0,
                "on_off_npxg_diff_p90": None,
                "is_injured_or_unavail": False,
                "availability_status": "AVAILABLE",
                "expected_return": "",
                "injury_status_label": "健康可用",
                "mins_14d": int(mp["raw_mins_14d"]) if mp else 0,
                "load_light": "GREEN_OK",
                "atl_eq": round(float(mp.get("atl_eq", 0.0)), 1) if mp else 0.0,
                "age": round(float(mp.get("age", 26.0)), 1) if mp else 26.0,
                "ml_readiness_score": float(slot_r.get("readiness_score") or (mp["readiness_score"] if mp else 74.0)),
                "ml_risk_tier": str(slot_r.get("risk_tier") or (mp["risk_tier"] if mp else "GREEN_READY")),
                "ml_quadrant": str(slot_r.get("quadrant") or (mp["quadrant"] if mp else "Q1_FRESH_STRONG")),
                "ml_tactical_role": ml_role,
                "ml_freshness": float(mp["physiological_freshness"]) if mp else 80.0,
                "ml_trend": float(mp["athletic_trend_score"]) if mp else 72.0,
                "recommended_minutes_cap": "正常90m",
                "tactical_slot": str(slot_r.get("slot_code") or ""),
                "tactical_slot_idx": int(slot_r.get("slot_idx") or 99),
                "p_start": float(slot_r["p_start"]) if slot_r.get("p_start") is not None else None,
                "slot_backups": [b["player_name"] for b in (slot_r.get("backups") or [])],
                "is_strategic_rotated_starter": bool(rot_meta is not None),
                "rotation_reason_codes": list(rot_meta.get("reason_codes") or []) if rot_meta else [],
                "eb_npxg_p90": eb_stats["eb_npxg_p90"],
                "eb_xa_p90": eb_stats["eb_xa_p90"],
                "eb_chances_p90": eb_stats["eb_chances_p90"],
                "eb_rating": eb_stats["eb_rating"],
                "hit_rate": eb_stats["hit_rate"],
                "n_apps_30m": eb_stats["n_apps_30m"],
                "top3_xg_share": eb_stats["top3_xg_share"],
                "low_xg_match_rate": eb_stats["low_xg_match_rate"],
                "high_concentration_volatility": eb_stats["high_concentration_volatility"],
                "consistency_score": eb_stats["consistency_score"],
                "season_goals": eb_stats["total_goals"],
                "season_assists": eb_stats["total_assists"],
                "recent_start_affinity": float((rot_meta or {}).get("league_start_share") or 0.0),
                "_sel_score": float(slot_r.get("assignment_score") or 50.0),
            })

    # Project Starting XI: strictly prefer Engine 3.5 Hungarian 2D slot assignment when available!
    projected_xi_keys: set[str] = set()
    if e35 is not None and len(e35_xi_by_pid) == 11:
        for rec in enriched:
            if (
                int(rec["player_id"]) in e35_xi_by_pid
                and (not rec["is_injured_or_unavail"])
                and (not rec["_is_custom_rested"])
            ):
                projected_xi_keys.add(rec["_p_key"])
    else:
        by_line_pool: Dict[str, List[Dict[str, Any]]] = {ln: [] for ln in ("GK", "DEF", "MID", "FWD")}
        for rec in enriched:
            ln = rec.get("line", "MID")
            if ln not in by_line_pool:
                ln = "MID"
            by_line_pool[ln].append(rec)
        for ln in ("GK", "DEF", "MID", "FWD"):
            pool = sorted(by_line_pool[ln], key=lambda x: (-x["_sel_score"], -int(x.get("window_mins", 0))))
            quota = slots.get(ln, 1)
            picked = [x for x in pool if (not x["is_injured_or_unavail"]) and (not x["_is_custom_rested"])][:quota]
            for x in picked:
                projected_xi_keys.add(x["_p_key"])

    if len(projected_xi_keys) < 11:
        rem = [
            x for x in sorted(enriched, key=lambda r: -r["_sel_score"])
            if (not x["is_injured_or_unavail"]) and (not x["_is_custom_rested"]) and x["line"] != "GK" and x["_p_key"] not in projected_xi_keys
        ]
        for x in rem[: 11 - len(projected_xi_keys)]:
            projected_xi_keys.add(x["_p_key"])

    # Build RL governance lookup BEFORE 990m allocation so protected starters receive 60-63m caps coherently!
    rl_gov_by_pid: Dict[int, Dict[str, Any]] = {}
    rl_gov_payload = (e35.get("rl_rotation_governance") if e35 else None) or {}
    if isinstance(rl_gov_payload, dict) and rl_gov_payload.get("available"):
        for gr in rl_gov_payload.get("players") or []:
            if gr.get("player_id") is not None:
                rl_gov_by_pid[int(gr["player_id"])] = gr

    # Allocate exact IFAB <= 5-substitution 990-minute physical budget across XI and bench
    line_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    xi_recs = sorted(
        [r for r in enriched if r["_p_key"] in projected_xi_keys],
        key=lambda x: (int(x.get("tactical_slot_idx", 99)), line_order.get(x["line"], 9), -int(x.get("window_mins", 0))),
    )
    for r in xi_recs:
        pid_alloc = int(r.get("player_id") or 0)
        gr_alloc = rl_gov_by_pid.get(pid_alloc) or {}
        if gr_alloc:
            r["rl_recommended_action"] = str(gr_alloc.get("rl_recommended_action") or "")
            r["ifab_protection_rank"] = gr_alloc.get("ifab_protection_rank")
            r["replacement_player_name"] = str(gr_alloc.get("replacement_player_name") or "")
    bench_recs = sorted(
        [
            r for r in enriched
            if (r["_p_key"] not in projected_xi_keys)
            and (not r["is_injured_or_unavail"])
            and (not r["_is_custom_rested"])
        ],
        key=lambda x: (
            -int(bool(x.get("is_strategic_rotated_starter"))),
            -(float(x.get("eb_npxg_p90", 0.0)) + float(x.get("eb_xa_p90", 0.0)) + 0.15 * (float(x.get("eb_rating", 6.8)) - 6.5)),
            -int(x.get("window_mins", 0)),
        ),
    )
    st_mins_alloc, bn_mins_alloc = allocate_990m_five_sub_minutes(xi_recs, bench_recs, max_subs=5)
    alloc_mins_by_key: Dict[str, int] = {}
    for r, m_val in zip(xi_recs, st_mins_alloc):
        alloc_mins_by_key[r["_p_key"]] = int(m_val)
    for r, m_val in zip(bench_recs, bn_mins_alloc):
        alloc_mins_by_key[r["_p_key"]] = int(m_val)

    # Compute zero-centered tactical channel leverage multiplier strictly by flank/slot (CBs stay neutral 1.0!)
    def _raw_role_channel_factor(ml_role: str, line: str, slot_code: str = "") -> float:
        if line == "GK" or not ch_lev:
            return 1.0
        sc = str(slot_code or "").upper()
        # Center-backs never receive attacking forward-run channel boost
        if ml_role == "CB" or sc in ("CB", "LCB", "RCB", "CCB"):
            return 1.0
        if sc in ("LWB", "LAM"):
            return clamp(left_hs_lev, 0.90, 1.12)
        if sc in ("RWB", "RAM"):
            return clamp(right_hs_lev, 0.90, 1.12)
        if sc in ("LB", "LW", "LM", "LWF"):
            return clamp(left_wing_lev, 0.90, 1.12)
        if sc in ("RB", "RW", "RM", "RWF"):
            return clamp(right_wing_lev, 0.90, 1.12)
        if ml_role in ("WB_FB", "AM_W"):
            return clamp(wide_lev, 0.90, 1.12)
        return clamp(center_lev, 0.90, 1.12)

    xi_outfield_raw_factors = [
        _raw_role_channel_factor(r["ml_tactical_role"], r["line"], str(r.get("tactical_slot") or ""))
        for r in enriched
        if r["_p_key"] in projected_xi_keys
        and r["line"] != "GK"
        and r["ml_tactical_role"] != "CB"
        and str(r.get("tactical_slot") or "").upper() not in ("CB", "LCB", "RCB", "CCB")
    ]
    xi_factor_mean = (sum(xi_outfield_raw_factors) / len(xi_outfield_raw_factors)) if xi_outfield_raw_factors else 1.0
    if xi_factor_mean <= 0.1:
        xi_factor_mean = 1.0

    # V6.0 Schedule-Aware & MC Game-State Context Setup (Double-Counting Invariant #4)
    fx_meta = preview_core.get("fixture") or {}
    env_e3 = (engine3_tactical or {}).get("environment") if isinstance(engine3_tactical, dict) else {}
    env_deltas_e3 = (env_e3.get("environment_deltas") or {}) if isinstance(env_e3, dict) else {}
    our_res_int_mod = float(env_deltas_e3.get("our_residual_intensity_mod", env_deltas_e3.get("intensity_mod", 1.0)))
    exp_npxg_f_no_env = exp_npxg_f / max(our_res_int_mod, 0.75)
    team_net_edge_no_env = (exp_npxg_f_no_env - exp_npxg_a) - (base_npxg_f - base_npxg_a)

    opp_base_meta = (expected.get("opponent_baseline") or {}) if isinstance(expected, dict) else {}
    opp_net_xg = float(opp_base_meta.get("opp_smoothed_xg_for", cfg.get("league_prior_npxg", 1.32))) - float(
        opp_base_meta.get("opp_smoothed_xg_against", cfg.get("league_prior_npxga", 1.32))
    )
    curr_opp_strength_pct = clamp(0.50 + 0.25 * opp_net_xg, 0.12, 0.95)
    u_curr_pre = compute_fixture_importance(
        competition_id=int(fx_meta.get("competition_id") or 0),
        competition_name=str(fx_meta.get("competition") or ""),
        opp_strength_pct=curr_opp_strength_pct,
        is_home=bool(fx_meta.get("is_home", True)),
    )

    hours_to_next_pre: Optional[float] = None
    next_opp_name_pre = ""
    u_next_pre = 0.55
    upcoming_10d_pre = 0
    is_dead_rubber_pre = bool(((env_e3.get("stakes") or {}).get("is_dead_rubber", False)) if isinstance(env_e3, dict) else False)
    try:
        if eff_ref_utc is not None:
            hz_pre = store.environment.get_lookahead_fixtures(
                tid,
                eff_ref_utc,
                target_match_id=fx_meta.get("match_id"),
                horizon_days=10,
            )
            if hz_pre is not None and not hz_pre.empty:
                upcoming_10d_pre = int(len(hz_pre))
                r0_h = hz_pre.iloc[0]
                f0_ko = pd.Timestamp(r0_h["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
                hours_to_next_pre = max((f0_ko - eff_ref_utc).total_seconds() / 3600.0, 24.0)
                next_opp_name_pre = str(r0_h.get("opponent_name") or "")
                next_opp_id_h = int(r0_h.get("opponent_id") or 0)
                opp_map_h = store.baselines.get_opponent_map() if next_opp_id_h > 0 else {}
                next_ob = opp_map_h.get(next_opp_id_h) if next_opp_id_h > 0 else None
                if next_ob:
                    n_net = float(next_ob.get("xg_for", next_ob.get("xg_for_p90", 1.32))) - float(
                        next_ob.get("xg_against", next_ob.get("xg_against_p90", 1.32))
                    )
                    next_str_pct = clamp(0.50 + 0.25 * n_net, 0.15, 0.95)
                else:
                    next_str_pct = 0.58
                u_next_pre = compute_fixture_importance(
                    competition_id=int(r0_h.get("competition_id") or 0),
                    competition_name=str(r0_h.get("competition_name") or ""),
                    opp_strength_pct=next_str_pct,
                    is_home=bool(r0_h.get("is_home", True)),
                )
    except Exception:
        pass

    unavail_hist_df = None
    try:
        unavail_hist_df = store.players.get_team_unavailable_history(tid)
    except Exception:
        unavail_hist_df = None
    start_shares_pre = compute_injury_excluded_start_share(
        df_team_hist,
        unavail_hist_df,
        tid,
        before_utc=eff_ref_utc,
    )

    mc_tl_pre = (
        (match_simulation or {}).get("mc_timeline_15m")
        if isinstance(match_simulation, dict) and (match_simulation or {}).get("mc_timeline_15m")
        else compute_mc_timeline_15m(
            lam_for=max(exp_npxg_f, 0.25),
            lam_ag=max(exp_npxg_a, 0.25),
            our_tempo_weights=(tf.get("our_tempo_weights_15m") if tf else None),
            opp_tempo_weights=(tf.get("opp_tempo_weights_15m") if tf else None),
            n_sims=2000,
        )
    )
    # Derive genuine causal pre-match possession expectation from expected tilt + team/opp possession profiles
    explicit_poss_pre = (tf.get("expected_our_possession_pct") if tf else None) or (
        (expected.get("raw_metrics") or {}).get("possession_pct")
    )
    if explicit_poss_pre is not None:
        expected_poss_pre = float(clamp(float(explicit_poss_pre), 34.0, 66.0))
    else:
        exp_tilt_val = float((expected.get("raw_metrics") or {}).get("half_pitch_tilt", 0.50))
        tilt_poss = clamp(50.0 + (exp_tilt_val - 0.50) * 65.0, 34.0, 66.0)
        our_poss_h: Optional[float] = None
        try:
            _df_tm_p = store.matches.get_team_matches(tid, ascending=True)
            if _df_tm_p is not None and not _df_tm_p.empty and "possession_pct" in _df_tm_p.columns:
                if eff_ref_utc is not None and "kickoff_utc" in _df_tm_p.columns:
                    _ko_s = pd.to_datetime(_df_tm_p["kickoff_utc"]).dt.tz_localize(None)
                    _df_tm_p = _df_tm_p[_ko_s < eff_ref_utc]
                if not _df_tm_p.empty and _df_tm_p["possession_pct"].notna().any():
                    our_poss_h = float(_df_tm_p["possession_pct"].dropna().tail(15).mean())
        except Exception:
            our_poss_h = None
        _opp_p_dict = (
            (preview_core.get("opponent_profile") or {})
            if isinstance(preview_core, dict)
            else {}
        ) or (
            ((engine3_tactical or {}).get("opponent_profile") or {})
            if isinstance(engine3_tactical, dict)
            else {}
        )
        _raw_opp_poss = (
            (_opp_p_dict.get("season_stats") or {}).get("possession_pct")
            if isinstance(_opp_p_dict, dict)
            else None
        ) or (
            _opp_p_dict.get("avg_possession_pct") if isinstance(_opp_p_dict, dict) else None
        ) or tf.get("opp_avg_possession_pct")
        opp_poss_h = float(_raw_opp_poss) if _raw_opp_poss is not None else None
        if our_poss_h is not None and opp_poss_h is not None:
            hist_blend_poss = clamp(50.0 + 0.5 * (our_poss_h - opp_poss_h), 34.0, 66.0)
            expected_poss_pre = round(0.65 * tilt_poss + 0.35 * hist_blend_poss, 1)
        else:
            expected_poss_pre = round(tilt_poss, 1)

    # Precompute per-player conservation elasticity & XI mean elasticity (zero-mean relative shift!)
    elast_by_key: Dict[str, float] = {}
    xi_elasts: List[float] = []
    for rec in enriched:
        pid_e = int(rec.get("player_id") or 0)
        mp_e = ml_by_pid.get(pid_e) or ml_by_name.get(str(rec.get("player_name") or "").strip().lower())
        slot_e = e35_xi_by_pid.get(pid_e)
        s_share_e = float(
            start_shares_pre.get(pid_e)
            if pid_e in start_shares_pre
            else ((slot_e or {}).get("injury_excluded_start_share") or rec.get("recent_start_affinity") or 0.0)
        )
        rtp_e = float((mp_e or {}).get("injury_return_risk") or 0.0)
        lp_e = clamp(float(rec.get("atl_eq", 0.0)) / 95.0, 0.0, 1.5)
        e_i = compute_player_conservation_elasticity(
            role=rec["ml_tactical_role"],
            league_start_share=s_share_e,
            load_pressure=lp_e,
            age=float(rec.get("age", 26.0)),
            injury_return_risk=rtp_e,
        )
        elast_by_key[rec["_p_key"]] = e_i
        if rec["_p_key"] in projected_xi_keys and rec["line"] != "GK":
            xi_elasts.append(e_i)
    xi_mean_elast = (sum(xi_elasts) / len(xi_elasts)) if xi_elasts else 0.70

    # Pass 1: compute raw individual expectations (EB-shrunk npxG/xA, MC context multipliers & 8-dim/5-dim radars)
    all_projected: List[Dict[str, Any]] = []
    for rec in enriched:
        line = rec["line"]
        pid_r = int(rec.get("player_id") or 0)
        is_xi = rec["_p_key"] in projected_xi_keys
        ml_score = rec["ml_readiness_score"]
        ml_quad = rec["ml_quadrant"]
        ml_tier = rec["ml_risk_tier"]
        is_rested = bool(rec.get("_is_custom_rested"))
        is_rot_starter = bool(rec.get("is_strategic_rotated_starter"))
        slot_u = str(rec.get("tactical_slot") or "").upper()
        is_cb_role = (rec["ml_tactical_role"] == "CB") or (slot_u in ("CB", "LCB", "RCB", "CCB"))

        if rec["is_injured_or_unavail"]:
            role_status = "伤停/缺阵"
            exp_mins = 0
        elif is_rested:
            role_status = "指定轮休（推演）"
            exp_mins = 0
        elif is_xi:
            exp_mins = int(alloc_mins_by_key.get(rec["_p_key"], 90))
            slot_prefix = f"[{rec['tactical_slot']}] " if rec.get("tactical_slot") else ""
            if line != "GK" and (ml_quad == "Q2_OVERLOAD_RISK" or ml_tier == "RED_HIGH_RISK" or exp_mins <= 65):
                role_status = f"{slot_prefix}预计首发·{exp_mins}m保护"
            else:
                role_status = f"{slot_prefix}预计首发"
        else:
            exp_mins = int(alloc_mins_by_key.get(rec["_p_key"], 0))
            if is_rot_starter:
                role_status = "战略轮休主力（替补待命）" if exp_mins > 0 else "战略轮休主力（留力下轮）"
            elif line != "GK" and ml_tier == "RED_HIGH_RISK":
                role_status = "高危建议轮休"
            elif exp_mins > 0:
                role_status = "预计替补登场"
            else:
                role_status = "替补席待命"

        min_factor = exp_mins / 90.0
        rd_val = ml_score if ml_score is not None else 72.0
        rd_mod = 1.0 if line == "GK" else clamp(1.0 + (rd_val - 72.0) / 300.0, 0.88, 1.06)
        raw_ch_lev = (
            1.0
            if (line == "GK" or is_cb_role)
            else _raw_role_channel_factor(rec["ml_tactical_role"], line, slot_u)
        )
        ch_share_mult = (
            1.0
            if (line == "GK" or is_cb_role)
            else clamp(raw_ch_lev / xi_factor_mean, 0.90, 1.12)
        )

        base_r = float(rec.get("eb_rating") or rec.get("rating_avg_15m") or 6.85)
        e_i = float(elast_by_key.get(rec["_p_key"], 0.0))
        ctx_mins_eval = float(exp_mins) if exp_mins > 0 else 90.0
        p_ctx = compute_prematch_mc_player_context(
            mc_timeline_15m=mc_tl_pre,
            is_starter=is_xi if exp_mins > 0 else True,
            expected_mins=ctx_mins_eval,
            role=rec["ml_tactical_role"],
            base_rating=base_r,
            team_net_edge_no_env=team_net_edge_no_env,
            u_curr=u_curr_pre,
            u_next=u_next_pre,
            hours_to_next=hours_to_next_pre,
            upcoming_matches_10d=upcoming_10d_pre,
            is_dead_rubber=is_dead_rubber_pre,
            player_elasticity=e_i,
            xi_mean_elasticity=xi_mean_elast,
            expected_poss_pct=expected_poss_pre,
            expected_z_tempo=0.0,
            ctx_params=player_ctx_params,
        )
        ctx_mults = p_ctx["multipliers"]
        tl_ctx_pre = p_ctx["timeline_context"]
        m_att_mc = float(ctx_mults["m_att"])
        m_def_mc = float(ctx_mults["m_def_vol"])
        c_sched_p = float(p_ctx["c_sched_player"])

        p_hist_r = (
            df_team_hist[df_team_hist["player_id"] == pid_r]
            if (not df_team_hist.empty and pid_r > 0)
            else pd.DataFrame()
        )
        prof_r = master_profiles.get(pid_r) or {}
        player_radar_pre = compute_player_multidim_radar(
            player_id=pid_r,
            player_name=str(rec.get("player_name") or ""),
            coarse_role=rec["ml_tactical_role"],
            season_history_df=p_hist_r,
            context_multipliers=ctx_mults,
            tl_ctx=tl_ctx_pre,
            poss_pct=expected_poss_pre,
            actual_match_row=None,
            formation=primary_formation,
            slot_code=slot_u,
            position_ids_desc=str(prof_r.get("position_ids_desc") or ""),
            minutes_for_shrink=ctx_mins_eval,
            k_radar_mins=float((player_ctx_params or {}).get("radar_shrink_k_mins", 30.0)),
        )

        season_base_rating = round(base_r, 2)
        pre_rating_neutral = round(
            clamp(base_r + 0.16 * team_net_edge_no_env + (0.0 if line == "GK" else (rd_val - 72.0) * 0.006), 5.8, 8.3),
            2,
        )

        gk_matches_season = 0
        if line == "GK":
            exp_xg = 0.0
            exp_xa = 0.0
            exp_chances = 0.0
            exp_def = 0.0
            exp_xgot_faced = round(exp_npxg_a * 1.08 * min_factor, 2) if exp_mins > 0 else 0.0
            win_90 = max(float(rec.get("window_mins", 90)) / 90.0, 1.0)
            win_gp = float(rec.get("gk_goals_prevented", 0.0))
            sgk_pid = int(sgk.get("our_gk_player_id") or 0)
            sgk_name = str(sgk.get("our_gk_name") or "").strip().lower()
            is_model_gk = (
                sgk.get("our_gk_goals_prevented_p90") is not None
                and (
                    (sgk_pid > 0 and sgk_pid == pid_r)
                    or (sgk_name and sgk_name == str(rec.get("player_name") or "").strip().lower())
                )
            )
            if is_model_gk:
                gp_p90 = float(sgk["our_gk_goals_prevented_p90"])
                gk_matches_season = int(sgk.get("our_gk_matches") or 0)
            else:
                gp_p90 = win_gp / win_90
            # Strictly aligned with scoreline.py eff_gk_shrink & GK_MAX_DELTA = 0.25
            exp_gp = round(clamp(eff_gk_shrink * (gp_p90 + ml_gk_delta), -0.25, 0.25) * min_factor, 2) if exp_mins > 0 else 0.0
            exp_rating = round(clamp(base_r + 0.08 * (def_pressure_scale - 1.0), 6.0, 8.2), 2) if exp_mins > 0 else None
        else:
            exp_xg = (
                float(rec.get("eb_npxg_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * m_att_mc * min_factor
                if exp_mins > 0
                else 0.0
            )
            exp_xa = (
                float(rec.get("eb_xa_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * m_att_mc * min_factor
                if exp_mins > 0
                else 0.0
            )
            exp_chances = (
                round(float(rec.get("eb_chances_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * m_att_mc * min_factor, 1)
                if exp_mins > 0
                else 0.0
            )
            exp_def = (
                round(float(rec.get("def_actions_p90", 0.0)) * def_pressure_scale * rd_mod * m_def_mc * min_factor, 1)
                if exp_mins > 0
                else 0.0
            )
            exp_xgot_faced = None
            exp_gp = None
            gp_p90 = None
            exp_rating = float(p_ctx["expected_rating"]) if exp_mins > 0 else None

        mp_r = ml_by_pid.get(pid_r) or ml_by_name.get(str(rec.get("player_name") or "").strip().lower()) or {}
        slot_r_info = e35_xi_by_pid.get(pid_r) or {}
        gov_r = rl_gov_by_pid.get(pid_r) or {}
        ctx_tag_zh = (
            fmt_context_tag_zh(
                is_starter=is_xi,
                minutes=exp_mins,
                sub_on_min=0 if is_xi else max(90 - exp_mins, 55),
                entry_gd=float(tl_ctx_pre.get("entry_gd", 0.0)),
                w_lead2_plus=float(tl_ctx_pre.get("w_lead2_plus", 0.0)),
                c_sched_player=c_sched_p,
                hours_to_next=hours_to_next_pre,
                next_opponent_name=next_opp_name_pre,
                is_prematch=True,
            )
            if exp_mins > 0
            else ""
        )

        out_row = {k: v for k, v in rec.items() if not k.startswith("_")}
        out_row.update({
            "projected_role_status": role_status,
            "is_projected_xi": is_xi,
            "expected_mins": exp_mins,
            "fine_tactical_role": str(player_radar_pre["fine_role"]),
            "season_base_rating": season_base_rating,
            "pre_rating": pre_rating_neutral if exp_mins > 0 else None,
            "exp_rating": exp_rating,
            "is_short_sub_exposure": bool(exp_mins > 0 and ((not is_xi) or exp_mins < 45)),
            "c_sched_player": c_sched_p,
            "schedule_conservation": p_ctx["schedule_conservation"],
            "context_multipliers": ctx_mults,
            "context_tag_zh": ctx_tag_zh,
            "player_radar": player_radar_pre,
            "exp_xg": exp_xg,
            "exp_xa": exp_xa,
            "exp_goal_involvement": round(exp_xg + exp_xa, 2),
            "exp_chances_created": exp_chances,
            "exp_def_actions": exp_def,
            "exp_xgot_faced": exp_xgot_faced,
            "exp_goals_prevented": exp_gp,
            "gk_goals_prevented_p90": round(gp_p90, 2) if gp_p90 is not None else None,
            "gk_matches_season": gk_matches_season if line == "GK" else None,
            "tactical_channel_leverage": round(ch_share_mult, 3),
            "exp_turnover_risk_scale": round(opp_ppda_pressure_scale, 3) if line != "GK" else 1.0,
            # V6.0 Pass-0 Effort & Pass-1 RL Rotation Governance Fields (L1 Additive)
            "expected_physical_score": float(mp_r.get("expected_physical_score")) if mp_r.get("expected_physical_score") is not None else out_row.get("ml_readiness_score"),
            "effort_channel": str(mp_r.get("effort_channel") or player_radar_pre.get("effort_channel") or "EVENT_LOCOMOTOR_PROXY"),
            "effort_obs_index": mp_r.get("effort_obs_index"),
            "effort_tact_expected_index": mp_r.get("effort_tact_expected_index"),
            "effort_alert_code": str(mp_r.get("effort_alert_code") or "NONE"),
            "post_fifa_window_alert": bool(mp_r.get("post_fifa_window_alert", False)),
            "rl_recommended_action": str(gov_r.get("rl_recommended_action") or slot_r_info.get("rl_recommended_action") or mp_r.get("rl_recommended_action_base") or ("GK_AVAILABLE_90M" if line == "GK" else "A3_STARTER_FULL")),
            "rl_protection_gain": float(gov_r.get("rl_protection_gain") if gov_r.get("rl_protection_gain") is not None else (slot_r_info.get("rl_protection_gain") or 0.0)),
            "qualified_backup_available": bool(gov_r.get("qualified_backup_available", slot_r_info.get("qualified_backup_available", True))),
            "replacement_player_name": str(gov_r.get("replacement_player_name") or slot_r_info.get("replacement_player_name") or ""),
            "estimated_replacement_drop_pct": float(gov_r.get("estimated_replacement_drop_pct") if gov_r.get("estimated_replacement_drop_pct") is not None else (slot_r_info.get("estimated_replacement_drop_pct") or 0.0)),
            "depth_warning_code": str(gov_r.get("depth_warning_code") or slot_r_info.get("depth_warning_code") or "NONE"),
            "ifab_protection_rank": gov_r.get("ifab_protection_rank", slot_r_info.get("ifab_protection_rank")),
            "counterfactual_freshness_next": dict(gov_r.get("counterfactual_freshness_next") or mp_r.get("counterfactual_freshness_next") or {}),
            "_raw_ch_lev": raw_ch_lev,
            "_is_cb_role": is_cb_role,
            "_is_rested": is_rested,
        })
        all_projected.append(out_row)

    # Pass 2: Exact Hamilton Largest-Remainder conservation of team npxG & xA across active outfield players
    cons_xg, cons_xa = conserve_team_xg_xa_budget(
        all_projected,
        target_npxg=exp_npxg_f,
        target_xa=exp_npxg_f * causal_xa_ratio,
        scale_mins=1.0,
    )
    for row, vx, va in zip(all_projected, cons_xg, cons_xa):
        row["exp_xg"] = vx
        row["exp_xa"] = va
        row["exp_goal_involvement"] = round(vx + va, 2)

        line = row["line"]
        is_cb_role = bool(row.pop("_is_cb_role", False))
        is_rested = bool(row.pop("_is_rested", False))
        raw_ch_lev = float(row.pop("_raw_ch_lev", 1.0))
        ml_quad = row["ml_quadrant"]
        ch_share_mult = float(row["tactical_channel_leverage"])
        exp_xgot_faced = row["exp_xgot_faced"]

        notes: List[str] = []
        if row["is_injured_or_unavail"]:
            notes.append(f"官方伤停池排除（{row['injury_status_label']}）")
        elif is_rested:
            notes.append("按指定推演情景轮休，重点保留主力体能")
        elif row.get("is_strategic_rotated_starter"):
            rot_r_meta = rot_out_by_pid.get(int(row.get("player_id") or 0))
            from src.app.rendering.theme import is_sandwich_rotation
            if is_sandwich_rotation(rot_r_meta):
                notes.append("夹心赛/杯赛战略轮休主力，保留体能迎战下轮硬仗")
            else:
                notes.append("近期连续高负荷保护轮换，替补待命保留后手")
        elif ml_quad == "Q2_OVERLOAD_RISK":
            notes.append("近期负荷逼近上限，建议60分钟左右保护换下")
        elif ml_quad == "Q3_FATIGUE_COLLAPSE":
            notes.append("体能预期下调·透支高危，建议轮休或替补控时")
        elif ml_quad == "Q4_NON_LOAD_DECLINE":
            notes.append("负荷充沛但跑动/状态预期异常偏低，赛前需第10项核实")
        elif line == "GK":
            if int(row.get("expected_mins") or 0) == 0:
                notes.append("替补门将待命，体能储备充沛")
            else:
                gp_p90_v = row.get("gk_goals_prevented_p90")
                gp_m_v = int(row.get("gk_matches_season") or 0)
                gp_rate_txt = f"（近{gp_m_v}场场均 {gp_p90_v:+.2f}，本场模型收缩预计 {row['exp_goals_prevented']:+.2f} 球）" if (gp_p90_v is not None and row.get("exp_goals_prevented") is not None and gp_m_v > 0) else (f"，本场收缩后预计化解 {row['exp_goals_prevented']:+.2f} 球" if row.get("exp_goals_prevented") is not None else "")
                notes.append(f"门将体能充沛，预计面对高危射正 {exp_xgot_faced or 0.0:.2f}{gp_rate_txt}")
        else:
            if row["exp_goal_involvement"] >= 0.35:
                if row.get("high_concentration_volatility"):
                    notes.append("高上限终结爆点，但产出集中于少数大胜场次（稳定性偏波动）")
                else:
                    notes.append("核心进攻终结与稳定输出点")
            elif line == "DEF" and (float(row.get("def_actions_p90", 0.0)) >= 3.3 or float(row.get("aerials_won_p90", 0.0)) >= 2.0):
                notes.append("防线拦截与制空支柱")
            elif float(row.get("progression_passes_p90", 0.0)) >= 16.0 and line in ("MID", "DEF"):
                notes.append("后场推进与发牌节拍器")
            elif float(row.get("def_actions_p90", 0.0)) >= 4.0:
                notes.append("中后场高强度防守闸门")
            if float(row.get("c_sched_player") or 0.0) >= 0.20 and int(row.get("expected_mins") or 0) > 0:
                if next_opp_name_pre and hours_to_next_pre is not None:
                    notes.append(f"受{int(round(hours_to_next_pre))}h后战{next_opp_name_pre}影响，预期主动控速留力")
                else:
                    notes.append("受密集赛程留力影响，预期适度控速保稳")
            if not is_cb_role and row["expected_mins"] > 0:
                if ch_share_mult >= 1.04:
                    notes.append("本场战术对位通道利好，前插与接应权重上调")
                elif raw_ch_lev < 0.98 and ch_share_mult <= 0.96:
                    notes.append("对手该区域布防偏紧，需更多无球拉扯创造空间")
            if opp_ppda_pressure_scale >= 1.03 and line in ("DEF", "MID") and float(row.get("progression_passes_p90", 0.0)) >= 12.0:
                if opp_is_low_block_press:
                    notes.append("对手中低位局部围抢与对抗强度高，出球端承压与失误风险上升")
                else:
                    notes.append("对手前场逼抢强度高，出球端承压与失误风险上升")

        row["projection_note"] = "；".join(notes) if notes else ("替补席待命（本场预算未计入常规5换）" if row["expected_mins"] == 0 else "状态平稳，按常规战术角色发挥")

    projected_xi = sorted(
        [p for p in all_projected if p["is_projected_xi"]],
        key=lambda x: (int(x.get("tactical_slot_idx", 99)), line_order.get(x["line"], 9), -int(x.get("window_mins", 0))),
    )
    projected_bench = sorted(
        [p for p in all_projected if (not p["is_projected_xi"]) and (not p["is_injured_or_unavail"])],
        key=lambda x: (
            -int(x["expected_mins"] > 0),
            -int(bool(x.get("is_strategic_rotated_starter"))),
            -int(x["expected_mins"]),
            -(x["exp_goal_involvement"] + 0.1 * (x["eb_rating"] or 6.5)),
            -int(x.get("window_mins", 0)),
        ),
    )[:9]

    # Unified 60'/75' impact sub pool (active outfield predicted subs ranked by attacking/tactical impact)
    active_outfield_subs = [
        p for p in projected_bench
        if p["expected_mins"] > 0 and p["line"] != "GK"
    ]
    non_cb_subs = [p for p in active_outfield_subs if p.get("ml_tactical_role") != "CB"]
    impact_sub_pool = sorted(
        non_cb_subs or active_outfield_subs,
        key=lambda x: (
            -int(bool(x.get("is_strategic_rotated_starter"))),
            -(x["exp_goal_involvement"] + 0.12 * (float(x.get("eb_rating") or 6.8) - 6.5) + 0.03 * float(x.get("dribbles_succ_p90") or 0.0)),
            -int(x["expected_mins"]),
        ),
    )

    # Build complete unavailable watch list (merging Engine 1 players + 0-minute squad injured/suspended players!)
    unavailable_watch = [p for p in all_projected if p["is_injured_or_unavail"]]
    unav_seen_pids = {int(p.get("player_id") or 0) for p in unavailable_watch}
    for av_pid, av_info in sorted(unavail_ids.items(), key=lambda kv: str(kv[1].get("player_name") or "")):
        if av_pid in unav_seen_pids:
            continue
        mp_u = ml_by_pid.get(av_pid) or {}
        prof_u = master_profiles.get(av_pid) or {}
        pos_desc_u = str(prof_u.get("position_ids_desc") or "").upper()
        inferred_line = str(
            mp_u.get("position_line")
            or prof_u.get("latest_position_line")
            or ("GK" if "GK" in pos_desc_u else ("DEF" if any(t in pos_desc_u for t in ("CB", "LB", "RB", "WB")) else ("FWD" if any(t in pos_desc_u for t in ("ST", "LW", "RW")) else ("MID" if any(t in pos_desc_u for t in ("CM", "DM", "AM")) else "SQUAD"))))
        )
        inferred_role = str(
            mp_u.get("tactical_role")
            or prof_u.get("latest_tactical_role")
            or ("GK" if inferred_line == "GK" else "")
        )
        unavailable_watch.append({
            "player_id": av_pid,
            "player_name": str(av_info.get("player_name") or f"player_{av_pid}"),
            "line": inferred_line,
            "ml_tactical_role": inferred_role,
            "tactical_slot": "",
            "is_injured_or_unavail": True,
            "is_projected_xi": False,
            "availability_status": str(av_info.get("status") or "UNAVAILABLE_INJURED"),
            "expected_return": str(av_info.get("expected_return") or ""),
            "injury_status_label": _format_unavail_zh(av_info, "None"),
            "availability_sources": list(av_info.get("sources") or []),
            "window_mins": 0,
            "projected_role_status": "伤停/缺阵",
            "expected_mins": 0,
            "projection_note": f"官方伤停池排除（{_format_unavail_zh(av_info, 'None')}）",
        })

    by_line: Dict[str, List[Dict[str, Any]]] = {ln: [] for ln in ("GK", "DEF", "MID", "FWD")}
    for p in sorted(all_projected, key=lambda x: (0 if x["sample_tier"] == "CORE" else 1, -int(x.get("window_mins", 0)))):
        ln = p["line"] if p["line"] in by_line else "MID"
        by_line[ln].append(p)

    # Broadcaster Spotlight Cards — Multi-role system strictly from healthy projected XI
    healthy_xi = [p for p in projected_xi if not p["is_injured_or_unavail"]]
    outfield_xi = [p for p in healthy_xi if p["line"] != "GK"]
    spotlights: List[Dict[str, Any]] = []
    primary_attacking_core: Optional[Dict[str, Any]] = None
    finishing_threat_player: Optional[Dict[str, Any]] = None
    from src.app.rendering.theme import is_sandwich_rotation
    rot_starters_list = list(e35.get("rotated_out_healthy_starters") or []) if e35 else []
    rot_is_sand_sp = is_sandwich_rotation(rot_starters_list)
    rot_att_mid_brief = "、".join(
        str(r.get("player_name") or "")
        for r in rot_starters_list
        if r.get("player_name") and str(r.get("expected_role") or r.get("tactical_role") or "") not in ("CB", "GK")
    )

    def _attacking_core_score(x: Dict[str, Any]) -> float:
        gi = float(x.get("exp_xg", 0.0)) + float(x.get("exp_xa", 0.0))
        cre = float(x.get("exp_xa", 0.0)) + 0.08 * float(x.get("exp_chances_created", 0.0))
        rt_term = clamp((float(x.get("eb_rating") or x.get("rating_avg_15m") or 6.8) - 6.5) / 1.5, -0.2, 1.2)
        cons = float(x.get("consistency_score") or 0.55)
        return 0.35 * gi + 0.25 * cre + 0.20 * rt_term + 0.20 * cons

    if outfield_xi:
        non_cb_xi = [p for p in outfield_xi if p.get("ml_tactical_role") != "CB"] or outfield_xi
        top_core = max(non_cb_xi, key=lambda x: (_attacking_core_score(x), x["exp_goal_involvement"]))
        primary_attacking_core = top_core
        rot_ctx_lbl = "战略轮休" if rot_is_sand_sp else "负荷轮换"
        rot_ctx = f"（本场{rot_ctx_lbl} {rot_att_mid_brief} 后由其扛起前场核心节拍）" if rot_att_mid_brief else ""
        spotlights.append({
            "role_tag": "进攻核心 / 稳定输出引擎",
            "player_name": top_core["player_name"],
            "line": top_core["line"],
            "ml_tactical_role": top_core.get("ml_tactical_role"),
            "headline": f"本场预期进球 {top_core['exp_xg']:.2f} + 预期助攻 {top_core['exp_xa']:.2f}（预期评分 {top_core['exp_rating']}，稳定度 {top_core['consistency_score']:.2f}）{rot_ctx}",
            "detail": f"近期出勤 {top_core['window_mins']} 分钟，校正场均非点球预期进球 {top_core['eb_npxg_p90']:.2f} / 预期助攻 {top_core['eb_xa_p90']:.2f}、有效输出命中率 {top_core['hit_rate']*100:.0f}%，体能预期 {top_core.get('expected_physical_score') or top_core['ml_readiness_score'] or '—'}",
        })

        # Distinct finishing / high-ceiling threat spotlight if different from primary attacking core
        top_fin = max(non_cb_xi, key=lambda x: (x["exp_xg"], x["exp_goal_involvement"]))
        if top_fin["player_id"] != top_core["player_id"] and float(top_fin["exp_xg"]) >= 0.18:
            finishing_threat_player = top_fin
            vol_note = ""
            if top_fin.get("high_concentration_volatility"):
                vol_note = (
                    f"；波动提示：近{top_fin['n_apps_30m']}场(≥30m)前3高产场占{top_fin['top3_xg_share']*100:.0f}%非点球预期进球、"
                    f"{top_fin['low_xg_match_rate']*100:.0f}%场次预期进球低于0.15，高上限但输出起伏较大"
                )
            spotlights.append({
                "role_tag": "锋线终结 / 爆点威胁",
                "player_name": top_fin["player_name"],
                "line": top_fin["line"],
                "ml_tactical_role": top_fin.get("ml_tactical_role"),
                "headline": f"本场队内最高预期进球 {top_fin['exp_xg']:.2f}（预期助攻 {top_fin['exp_xa']:.2f}，预期评分 {top_fin['exp_rating']}）",
                "detail": f"校正场均非点球预期进球 {top_fin['eb_npxg_p90']:.2f}、射术转化 {top_fin['finishing_xgot_minus_xg']:+.2f}、有效输出命中率 {top_fin['hit_rate']*100:.0f}%{vol_note}",
            })

        used_ids = {top_core["player_id"]} | ({finishing_threat_player["player_id"]} if finishing_threat_player else set())
        prog_cands = [p for p in outfield_xi if p["player_id"] not in used_ids] or outfield_xi
        top_prog = max(prog_cands, key=lambda x: (float(x.get("progression_passes_p90", 0.0)) + 2.0 * float(x.get("eb_xa_p90", 0.0))))
        spotlights.append({
            "role_tag": "中场推进与组织核",
            "player_name": top_prog["player_name"],
            "line": top_prog["line"],
            "ml_tactical_role": top_prog.get("ml_tactical_role"),
            "headline": f"场均推进传球 {top_prog['progression_passes_p90']:.1f} 次，传球成功率 {top_prog['pass_acc_pct']:.1f}%，预期创造 {top_prog['exp_chances_created']:.1f} 次机会",
            "detail": f"在场净胜贡献 {top_prog['on_off_npxg_diff_p90'] if top_prog['on_off_npxg_diff_p90'] is not None else '—'}，校正场均预期助攻 {top_prog['eb_xa_p90']:.2f}，体能预期 {top_prog.get('expected_physical_score') or top_prog['ml_readiness_score'] or '—'}",
        })
        def_cands = [p for p in outfield_xi if p["line"] == "DEF"] or outfield_xi
        top_def = max(def_cands, key=lambda x: (float(x.get("def_actions_p90", 0.0)) + 0.5 * float(x.get("aerials_won_p90", 0.0)) - float(x.get("dribbled_past_p90", 0.0))))
        spotlights.append({
            "role_tag": "防线铁闸与高空屏障",
            "player_name": top_def["player_name"],
            "line": top_def["line"],
            "ml_tactical_role": top_def.get("ml_tactical_role"),
            "headline": f"本场预期防守拦截 {top_def['exp_def_actions']:.1f} 次，场均争顶 {top_def['aerials_won_p90']:.1f} 次、仅被过 {top_def['dribbled_past_p90']:.2f} 次",
            "detail": f"近期均分 {top_def['rating_avg_15m']:.2f}，零致命失误" if int(top_def["errors_led_shot"]) == 0 else f"近期均分 {top_def['rating_avg_15m']:.2f}，近阶段失误 {top_def['errors_led_shot']} 次",
        })
    gks_xi = [p for p in healthy_xi if p["line"] == "GK"]
    if gks_xi:
        gk0 = gks_xi[0]
        gp_p90_disp = gk0.get("gk_goals_prevented_p90")
        gp_m_disp = int(gk0.get("gk_matches_season") or 0)
        if gp_p90_disp is not None and gp_m_disp > 0:
            gk_hl = f"预计面对高危射正 {gk0['exp_xgot_faced']:.2f}，赛季近{gp_m_disp}场场均超额扑救 {gp_p90_disp:+.2f}（本场模型收缩预计 {gk0['exp_goals_prevented']:+.2f} 球；近900m窗口累计 {gk0['gk_goals_prevented']:+.2f} 球）"
        else:
            gp_p90_txt = f"（场均 {gp_p90_disp:+.2f}，本场模型收缩预计 {gk0['exp_goals_prevented']:+.2f} 球）" if gp_p90_disp is not None else ""
            gk_hl = f"预计面对高危射正 {gk0['exp_xgot_faced']:.2f}，近900m窗口累计超额扑救 {gk0['gk_goals_prevented']:+.2f} 球{gp_p90_txt}"
        spotlights.append({
            "role_tag": "门将防线兜底",
            "player_name": gk0["player_name"],
            "line": "GK",
            "ml_tactical_role": "GK",
            "headline": gk_hl,
            "detail": f"出球成功率 {gk0['pass_acc_pct']:.1f}%，长传推进 {gk0['progression_passes_p90']:.1f} 次/场，体能储备充足",
        })
    risk_cands = [
        p for p in all_projected
        if not p["is_injured_or_unavail"]
        and p["line"] != "GK"
        and p["ml_readiness_score"] is not None
        and (p["ml_risk_tier"] in ("RED_HIGH_RISK", "AMBER_WATCH") or p["ml_quadrant"] in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE"))
    ]
    if risk_cands:
        risk_cands.sort(key=lambda x: (x["ml_readiness_score"], -x["mins_14d"]))
        rk = risk_cands[0]
        q_zh = {"Q2_OVERLOAD_RISK": "负荷逼近上限", "Q3_FATIGUE_COLLAPSE": "体能预期下调·透支高危", "Q4_NON_LOAD_DECLINE": "负荷充沛但跑动预期异常偏低"}.get(str(rk["ml_quadrant"]), "需观察")
        spotlights.append({
            "role_tag": "体能预期与状态重点盯防点",
            "player_name": rk["player_name"],
            "line": rk["line"],
            "ml_tactical_role": rk.get("ml_tactical_role"),
            "headline": f"下轮体能预期 {rk.get('expected_physical_score') or rk['ml_readiness_score']:.1f}（{q_zh}），近14天出场 {rk['mins_14d']} 分钟",
            "detail": rk["projection_note"],
        })
    if impact_sub_pool:
        imp = impact_sub_pool[0]
        rot_tag = "（战略轮休主力后手）" if imp.get("is_strategic_rotated_starter") else ""
        spotlights.append({
            "role_tag": "替补席关键后手牌",
            "player_name": imp["player_name"],
            "line": imp["line"],
            "ml_tactical_role": imp.get("ml_tactical_role"),
            "headline": f"预计替补登场 {imp['expected_mins']} 分钟{rot_tag}，预期参与进球 {imp['exp_goal_involvement']:.2f}，场均过人 {imp['dribbles_succ_p90']:.1f} 次",
            "detail": f"近14天出勤 {imp['mins_14d']} 分钟、体能预期 {imp.get('expected_physical_score') or imp['ml_readiness_score'] or '—'}，适合第60至75分钟改变场上节奏",
        })

    total_projected_mins = sum(int(p["expected_mins"]) for p in all_projected)
    active_sub_count = sum(1 for p in all_projected if (not p["is_projected_xi"]) and int(p["expected_mins"]) > 0)
    sum_exp_xg = round(sum(float(p["exp_xg"]) for p in all_projected), 2)
    sum_exp_xa = round(sum(float(p["exp_xa"]) for p in all_projected), 2)

    return {
        "available": len(all_projected) > 0,
        "projected_formation": primary_formation,
        "slot_learning_source": str(e35.get("slot_learning_source") or "formation_quota") if e35 else "formation_quota",
        "rotation_propensity_applied": float(e35.get("rotation_propensity_applied") or 0.0) if e35 else 0.0,
        "projection_disclaimer": "注：以下首发由引擎3.5自适应2D槽位匹配与多源伤停真值表联合生成（严禁伤停/停赛/上场伤退球员入选），并严格遵守IFAB≤5换990m与团队npxG/xA守恒预算，非赛前1小时官方大名单。",
        "schedule_context": {
            "u_curr": u_curr_pre,
            "u_next": u_next_pre,
            "hours_to_next": round(hours_to_next_pre, 1) if hours_to_next_pre is not None else None,
            "next_opponent_name": next_opp_name_pre,
            "upcoming_matches_10d": upcoming_10d_pre,
            "is_dead_rubber": is_dead_rubber_pre,
        },
        "rl_rotation_governance": rl_gov_payload if isinstance(rl_gov_payload, dict) else {"available": False},
        "budget_conservation": {
            "total_expected_mins": total_projected_mins,
            "active_sub_count": active_sub_count,
            "sum_exp_xg": sum_exp_xg,
            "target_team_npxg_for": round(exp_npxg_f, 2),
            "sum_exp_xa": sum_exp_xa,
            "causal_xa_to_npxg_ratio": causal_xa_ratio,
        },
        "match_scaling": {
            "attack_scale_vs_season": round(att_scale, 3),
            "defense_pressure_scale_vs_season": round(def_pressure_scale, 3),
            "expected_net_npxg_shift": round(net_npxg_shift, 3),
            "team_net_edge_no_env": round(team_net_edge_no_env, 3),
        },
        "projected_xi": projected_xi,
        "projected_bench": projected_bench,
        "impact_sub_pool": impact_sub_pool,
        "primary_attacking_core": primary_attacking_core,
        "finishing_threat_player": finishing_threat_player,
        "unavailable_watch": unavailable_watch,
        "missing_first_choice_starters": list(e35.get("missing_first_choice_starters") or []) if e35 else [],
        "rotated_out_healthy_starters": rot_starters_list,
        "personnel_impact": dict(e35.get("personnel_impact") or {}) if e35 else {},
        "by_line": by_line,
        "all_players": all_projected,
        "spotlights": spotlights,
    }


def _compute_player_causal_baseline(
    hist_df: pd.DataFrame,
    player_id: int,
    line: str,
    tactical_role: Optional[str] = None,
    penalty_xg_map: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[Dict[str, float], str, int]:
    """Compute strictly zero-leakage personal per-90 baseline from prior appearances (kickoff_utc < m_ko) with 6-tier role priors."""
    role = resolve_budget_role(tactical_role, line)
    pri_r = TACTICAL_ROLE_PRIORS[role]
    prior_l = POSITION_PRIORS.get(line, POSITION_PRIORS["MID"])
    default_base = {
        "rating": pri_r["rating"],
        "xg_p90": pri_r["xg_p90"],
        "xa_p90": pri_r["xa_p90"],
        "chances_p90": pri_r["chances_p90"],
        "def_p90": prior_l["def_p90"],
        "duel_pct": prior_l["duel_pct"],
        "pass_acc": prior_l["pass_acc"],
        "gp_p90": 0.0,
    }
    if hist_df.empty:
        return default_base, "role_prior_first_sample", 0

    sub = hist_df[hist_df["player_id"] == int(player_id)]
    if sub.empty:
        return default_base, "role_prior_first_sample", 0

    mins = int(sub["minutes_played"].sum())
    if mins <= 0:
        return default_base, "role_prior_first_sample", 0

    eb = compute_player_eb_rates_and_consistency(
        sub,
        penalty_xg_map=penalty_xg_map,
        tactical_role=role,
        position_line=line,
    )
    w_prior = 180.0
    p90 = mins / 90.0
    w_obs = mins / (mins + w_prior)

    obs_def90 = float((sub["tackles_won"] + sub["interceptions"] + sub["blocks"]).sum()) / p90
    obs_gp90 = float(sub["goals_prevented"].sum()) / p90
    du_t = int(sub["duels_total"].sum())
    obs_duel_pct = (100.0 * int(sub["duels_won"].sum()) / du_t) if du_t >= 5 else prior_l["duel_pct"]
    pa_t = int(sub["passes_total"].sum())
    obs_pass_acc = (100.0 * int(sub["passes_accurate"].sum()) / pa_t) if pa_t >= 15 else prior_l["pass_acc"]

    baseline = {
        "rating": round(float(eb["eb_rating"]), 2),
        "xg_p90": round(float(eb["eb_npxg_p90"]), 4),
        "xa_p90": round(float(eb["eb_xa_p90"]), 4),
        "chances_p90": round(float(eb["eb_chances_p90"]), 2),
        "def_p90": round(w_obs * obs_def90 + (1.0 - w_obs) * prior_l["def_p90"], 2),
        "duel_pct": round(w_obs * obs_duel_pct + (1.0 - w_obs) * prior_l["duel_pct"], 1),
        "pass_acc": round(w_obs * obs_pass_acc + (1.0 - w_obs) * prior_l["pass_acc"], 1),
        "gp_p90": round(w_obs * obs_gp90, 3),
    }
    src = f"causal_prior_history ({mins}m, {len(sub)}场)"
    return baseline, src, mins


def build_post_match_player_evaluation(
    conn,
    cfg: Dict[str, Any],
    match_id: int,
    kickoff_utc: datetime,
    review_core: Dict[str, Any],
    physical_audit: Optional[Dict[str, Any]] = None,
    corpus_conn=None,
    opponent_conn=None,
    player_ctx_params: Optional[Dict[str, Any]] = None,
    engine3_tactical: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Strictly zero-leakage Post-Match Player Actual vs Expected Performance Evaluation (V6.0).
    - Personal baselines are derived ONLY from matches with `kickoff_utc < m_ko` + pre-match match context.
    - Context-conditional expectations integrate Leave-Player-Goal-Out (LPGO) per-period scoreline timeline,
      exogenous `entry_gd`, continuous minute compression (with red-card exemption), and bidirectional `C_sched`.
    - 3-Stage Hamilton Conservation: Stage 1 `season_base_xg` -> Stage 2 `pre_exp_xg` -> Stage 3 context-conditional `exp_xg`.
    - Multi-dimensional 8-dim outfield / 5-dim GK single-match radars with scalar-radar reconciliation
      (`CROSS_ROLE_BOOST_PRIMARY_SLIP` preserves `neg_reasons`) and 4-source causal attribution (`CONTEXT_CONSERVED`).
    """
    tid = int(cfg["fotmob_team_id"])
    mid = int(match_id)
    store = StorageFacade(conn)

    df_m_players = store.players.get_match_players(mid, team_id=tid, only_played=True)
    if df_m_players.empty:
        return {"available": False, "reason": "暂无本场球员技术统计明细。"}

    # Strictly causal pre-match history (kickoff_utc < m_ko) & penalty xG map
    hist_df = store.players.get_team_player_history_before(tid, kickoff_utc, only_played=True)
    try:
        pen_xg_map = store.matches.get_team_penalty_xg_by_player_match(tid, before_utc=kickoff_utc)
    except Exception:
        pen_xg_map = {}
    causal_xa_ratio = estimate_causal_xa_to_npxg_ratio(hist_df, penalty_xg_map=pen_xg_map)

    # Current match penalty xG per player (strictly for actual npxg in radar, never for expectations)
    this_match_pen_xg: Dict[int, float] = {}
    try:
        from datetime import timedelta as _td
        pm_incl = store.matches.get_team_penalty_xg_by_player_match(tid, before_utc=kickoff_utc + _td(hours=4))
        for (m_k, p_k), pxg in pm_incl.items():
            if int(m_k) == mid:
                this_match_pen_xg[int(p_k)] = float(pxg)
    except Exception:
        pass

    # Pre-match match-level scaling (strictly from pre_match_expected vs prior season baseline)
    pre_exp = review_core.get("pre_match_expected") or {}
    pre_hl = pre_exp.get("headline") or {}
    bp = review_core.get("bayesian_posterior_update") or {}
    prior_npxg_f = max(float(bp.get("prior_smoothed_npxg_for", cfg.get("league_prior_npxg", 1.32))), 0.35)
    prior_npxg_a = max(float(bp.get("prior_smoothed_npxg_against", cfg.get("league_prior_npxga", 1.32))), 0.35)
    exp_npxg_f = float(pre_hl.get("expected_npxg_for", prior_npxg_f))
    exp_npxg_a = float(pre_hl.get("expected_npxg_against", prior_npxg_a))

    att_scale = clamp(exp_npxg_f / prior_npxg_f, 0.65, 1.45)
    def_scale = clamp(exp_npxg_a / prior_npxg_a, 0.65, 1.55)
    net_shift = (exp_npxg_f - exp_npxg_a) - (prior_npxg_f - prior_npxg_a)

    env_e3 = (engine3_tactical or {}).get("environment") if isinstance(engine3_tactical, dict) else {}
    env_d = (env_e3.get("environment_deltas") or {}) if isinstance(env_e3, dict) else {}
    our_res_int = float(env_d.get("our_residual_intensity_mod", env_d.get("intensity_mod", 1.0)))
    exp_npxg_f_no_env = exp_npxg_f / max(our_res_int, 0.75)
    team_net_edge_no_env = (exp_npxg_f_no_env - exp_npxg_a) - (prior_npxg_f - prior_npxg_a)

    # Strictly causal match context & timeline events (NEVER touch future matches > kickoff_utc!)
    m_is_home = bool((review_core.get("match_info") or {}).get("is_home", True))
    m_poss = 50.0
    m_tot_mins = 90
    m_gf: Optional[int] = None
    m_ga: Optional[int] = None
    m_comp_id = 0
    m_comp_name = str((review_core.get("match_info") or {}).get("competition") or "")
    dens_mu = 155.0
    dens_sd = 25.0
    raw_dens_m = 155.0
    try:
        df_m_prior = store.matches.get_team_matches_before(tid, kickoff_utc, ascending=True)
        if df_m_prior is not None and not df_m_prior.empty and "total_duels_density" in df_m_prior.columns:
            dv = df_m_prior["total_duels_density"].dropna().astype(float).tolist()
            if len(dv) >= 4:
                dens_mu = float(sum(dv) / len(dv))
                var_d = sum((x - dens_mu) ** 2 for x in dv) / len(dv)
                dens_sd = max(float(var_d ** 0.5), 10.0)
        df_m_this = store.matches.get_team_matches(tid, ascending=True)
        if df_m_this is not None and not df_m_this.empty:
            sel_m = df_m_this[df_m_this["match_id"].astype(int) == mid]
            if not sel_m.empty:
                mr = sel_m.iloc[0]
                m_is_home = bool(mr.get("is_home", m_is_home))
                if pd.notna(mr.get("possession_pct")):
                    m_poss = float(mr["possession_pct"])
                if pd.notna(mr.get("total_mins")) and int(mr["total_mins"]) > 0:
                    m_tot_mins = int(mr["total_mins"])
                if pd.notna(mr.get("goals_for")):
                    m_gf = int(mr["goals_for"])
                if pd.notna(mr.get("goals_against")):
                    m_ga = int(mr["goals_against"])
                if pd.notna(mr.get("competition_id")):
                    m_comp_id = int(mr["competition_id"])
                if pd.notna(mr.get("competition")):
                    m_comp_name = str(mr["competition"])
                if pd.notna(mr.get("total_duels_density")):
                    raw_dens_m = float(mr["total_duels_density"])
    except Exception:
        pass

    tl_events: List[Dict[str, Any]] = []
    try:
        tl_df = store.matches.get_match_timeline_events(mid)
        if tl_df is not None and not tl_df.empty:
            tl_events = tl_df.to_dict("records")
    except Exception:
        tl_events = []

    # Strictly pre-kickoff known lookahead from `fact_schedule_horizon` (zero future-match leakage!)
    h_next: Optional[float] = None
    next_opp_name = ""
    u_next = 0.55
    up10 = 0
    try:
        hz_df = store.environment.get_lookahead_fixtures(tid, kickoff_utc, target_match_id=mid, horizon_days=10)
        if hz_df is not None and not hz_df.empty:
            up10 = int(len(hz_df))
            r0 = hz_df.iloc[0]
            f0 = pd.Timestamp(r0["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            h_next = max((f0 - kickoff_utc).total_seconds() / 3600.0, 24.0)
            next_opp_name = str(r0.get("opponent_name") or "")
            next_oid_r = int(r0.get("opponent_id") or 0) if pd.notna(r0.get("opponent_id")) else 0
            next_str_r = 0.58
            if next_oid_r > 0:
                opp_map_r = store.baselines.get_opponent_map()
                nob_r = opp_map_r.get(next_oid_r)
                if nob_r:
                    n_net_r = float(nob_r.get("xg_for", nob_r.get("xg_for_p90", 1.32))) - float(
                        nob_r.get("xg_against", nob_r.get("xg_against_p90", 1.32))
                    )
                    next_str_r = clamp(0.50 + 0.25 * n_net_r, 0.15, 0.95)
            u_next = compute_fixture_importance(
                competition_id=int(r0.get("competition_id") or 0),
                competition_name=str(r0.get("competition_name") or ""),
                opp_strength_pct=next_str_r,
                is_home=bool(r0.get("is_home", True)),
            )
    except Exception:
        pass

    opp_base_rev = (pre_exp.get("opponent_baseline") or {}) if isinstance(pre_exp, dict) else {}
    opp_net_rev = float(opp_base_rev.get("opp_smoothed_xg_for", cfg.get("league_prior_npxg", 1.32))) - float(
        opp_base_rev.get("opp_smoothed_xg_against", cfg.get("league_prior_npxga", 1.32))
    )
    u_curr = compute_fixture_importance(
        competition_id=m_comp_id,
        competition_name=m_comp_name,
        opp_strength_pct=clamp(0.50 + 0.25 * opp_net_rev, 0.12, 0.95),
        is_home=m_is_home,
    )

    unavail_hist_df = None
    master_profiles: Dict[int, Dict[str, Any]] = {}
    try:
        unavail_hist_df = store.players.get_team_unavailable_history(tid)
        master_profiles = store.players.get_player_master_profiles(team_id=tid)
    except Exception:
        pass
    start_shares = compute_injury_excluded_start_share(
        hist_df,
        unavail_hist_df,
        tid,
        before_utc=kickoff_utc,
    )

    # Index Engine 2.5 causal physical audit rows by player_id
    audit_by_pid: Dict[int, Dict[str, Any]] = {}
    if isinstance(physical_audit, dict) and physical_audit.get("available"):
        for ar in physical_audit.get("player_audit_rows", []):
            if ar.get("player_id") is not None:
                audit_by_pid[int(ar["player_id"])] = ar

    # Pass 1: Collect raw expectations & V6.0 context multipliers for 3-stage Hamilton conservation
    prelim: List[Dict[str, Any]] = []
    sum_outfield_mins = 0
    for _, r in df_m_players.iterrows():
        pid = int(r["player_id"])
        pname = str(r["player_name"])
        line = str(r["position_line"] or "MID")
        ar = audit_by_pid.get(pid)
        role = resolve_budget_role((ar.get("tactical_role") if ar else None) or r["tactical_role"], line)
        mins = int(r["minutes_played"])
        is_starter = bool(r["is_starter"])
        sub_on = int(r["sub_on_min"])
        sub_off = int(r["sub_off_min"])
        rc_val = int(r["red_cards"])
        if line != "GK" and role != "GK":
            sum_outfield_mins += mins

        base, base_src, prior_mins = _compute_player_causal_baseline(
            hist_df,
            pid,
            line,
            tactical_role=role,
            penalty_xg_map=pen_xg_map,
        )
        pre_rd = float(ar["pre_readiness"]) if (ar and ar.get("pre_readiness") is not None) else None
        post_rd = float(ar["post_readiness"]) if (ar and ar.get("post_readiness") is not None) else None
        delta_rd = float(ar["delta_readiness"]) if (ar and ar.get("delta_readiness") is not None) else None
        pre_fresh = float(ar["pre_freshness"]) if (ar and ar.get("pre_freshness") is not None) else None
        pre_atl = float(ar["pre_atl"]) if (ar and ar.get("pre_atl") is not None) else 45.0
        imm_post_fresh = float(ar["immediate_post_freshness"]) if (ar and ar.get("immediate_post_freshness") is not None) else None
        acute_drain = float(ar["acute_freshness_drain"]) if (ar and ar.get("acute_freshness_drain") is not None) else None
        next_fresh = float(ar["next_match_freshness"]) if (ar and ar.get("next_match_freshness") is not None) else None
        next_rec_h = float(ar["next_match_recovery_hours"]) if (ar and ar.get("next_match_recovery_hours") is not None) else None
        avail_trans = str(ar.get("availability_transition", "PLAYED")) if ar else "PLAYED"
        obs_y_ath = float(ar["observed_y_ath"]) if (ar and ar.get("observed_y_ath") is not None) else 0.0
        pre_quad = str(ar.get("pre_quadrant", "")) if ar else ""
        post_quad = str(ar.get("post_quadrant", "")) if ar else ""
        quad_shift = str(ar.get("quadrant_shift", "")) if ar else ""
        inj_out = bool(r["injured_sub_out"]) or (bool(ar.get("injured_sub_out")) if ar else False)

        # Strictly pre-match age & start share (never reading mutated in-match stats!)
        p_hist_sub = hist_df[hist_df["player_id"] == pid] if not hist_df.empty else pd.DataFrame()
        age_causal = float(ar.get("age") or 0.0) if ar else 0.0
        if age_causal <= 0.0:
            if not p_hist_sub.empty and "age" in p_hist_sub.columns and float(p_hist_sub["age"].iloc[-1] or 0.0) > 0:
                age_causal = float(p_hist_sub["age"].iloc[-1])
            elif pd.notna(r.get("age")) and float(r["age"]) > 0:
                age_causal = float(r["age"])
            else:
                age_causal = 26.0
        s_share_i = float(start_shares.get(pid, 0.55 if is_starter else 0.15))
        p_elast = compute_player_conservation_elasticity(
            role=role,
            league_start_share=s_share_i,
            load_pressure=clamp(pre_atl / 95.0, 0.0, 1.5),
            age=age_causal,
            injury_return_risk=0.0,
        )

        # Leave-Player-Out duels density (strictly for delta_eff_tact)
        p_dd = float(r.get("duels_total") or 0.0) + float(r.get("defensive_actions_total") or 0.0)
        z_dens_lpo = float(clamp((max(raw_dens_m - p_dd, 40.0) - dens_mu) / dens_sd, -2.5, 2.5))

        p_ctx = compute_postmatch_player_context(
            timeline_events=tl_events,
            is_home=m_is_home,
            is_starter=is_starter,
            sub_on_min=sub_on,
            sub_off_min=sub_off,
            minutes_played=mins,
            total_mins=m_tot_mins,
            player_id=pid,
            role=role,
            base_rating=base["rating"],
            team_net_edge_no_env=team_net_edge_no_env,
            u_curr=u_curr,
            u_next=u_next,
            hours_to_next=h_next,
            upcoming_matches_10d=up10,
            is_dead_rubber=False,
            player_elasticity=p_elast,
            poss_actual=m_poss,
            z_duels_density_lpo=z_dens_lpo,
            red_cards=rc_val,
            fallback_goals_for=m_gf,
            fallback_goals_against=m_ga,
            ctx_params=player_ctx_params,
        )
        ctx_mults = p_ctx["multipliers"]
        tl_ctx = p_ctx["timeline_context"]
        m_att = float(ctx_mults["m_att"])
        m_def_vol = float(ctx_mults["m_def_vol"])

        min_factor = mins / 90.0
        rd_mod = 1.0 if (line == "GK" or pre_rd is None) else clamp(1.0 + (pre_rd - 72.0) / 300.0, 0.88, 1.06)

        season_base_rating = round(float(base["rating"]), 2)
        pre_rating_neutral = float(p_ctx["pre_rating_neutral"])
        exp_rating = float(p_ctx["expected_rating"])
        raw_base_xg = (base["xg_p90"] * min_factor) if line != "GK" else 0.0
        raw_base_xa = (base["xa_p90"] * min_factor) if line != "GK" else 0.0
        raw_pre_xg = (base["xg_p90"] * att_scale * rd_mod * min_factor) if line != "GK" else 0.0
        raw_pre_xa = (base["xa_p90"] * att_scale * rd_mod * min_factor) if line != "GK" else 0.0
        raw_exp_xg = raw_pre_xg * m_att if line != "GK" else 0.0
        raw_exp_xa = raw_pre_xa * m_att if line != "GK" else 0.0
        exp_chances = round(base["chances_p90"] * att_scale * rd_mod * m_att * min_factor, 1) if line != "GK" else 0.0
        exp_def = round(base["def_p90"] * def_scale * rd_mod * m_def_vol * min_factor, 1) if line != "GK" else 0.0
        exp_gp = round(0.25 * base["gp_p90"] * min_factor, 2) if line == "GK" else 0.0

        prelim.append({
            "row": r,
            "pid": pid,
            "pname": pname,
            "line": line,
            "tactical_role": role,
            "ml_tactical_role": role,
            "minutes_played": mins,
            "base": base,
            "base_src": base_src,
            "prior_mins": prior_mins,
            "p_hist_sub": p_hist_sub,
            "ar": ar,
            "p_ctx": p_ctx,
            "pre_rd": pre_rd,
            "post_rd": post_rd,
            "delta_rd": delta_rd,
            "pre_fresh": pre_fresh,
            "imm_post_fresh": imm_post_fresh,
            "acute_drain": acute_drain,
            "next_fresh": next_fresh,
            "next_rec_h": next_rec_h,
            "avail_trans": avail_trans,
            "obs_y_ath": obs_y_ath,
            "pre_quad": pre_quad,
            "post_quad": post_quad,
            "quad_shift": quad_shift,
            "inj_out": inj_out,
            "season_base_rating": season_base_rating,
            "pre_rating": pre_rating_neutral,
            "exp_rating": exp_rating,
            "exp_chances": exp_chances,
            "exp_def": exp_def,
            "exp_gp": exp_gp,
            "_raw_base_xg": raw_base_xg,
            "_raw_base_xa": raw_base_xa,
            "_raw_pre_xg": raw_pre_xg,
            "_raw_pre_xa": raw_pre_xa,
            "_raw_exp_xg": raw_exp_xg,
            "_raw_exp_xa": raw_exp_xa,
        })

    # 3-Stage Hamilton Conservation with red-card scaling `scale_mins = min(1.0, sum_outfield_mins / 900.0)`
    scale_mins = min(1.0, float(sum_outfield_mins) / 900.0) if sum_outfield_mins > 0 else 1.0
    cons_base_xg, _cons_base_xa = conserve_team_xg_xa_budget(
        prelim,
        target_npxg=prior_npxg_f,
        target_xa=prior_npxg_f * causal_xa_ratio,
        scale_mins=scale_mins,
        xg_key="_raw_base_xg",
        xa_key="_raw_base_xa",
        mins_key="minutes_played",
    )
    cons_pre_xg, _cons_pre_xa = conserve_team_xg_xa_budget(
        prelim,
        target_npxg=exp_npxg_f,
        target_xa=exp_npxg_f * causal_xa_ratio,
        scale_mins=scale_mins,
        xg_key="_raw_pre_xg",
        xa_key="_raw_pre_xa",
        mins_key="minutes_played",
    )
    sum_raw_pre_xg = sum(float(it["_raw_pre_xg"]) for it in prelim if it["line"] != "GK")
    sum_raw_ctx_xg = sum(float(it["_raw_exp_xg"]) for it in prelim if it["line"] != "GK")
    m_att_team_ctx = clamp(sum_raw_ctx_xg / sum_raw_pre_xg, 0.75, 1.25) if sum_raw_pre_xg > 1e-6 else 1.0
    target_ctx_npxg = exp_npxg_f * m_att_team_ctx
    cons_exp_xg, cons_exp_xa = conserve_team_xg_xa_budget(
        prelim,
        target_npxg=target_ctx_npxg,
        target_xa=target_ctx_npxg * causal_xa_ratio,
        scale_mins=scale_mins,
        xg_key="_raw_exp_xg",
        xa_key="_raw_exp_xa",
        mins_key="minutes_played",
    )

    # Pass 2: Multi-dim radars, scalar-radar reconciliation & 4-source causal attribution
    all_rows: List[Dict[str, Any]] = []
    for item, season_base_xg, pre_exp_xg, exp_xg, exp_xa in zip(
        prelim, cons_base_xg, cons_pre_xg, cons_exp_xg, cons_exp_xa
    ):
        r = item["row"]
        pid = item["pid"]
        pname = item["pname"]
        line = item["line"]
        role = item["tactical_role"]
        mins = item["minutes_played"]
        base = item["base"]
        base_src = item["base_src"]
        prior_mins = item["prior_mins"]
        p_hist_sub = item["p_hist_sub"]
        ar = item["ar"] or {}
        p_ctx = item["p_ctx"]
        tl_ctx = p_ctx["timeline_context"]
        ctx_mults = p_ctx["multipliers"]
        c_sched_p = float(p_ctx["c_sched_player"])
        context_conserved_flag = bool(p_ctx["context_conserved_flag"])
        is_short_sub = bool(p_ctx["is_short_sub_exposure"])
        lev_w = float(clamp(float(p_ctx.get("leverage_weight", 1.0)), 0.30, 1.0))

        pre_rd = item["pre_rd"]
        post_rd = item["post_rd"]
        pre_fresh = item["pre_fresh"]
        imm_post_fresh = item["imm_post_fresh"]
        acute_drain = item["acute_drain"]
        next_fresh = item["next_fresh"]
        next_rec_h = item["next_rec_h"]
        avail_trans = item["avail_trans"]
        obs_y_ath = item["obs_y_ath"]
        pre_quad = item["pre_quad"]
        quad_shift = item["quad_shift"]
        inj_out = item["inj_out"]
        season_base_rating = item["season_base_rating"]
        pre_rating_val = item["pre_rating"]
        exp_rating = item["exp_rating"]
        exp_chances = item["exp_chances"]
        exp_def = item["exp_def"]
        exp_gp = item["exp_gp"]

        is_starter = bool(r["is_starter"])
        sub_on = int(r["sub_on_min"])
        sub_off = int(r["sub_off_min"])

        act_rating = round(float(r["rating"]), 2)
        goals = int(r["goals"])
        assists = int(r["assists"])
        act_xg = round(float(r["xg"]), 2)
        act_xgot = round(float(r["xgot"]), 2)
        act_xa = round(float(r["xa"]), 2)
        act_chances = int(r["chances_created"])
        act_def = int(r["tackles_won"]) + int(r["interceptions"]) + int(r["blocks"])
        du_w = int(r["duels_won"])
        du_t = int(r["duels_total"])
        act_duel_pct = round(100.0 * du_w / du_t, 1) if du_t > 0 else None
        p_acc = int(r["passes_accurate"])
        p_tot = int(r["passes_total"])
        act_pass_acc = round(100.0 * p_acc / p_tot, 1) if p_tot > 0 else None
        bcm = int(r["big_chances_missed"])
        err_shot = int(r["errors_led_shot"])
        drb_past = int(r["dribbled_past"])
        poss_lost = int(r["possession_lost"])
        recoveries = int(r["recoveries"])
        saves = int(r["saves"])
        act_gp = round(float(r["goals_prevented"]), 2)
        yc = int(r["yellow_cards"])
        rc = int(r["red_cards"])

        # V6.0 Multi-Dimensional Single-Match Player Radar (8-dim outfield / 5-dim GK, strict npxg!)
        act_row_dict = r.to_dict()
        act_row_dict["npxg"] = max(float(r["xg"]) - float(this_match_pen_xg.get(pid, 0.0)), 0.0)
        prof_p = master_profiles.get(pid) or {}
        player_radar = compute_player_multidim_radar(
            player_id=pid,
            player_name=pname,
            coarse_role=role,
            season_history_df=p_hist_sub,
            context_multipliers=ctx_mults,
            tl_ctx=tl_ctx,
            poss_pct=m_poss,
            actual_match_row=act_row_dict,
            formation=str(r.get("formation") or ""),
            slot_code="",
            position_ids_desc=str(prof_p.get("position_ids_desc") or ""),
            minutes_for_shrink=float(mins),
            k_radar_mins=float((player_ctx_params or {}).get("radar_shrink_k_mins", 30.0)),
            context_conserved_flag=context_conserved_flag,
        )
        fine_role = str(player_radar["fine_role"])
        primary_role_delta = float(player_radar["primary_role_delta"])
        cross_role_delta = float(player_radar["cross_role_delta"])
        role_divergence_code = str(player_radar["role_divergence_code"])

        # Honest Dual-Channel Effort fields from Engine 2.5 physical_audit (if available)
        eff_channel = str(ar.get("effort_channel") or player_radar.get("effort_channel") or "EVENT_LOCOMOTOR_PROXY")
        eff_obs_idx = ar.get("effort_obs_index")
        eff_tact_idx = ar.get("effort_tact_expected_index")
        eff_def_z = ar.get("effort_deficit_z")
        eff_alert = str(ar.get("effort_alert_code") or "NONE")
        opt_dist_km = ar.get("optical_distance_km")
        opt_top_spd = ar.get("optical_top_speed_kmh")
        opt_sprints = ar.get("optical_sprints")

        def _cz(v: float, tol: float = 0.005) -> float:
            return 0.0 if abs(float(v)) < tol else float(v)

        delta_rating = _cz(round(act_rating - exp_rating, 2)) if act_rating > 0 else 0.0
        delta_xg = _cz(round(act_xg - exp_xg, 2))
        two_stage_xg = (
            decompose_player_two_stage_delta(
                season_baseline_metric=season_base_xg,
                tactical_env_conditional_expected=exp_xg,
                actual_metric=act_xg,
            )
            if line != "GK"
            else None
        )
        delta_xa = _cz(round(act_xa - exp_xa, 2))
        act_gi = goals + assists
        exp_gi = round(exp_xg + exp_xa, 2)
        delta_gi = _cz(round(act_gi - exp_gi, 2))
        fin_delta = _cz(round(act_xgot - act_xg, 2))
        delta_def = _cz(round(act_def - exp_def, 1), tol=0.05)
        delta_duel_pct = _cz(round(act_duel_pct - base["duel_pct"], 1), tol=0.05) if (act_duel_pct is not None and du_t >= 4) else None
        delta_gp = _cz(round(act_gp - exp_gp, 2)) if line == "GK" else 0.0

        # Composite standardized score with primary-role radar blend & asymmetric garbage-time leverage discount
        min_damp = min(1.0, (max(mins, 1) / 45.0) ** 0.5)
        if line == "GK":
            raw_score = (
                delta_rating * 1.35
                + delta_gp * 0.90
                + 0.020 * primary_role_delta
                + 0.20 * obs_y_ath
                - 0.85 * err_shot
                - 0.85 * rc
            )
        else:
            delta_chances = clamp(act_chances - exp_chances, -3.0, 5.0)
            att_contrib = delta_gi * 0.40 + 0.25 * (delta_xg + delta_xa) + 0.10 * delta_chances
            if att_contrib > 0.0 and lev_w < 1.0:
                att_contrib *= lev_w
            eff_pen = (
                -0.18
                if (eff_def_z is not None and float(eff_def_z) <= -1.25 and not context_conserved_flag and mins >= 30)
                else 0.0
            )
            raw_score = (
                delta_rating * 1.35
                + att_contrib
                + 0.40 * fin_delta
                + 0.025 * primary_role_delta
                + 0.22 * obs_y_ath
                + (0.015 * delta_duel_pct if delta_duel_pct is not None else 0.0)
                + eff_pen
                - 0.65 * err_shot
                - 0.55 * bcm
                - 0.90 * rc
            )
        perf_score = _cz(round(clamp(raw_score * min_damp, -3.5, 3.5), 2))

        # Strict Four-Source Causal Attribution:
        # 1) TRUE_PRE_FATIGUE, 2) TACTICAL_SUPPRESSED, 3) CONTEXT_CONSERVED, 4) FORM_EXECUTION
        pos_reasons: List[str] = []
        neg_reasons: List[str] = []

        true_pre_fatigue = bool(
            (pre_fresh is not None and pre_fresh < 68.0)
            or (pre_quad in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE"))
        )
        fresh_burst = obs_y_ath >= 0.60
        tact_suppressed = bool(
            two_stage_xg is not None
            and two_stage_xg["environment_tactical_delta"] <= -0.06
            and two_stage_xg["individual_execution_delta"] >= -0.10
        )

        if line == "GK":
            if act_gp >= 0.45:
                pos_reasons.append(f"门线扑救远超预期（完成{saves}次扑救，超额化解{act_gp:+.2f}球）")
            elif act_gp <= -0.45:
                neg_reasons.append(f"门线扑救状态偏紧，未能化解对手高危射正（拯救{act_gp:+.2f}球）")
            elif delta_rating >= 0.20:
                pos_reasons.append("全场门线处理沉稳、防守指挥到位，力保防线稳固")
        else:
            # 1) Finishing & scoring
            if goals > 0 and (goals - act_xg >= 0.35 or fin_delta >= 0.30):
                pos_reasons.append(f"门前终结能力远超预期（仅凭{act_xg:.2f}预期进球便斩获{goals}球）")
            elif goals > 0:
                pos_reasons.append(f"门前把握机会果断，成功将机会兑现为{goals}粒进球")

            # 2) Creativity
            if assists > 0 or (delta_xa >= 0.14 or act_chances >= max(3, exp_chances + 1.5)):
                if assists > 0:
                    pos_reasons.append(f"前场组织串联亮眼（送出{assists}次助攻、创造{act_chances}次机会）")
                elif line == "DEF":
                    pos_reasons.append(f"后场出球与前插助攻超出预期（贡献{act_xa:.2f}预期助攻）")
                else:
                    pos_reasons.append(f"前场创造力活跃（送出{act_chances}次关键传球，预期助攻{act_xa:.2f}）")

            # 3) Cold finishing / starved attack
            if bcm >= 1:
                fat_tail = "，且赛前高负荷状态影响了临门一脚稳定性" if true_pre_fatigue else "，临门脚风偏冷（非赛前储备不足）"
                neg_reasons.append(f"门前终结效率远低于预期（错失{bcm}次绝佳机会，{act_xg:.2f}预期进球颗粒无收{fat_tail}）")
            elif act_xg >= 0.50 and goals == 0:
                fat_tail = "，大概率受到连续出战体能负荷影响" if true_pre_fatigue else "，纯属临门一脚脚风偏冷"
                neg_reasons.append(f"门前终结哑火（拿到{act_xg:.2f}预期进球却未能破门{fat_tail}）")
            elif delta_xg <= -0.25 and exp_xg >= 0.30:
                if true_pre_fatigue:
                    neg_reasons.append(
                        f"锋线存在感与终结威胁远低于预期（预期进球仅{act_xg:.2f}，大幅低于本场预期{exp_xg:.2f}），"
                        f"且赛前累积的体能负荷拖累了跑动与对抗速率"
                    )
                elif tact_suppressed:
                    neg_reasons.append(
                        f"进攻端拿球空间受整体战术对位与对手布防压缩明显（预期进球仅{act_xg:.2f} vs 预期{exp_xg:.2f}），并非单纯个人状态失常"
                    )
                else:
                    neg_reasons.append(
                        f"进攻端跑位与门前脚风偏冷（预期进球仅{act_xg:.2f} vs 预期{exp_xg:.2f}），在密集防守中缺乏有效破局手段（非体能储备不足）"
                    )
            elif (exp_xg + exp_xa) >= 0.28 and (act_xg + act_xa) <= (exp_xg + exp_xa) * 0.25 and goals == 0 and assists == 0:
                if true_pre_fatigue:
                    fat_tail = "；且赛前即存在体能负荷隐患"
                elif pre_quad == "Q4_NON_LOAD_DECLINE":
                    fat_tail = "；且赛前竞技状态已偏低、非负荷因素"
                else:
                    fat_tail = "；本场对抗与进攻参与度偏低，非体能储备不足"
                neg_reasons.append(f"攻防两端的推进与前插贡献明显不足（全场仅制造{act_xg + act_xa:.2f}预期进球+助攻{fat_tail}）")

            # 4) Duels & defense & passing composure
            if delta_duel_pct is not None and delta_duel_pct >= 12.0 and du_t >= 5:
                pos_reasons.append(f"身体对抗占据压倒性上风（对抗胜率{act_duel_pct:.0f}%，远高于常态{base['duel_pct']:.0f}%）")
            elif delta_duel_pct is not None and delta_duel_pct <= -12.0 and du_t >= 5:
                neg_reasons.append(f"身体对抗明显吃亏（胜率仅{act_duel_pct:.0f}%，远低于常态{base['duel_pct']:.0f}%），难以在贴身逼抢下拿稳球权")
            elif is_starter and mins <= 50 and act_duel_pct is not None and du_t >= 2 and act_duel_pct <= 25.0:
                lead_prefix = "半场领先提前换下保护，但" if (m_gf is not None and m_ga is not None and (m_gf - m_ga) >= 2) else "半场即被提前换下，"
                neg_reasons.append(f"{lead_prefix}上半场身体对抗偏弱（{du_t}次对抗胜率仅{act_duel_pct:.0f}%）")

            if act_def >= exp_def + 1.2 and act_def >= 4:
                pos_reasons.append(f"防线拦截与覆盖强悍（完成{act_def}次有效防守、{recoveries}次夺回球权）")
            elif line == "DEF" and delta_rating >= 0.35 and err_shot == 0 and drb_past <= 1:
                pass_txt = f"且后场出球极其稳健（传球成功率{act_pass_acc:.0f}%）" if (act_pass_acc is not None and act_pass_acc >= 86.0) else "且防守选位与协防扎实"
                pos_reasons.append(f"防守端稳如磐石、零致命失误，{pass_txt}")

            if drb_past >= 3:
                neg_reasons.append(f"一对一防守屡屡失位（全场被对手过掉{drb_past}次）")
            if poss_lost >= 16 and (act_pass_acc is not None and act_pass_acc < base["pass_acc"] - 6.0):
                neg_reasons.append(f"持球出球稳定性下滑（丢球权{poss_lost}次，传球成功率跌至{act_pass_acc:.0f}%）")

        if err_shot >= 1:
            neg_reasons.append(f"出现{err_shot}次致命失误直接送给对手射门机会")
        if rc >= 1:
            neg_reasons.append("染红离场造成球队减员代价")
        if inj_out:
            neg_reasons.append(f"第{sub_off}分钟伤退离场中断场上节奏")
        if (not is_starter) and mins <= 35 and (goals + assists >= 1 or perf_score >= 0.65):
            if fresh_burst:
                pos_reasons.append(f"第{sub_on}分钟替补奇兵登场，充沛体能与高强度冲击直接改写战局")
            else:
                pos_reasons.append(f"第{sub_on}分钟替补登场即刻见效，高效改变前场节奏")
        elif fresh_burst and line != "GK":
            pos_reasons.append("场上对抗与跑动活力拉满")

        # Radar-backed defensive/primary-role slip guarantee when CROSS_ROLE_BOOST_PRIMARY_SLIP triggers
        if role_divergence_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
            if not pos_reasons:
                pos_reasons.append(f"跨职责维度明显超预期（跨责偏离 {cross_role_delta:+.1f} 分）")
            def_d_v = float((player_radar.get("delta_scores") or {}).get("def_duel", 0.0))
            if not neg_reasons:
                if def_d_v <= -10.0:
                    neg_reasons.append(f"但本职防守对抗维度明显吃紧（防守雷达较情境预期 {def_d_v:+.1f} 分）")
                else:
                    neg_reasons.append(f"但核心主责维度低于情境预期（主责偏离 {primary_role_delta:+.1f} 分）")

        # Strict separation: NEVER emit fatigue attribution unless true_pre_fatigue holds!
        has_cause_already = any(("负荷" in x or "状态" in x or "伤退" in x or "脚风" in x) for x in neg_reasons)
        if (not has_cause_already) and obs_y_ath <= -0.35 and line != "GK" and not context_conserved_flag:
            if true_pre_fatigue:
                neg_reasons.append("赛前累积的体能负荷隐患在本场兑现，跑动与对抗明显掉速")
            elif tact_suppressed:
                neg_reasons.append("受制于对手防守站位与比赛节奏压缩，场上对抗活跃度偏低")
            else:
                neg_reasons.append("本场对抗与场上竞技活力偏低（属临场状态波动，非赛前体能储备不足）")

        has_major_event = (goals + assists >= 1) or err_shot >= 1 or rc >= 1 or bcm >= 1 or inj_out
        evaluated = (mins >= 15) or has_major_event
        genuine_pos_surprise = bool(
            (delta_rating >= 0.25 and act_rating > 0)
            or (goals + assists >= 1)
            or (delta_xg + delta_xa >= 0.20)
            or (line == "GK" and delta_gp >= 0.35)
        )

        ctx_tag_zh = fmt_context_tag_zh(
            is_starter=is_starter,
            minutes=mins,
            sub_on_min=sub_on,
            entry_gd=float(tl_ctx.get("entry_gd", 0.0)),
            w_lead2_plus=float(tl_ctx.get("w_lead2_plus", 0.0)),
            c_sched_player=c_sched_p,
            hours_to_next=h_next,
            next_opponent_name=next_opp_name,
            is_prematch=False,
        )

        if evaluated and perf_score >= 0.45 and genuine_pos_surprise and not (bcm >= 1 and goals == 0 and fin_delta <= -0.35):
            status = "OVERPERFORMED"
            # Scalar <-> Radar coherence: NEVER label an OVERPERFORMED player as CONTEXT_CONSERVED_ON_PLAN!
            if role_divergence_code == "CONTEXT_CONSERVED_ON_PLAN":
                role_divergence_code = "PRIMARY_SOLID_MATCH"
                player_radar["role_divergence_code"] = "PRIMARY_SOLID_MATCH"
            if role_divergence_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
                causes = [f"功过并存·攻强守漏：{pos_reasons[0]}；{neg_reasons[0]}"] + neg_reasons[1:2]
            else:
                causes = pos_reasons or [f"整体攻防发挥超出情境预期（评分{act_rating:.1f}高于预期{exp_rating:.1f}）"]
        elif evaluated and perf_score <= -0.45 and not (delta_rating >= 0.0 and err_shot == 0 and bcm == 0 and rc == 0):
            status = "UNDERPERFORMED"
            if role_divergence_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
                causes = [f"功过并存·攻强守漏：{pos_reasons[0]}；{neg_reasons[0]}"] + neg_reasons[1:2]
            else:
                causes = neg_reasons or [f"本场投入度与主责执行不及情境预期（评分{act_rating:.1f}低于预期{exp_rating:.1f}）"]
        else:
            if evaluated and perf_score >= 0.45 and (not genuine_pos_surprise or (bcm >= 1 and goals == 0 and fin_delta <= -0.35)):
                perf_score = round(min(perf_score, 0.44), 2)
            status = "ON_EXPECTATION"
            if role_divergence_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
                causes = [f"功过并存·攻强守漏：{pos_reasons[0]}；{neg_reasons[0]}"]
            elif role_divergence_code == "PRIMARY_TIGHT_PRESSURE" and neg_reasons:
                causes = neg_reasons[:1] + pos_reasons[:1]
            elif context_conserved_flag and err_shot == 0 and rc == 0:
                cons_txt = f"大比分领先/赛程留力控场（{ctx_tag_zh}），以稳健控球与蓄力下轮为主，执行符合情境预期"
                causes = [cons_txt] + pos_reasons[:1]
            else:
                causes = pos_reasons[:1] + neg_reasons[:1] or ["整体发挥平稳，基本符合本场情境预期"]

        # 4-Source Causal Attribution Code
        if status == "UNDERPERFORMED":
            if true_pre_fatigue:
                attribution_source = "TRUE_PRE_FATIGUE"
            elif tact_suppressed:
                attribution_source = "TACTICAL_SUPPRESSED"
            else:
                attribution_source = "FORM_EXECUTION"
        elif context_conserved_flag and err_shot == 0 and rc == 0 and status == "ON_EXPECTATION":
            attribution_source = "CONTEXT_CONSERVED"
        else:
            attribution_source = "FORM_EXECUTION"

        # Concise tip tag for diverging bar chart
        r_disp = f"{act_rating:.1f}" if act_rating > 0 else "—"
        if line == "GK":
            short_note = f"评{r_disp}(期{exp_rating:.1f}), 救{act_gp:+.2f}"
        elif goals > 0 or assists > 0:
            short_note = f"评{r_disp}(期{exp_rating:.1f}), {goals}G{assists}A"
        elif err_shot > 0:
            short_note = f"评{r_disp}, 失误{err_shot}次"
        elif bcm > 0:
            short_note = f"评{r_disp}, 错失{bcm}大机会"
        elif inj_out:
            short_note = f"评{r_disp}, {sub_off}m伤退"
        elif context_conserved_flag and status == "ON_EXPECTATION":
            short_note = f"评{r_disp} vs 期{exp_rating:.1f}·控场留力"
        else:
            short_note = f"评{r_disp} vs 期{exp_rating:.1f}"
        if role_divergence_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
            short_note = f"{short_note}·主责▼/跨责▲"

        all_rows.append({
            "player_id": pid,
            "player_name": pname,
            "line": line,
            "tactical_role": role,
            "fine_tactical_role": fine_role,
            "is_starter": is_starter,
            "minutes_played": mins,
            "sub_on_min": sub_on,
            "sub_off_min": sub_off,
            "evaluated": evaluated,
            "baseline_source": base_src,
            "prior_mins": prior_mins,
            # Transparent 3-stage rating & xG expectation bridge (V6.0 L1 Additive)
            "season_base_rating": season_base_rating,
            "pre_rating": pre_rating_val,
            "exp_rating": exp_rating,
            "actual_rating": act_rating,
            "delta_rating": delta_rating,
            "is_short_sub_exposure": is_short_sub,
            "entry_gd": float(tl_ctx.get("entry_gd", 0.0)),
            "w_lead2_plus": float(tl_ctx.get("w_lead2_plus", 0.0)),
            "c_sched_player": c_sched_p,
            "leverage_weight": lev_w,
            "context_conserved_flag": context_conserved_flag,
            "attribution_source": attribution_source,
            "context_tag_zh": ctx_tag_zh,
            "context_multipliers": ctx_mults,
            "goals": goals,
            "assists": assists,
            "season_base_xg": season_base_xg,
            "pre_exp_xg": pre_exp_xg,
            "exp_xg": exp_xg,
            "actual_xg": act_xg,
            "delta_xg": delta_xg,
            "two_stage_xg_delta": two_stage_xg,
            "actual_xgot": act_xgot,
            "finishing_delta": fin_delta,
            "exp_xa": exp_xa,
            "actual_xa": act_xa,
            "delta_xa": delta_xa,
            "exp_chances": exp_chances,
            "actual_chances": act_chances,
            "exp_def_actions": exp_def,
            "actual_def_actions": act_def,
            "delta_def_actions": delta_def,
            "base_duel_pct": base["duel_pct"],
            "actual_duel_pct": act_duel_pct,
            "delta_duel_pct": delta_duel_pct,
            "duels_total": du_t,
            "actual_pass_acc": act_pass_acc,
            "big_chances_missed": bcm,
            "errors_led_shot": err_shot,
            "dribbled_past": drb_past,
            "possession_lost": poss_lost,
            "recoveries": recoveries,
            "saves": saves,
            "exp_goals_prevented": exp_gp,
            "actual_goals_prevented": act_gp,
            "yellow_cards": yc,
            "red_cards": rc,
            "injured_sub_out": inj_out,
            "availability_transition": avail_trans,
            "pre_freshness": pre_fresh,
            "immediate_post_freshness": imm_post_fresh,
            "acute_freshness_drain": acute_drain,
            "next_match_freshness": next_fresh,
            "next_match_recovery_hours": next_rec_h,
            "pre_quadrant": pre_quad,
            "pre_readiness": pre_rd,
            "post_readiness": post_rd,
            "observed_y_ath": round(obs_y_ath, 2),
            "quadrant_shift": quad_shift,
            # V6.0 Multi-Dim Radar & Dual-Channel Effort Payload (L1 Additive)
            "player_radar": player_radar,
            "primary_role_delta": primary_role_delta,
            "cross_role_delta": cross_role_delta,
            "role_divergence_code": role_divergence_code,
            "role_divergence_label_zh": fmt_divergence_code_zh(role_divergence_code),
            "effort_channel": eff_channel,
            "effort_obs_index": eff_obs_idx,
            "effort_tact_expected_index": eff_tact_idx,
            "effort_deficit_z": eff_def_z,
            "effort_alert_code": eff_alert,
            "optical_distance_km": opt_dist_km,
            "optical_top_speed_kmh": opt_top_spd,
            "optical_sprints": opt_sprints,
            "perf_vs_exp_score": perf_score,
            "status": status,
            "causes": causes,
            "short_note": short_note,
        })

    overperformers = sorted(
        [x for x in all_rows if x["status"] == "OVERPERFORMED"],
        key=lambda x: (-x["perf_vs_exp_score"], -x["actual_rating"]),
    )
    underperformers = sorted(
        [x for x in all_rows if x["status"] == "UNDERPERFORMED"],
        key=lambda x: (x["perf_vs_exp_score"], x["actual_rating"]),
    )
    on_expectation = [x for x in all_rows if x["status"] == "ON_EXPECTATION"]

    # MVP selection (leverage-aware combined rating + perf_vs_exp_score among >= 20m or decisive G+A players)
    mvp_pool = [x for x in all_rows if x["minutes_played"] >= 20 or (x["goals"] + x["assists"] >= 1)] or all_rows
    mvp = max(
        mvp_pool,
        key=lambda x: (
            x["actual_rating"] + 0.35 * x["perf_vs_exp_score"] - (0.35 if x["role_divergence_code"] == "CROSS_ROLE_BOOST_PRIMARY_SLIP" else 0.0),
            (x["goals"] + x["assists"]) * float(x.get("leverage_weight", 1.0)),
        ),
    )

    # Opponent match players (if available in opponent_conn / corpus_conn / team_conn)
    opp_id = int((review_core.get("match_info") or {}).get("opponent_id", 0))
    opp_players_summary = _extract_opponent_match_players(mid, opp_id, team_conn=conn, corpus_conn=corpus_conn, opponent_conn=opponent_conn)

    # Diverging chart dataset (evaluated players sorted high -> low)
    chart_rows = sorted(
        [x for x in all_rows if x["evaluated"]],
        key=lambda x: (-x["perf_vs_exp_score"], -x["actual_rating"]),
    )

    return {
        "available": True,
        "schedule_context": {
            "u_curr": u_curr,
            "u_next": u_next,
            "hours_to_next": round(h_next, 1) if h_next is not None else None,
            "next_opponent_name": next_opp_name,
            "upcoming_matches_10d": up10,
        },
        "match_scaling_used": {
            "attack_scale": round(att_scale, 3),
            "defense_scale": round(def_scale, 3),
            "prior_smoothed_npxg_for": round(prior_npxg_f, 3),
            "prior_smoothed_npxg_against": round(prior_npxg_a, 3),
            "scale_mins": round(scale_mins, 4),
            "m_att_team_context_scale": round(m_att_team_ctx, 4),
            "sum_season_base_xg": round(sum(float(x["season_base_xg"]) for x in all_rows), 2),
            "sum_pre_exp_xg": round(sum(float(x["pre_exp_xg"]) for x in all_rows), 2),
            "sum_exp_xg": round(sum(float(x["exp_xg"]) for x in all_rows), 2),
            "target_prior_npxg_for_scaled": round(prior_npxg_f * scale_mins, 2),
            "target_pre_npxg_for_scaled": round(exp_npxg_f * scale_mins, 2),
            "target_exp_npxg_for_scaled": round(target_ctx_npxg * scale_mins, 2),
        },
        "mvp": mvp,
        "overperformers": overperformers,
        "underperformers": underperformers,
        "on_expectation": on_expectation,
        "all_players": sorted(all_rows, key=lambda x: (-int(x["is_starter"]), -x["minutes_played"], -x["actual_rating"])),
        "chart_rows": chart_rows,
        "opponent_match_players": opp_players_summary,
    }


def _extract_opponent_match_players(
    match_id: int,
    opp_id: int,
    team_conn,
    corpus_conn=None,
    opponent_conn=None,
) -> Dict[str, Any]:
    if opp_id <= 0:
        return {"available": False, "top_performers": [], "weak_links": [], "formation": None}
    for conn in (opponent_conn, corpus_conn, team_conn):
        if conn is None:
            continue
        try:
            df = StorageFacade(conn).players.get_match_players(match_id, team_id=opp_id, only_played=True)
            if df.empty:
                continue
            forms = [str(f).strip() for f in df[df["is_starter"] == True]["formation"].dropna().tolist() if str(f).strip()]  # noqa: E712
            form = Counter(forms).most_common(1)[0][0] if forms else None
            rows = []
            for _, r in df.iterrows():
                rows.append({
                    "player_name": str(r["player_name"]),
                    "line": str(r["position_line"] or "MID"),
                    "tactical_role": str(r["tactical_role"] or ""),
                    "minutes_played": int(r["minutes_played"]),
                    "rating": round(float(r["rating"]), 2),
                    "goals": int(r["goals"]),
                    "assists": int(r["assists"]),
                    "xg": round(float(r["xg"]), 2),
                    "xa": round(float(r["xa"]), 2),
                    "chances_created": int(r["chances_created"]),
                    "saves": int(r["saves"]),
                    "goals_prevented": round(float(r["goals_prevented"]), 2),
                    "errors_led_shot": int(r["errors_led_shot"]),
                    "big_chances_missed": int(r["big_chances_missed"]),
                })
            elig = [x for x in rows if x["minutes_played"] >= 20 and x["rating"] > 0] or rows
            top_p = sorted(elig, key=lambda x: (-x["rating"], -(x["goals"] + x["assists"])))[:3]
            weak_p = sorted(elig, key=lambda x: (x["rating"] - 0.6 * x["errors_led_shot"] - 0.3 * x["big_chances_missed"]))[:2]
            return {
                "available": True,
                "formation": form,
                "top_performers": top_p,
                "weak_links": weak_p,
            }
        except Exception:
            continue
    return {"available": False, "top_performers": [], "weak_links": [], "formation": None}
