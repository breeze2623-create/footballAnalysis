from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.math_utils import clamp
from src.engine.facade import (
    TACTICAL_ROLE_PRIORS,
    allocate_990m_five_sub_minutes,
    compute_player_eb_rates_and_consistency,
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

    # Allocate exact IFAB <= 5-substitution 990-minute physical budget across XI and bench
    line_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    xi_recs = sorted(
        [r for r in enriched if r["_p_key"] in projected_xi_keys],
        key=lambda x: (int(x.get("tactical_slot_idx", 99)), line_order.get(x["line"], 9), -int(x.get("window_mins", 0))),
    )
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

    # Pass 1: compute raw individual expectations (EB-shrunk npxG/xA & unified GK delta)
    all_projected: List[Dict[str, Any]] = []
    for rec in enriched:
        line = rec["line"]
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
                    (sgk_pid > 0 and sgk_pid == int(rec["player_id"]))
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
            exp_xg = float(rec.get("eb_npxg_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor if exp_mins > 0 else 0.0
            exp_xa = float(rec.get("eb_xa_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor if exp_mins > 0 else 0.0
            exp_chances = round(float(rec.get("eb_chances_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor, 1) if exp_mins > 0 else 0.0
            exp_def = round(float(rec.get("def_actions_p90", 0.0)) * def_pressure_scale * rd_mod * min_factor, 1) if exp_mins > 0 else 0.0
            exp_xgot_faced = None
            exp_gp = None
            gp_p90 = None
            exp_rating = (
                round(clamp(base_r + 0.16 * net_npxg_shift + (rd_val - 72.0) * 0.006, 5.8, 8.3), 2)
                if exp_mins > 0
                else None
            )

        out_row = {k: v for k, v in rec.items() if not k.startswith("_")}
        out_row.update({
            "projected_role_status": role_status,
            "is_projected_xi": is_xi,
            "expected_mins": exp_mins,
            "exp_rating": exp_rating,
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
            notes.append("夹心赛/杯赛战略轮休主力，保留体能迎战下轮硬仗")
        elif ml_quad == "Q2_OVERLOAD_RISK":
            notes.append("近期负荷偏高，建议60分钟左右保护换下")
        elif ml_quad == "Q3_FATIGUE_COLLAPSE":
            notes.append("连续高负荷疲劳高危，慎防拉伤")
        elif ml_quad == "Q4_NON_LOAD_DECLINE":
            notes.append("负荷不高但状态走低，赛前需核实身体情况")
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
    rot_starters_list = list(e35.get("rotated_out_healthy_starters") or []) if e35 else []
    rot_names_brief = "、".join(str(r.get("player_name") or "") for r in rot_starters_list[:3] if r.get("player_name"))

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
        rot_ctx = f"（本场战略轮休 {rot_names_brief} 后由其扛起前场核心节拍）" if rot_names_brief else ""
        spotlights.append({
            "role_tag": "进攻核心 / 稳定输出引擎",
            "player_name": top_core["player_name"],
            "line": top_core["line"],
            "ml_tactical_role": top_core.get("ml_tactical_role"),
            "headline": f"本场预期进球 {top_core['exp_xg']:.2f} + 预期助攻 {top_core['exp_xa']:.2f}（预期评分 {top_core['exp_rating']}，稳定度 {top_core['consistency_score']:.2f}）{rot_ctx}",
            "detail": f"近期出勤 {top_core['window_mins']} 分钟，EB收缩每90m非点球npxG {top_core['eb_npxg_p90']:.2f} / xA {top_core['eb_xa_p90']:.2f}、有效输出命中率 {top_core['hit_rate']*100:.0f}%，体能状态 {top_core['ml_readiness_score'] or '—'}",
        })

        # Distinct finishing / high-ceiling threat spotlight if different from primary attacking core
        top_fin = max(non_cb_xi, key=lambda x: (x["exp_xg"], x["exp_goal_involvement"]))
        if top_fin["player_id"] != top_core["player_id"] and float(top_fin["exp_xg"]) >= 0.18:
            finishing_threat_player = top_fin
            vol_note = ""
            if top_fin.get("high_concentration_volatility"):
                vol_note = (
                    f"；波动提示：近{top_fin['n_apps_30m']}场(≥30m)前3高产场占{top_fin['top3_xg_share']*100:.0f}% npxG、"
                    f"{top_fin['low_xg_match_rate']*100:.0f}%场次npxG<0.15，高上限但输出起伏较大"
                )
            spotlights.append({
                "role_tag": "锋线终结 / 爆点威胁",
                "player_name": top_fin["player_name"],
                "line": top_fin["line"],
                "ml_tactical_role": top_fin.get("ml_tactical_role"),
                "headline": f"本场队内最高预期进球 {top_fin['exp_xg']:.2f}（预期助攻 {top_fin['exp_xa']:.2f}，预期评分 {top_fin['exp_rating']}）",
                "detail": f"EB收缩每90m npxG {top_fin['eb_npxg_p90']:.2f}、射术转化 {top_fin['finishing_xgot_minus_xg']:+.2f}、有效输出命中率 {top_fin['hit_rate']*100:.0f}%{vol_note}",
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
            "detail": f"在场净胜贡献 {top_prog['on_off_npxg_diff_p90'] if top_prog['on_off_npxg_diff_p90'] is not None else '—'}，EB收缩每90m xA {top_prog['eb_xa_p90']:.2f}，体能状态 {top_prog['ml_readiness_score'] or '—'}",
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
        q_zh = {"Q2_OVERLOAD_RISK": "负荷偏高", "Q3_FATIGUE_COLLAPSE": "疲劳高危", "Q4_NON_LOAD_DECLINE": "状态异常下滑"}.get(str(rk["ml_quadrant"]), "需观察")
        spotlights.append({
            "role_tag": "体能与状态重点盯防点",
            "player_name": rk["player_name"],
            "line": rk["line"],
            "ml_tactical_role": rk.get("ml_tactical_role"),
            "headline": f"体能状态 {rk['ml_readiness_score']:.1f}（{q_zh}），近14天出场 {rk['mins_14d']} 分钟",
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
            "detail": f"近14天出勤 {imp['mins_14d']} 分钟、体能状态 {imp['ml_readiness_score'] or '—'}，适合第60至75分钟改变场上节奏",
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
) -> Dict[str, Any]:
    """
    Strictly zero-leakage Post-Match Player Actual vs Expected Performance Evaluation.
    - Personal expectations are derived ONLY from matches with `kickoff_utc < m_ko` + pre-match match context,
      with dual Hamilton conservation on both `season_base_xg` and `exp_xg` (red-card scaled via `scale_mins`)
      BEFORE two-stage tactical vs execution decomposition.
    - Strict three-source causal attribution separates true pre-match physiological fatigue from tactical
      suppression and form/duel dip.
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

    # Index Engine 2.5 causal physical audit rows by player_id
    audit_by_pid: Dict[int, Dict[str, Any]] = {}
    if isinstance(physical_audit, dict) and physical_audit.get("available"):
        for ar in physical_audit.get("player_audit_rows", []):
            if ar.get("player_id") is not None:
                audit_by_pid[int(ar["player_id"])] = ar

    # Pass 1: Collect raw expectations & match facts so dual Hamilton conservation can run before two-stage decomposition
    prelim: List[Dict[str, Any]] = []
    sum_outfield_mins = 0
    for _, r in df_m_players.iterrows():
        pid = int(r["player_id"])
        pname = str(r["player_name"])
        line = str(r["position_line"] or "MID")
        ar = audit_by_pid.get(pid)
        role = resolve_budget_role((ar.get("tactical_role") if ar else None) or r["tactical_role"], line)
        mins = int(r["minutes_played"])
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

        min_factor = mins / 90.0
        rd_mod = 1.0 if (line == "GK" or pre_rd is None) else clamp(1.0 + (pre_rd - 72.0) / 300.0, 0.88, 1.06)

        exp_rating = round(clamp(base["rating"] + 0.14 * net_shift + ((pre_rd - 72.0) * 0.005 if pre_rd is not None and line != "GK" else 0.0), 5.8, 8.2), 2)
        raw_base_xg = (base["xg_p90"] * min_factor) if line != "GK" else 0.0
        raw_base_xa = (base["xa_p90"] * min_factor) if line != "GK" else 0.0
        raw_exp_xg = (base["xg_p90"] * att_scale * rd_mod * min_factor) if line != "GK" else 0.0
        raw_exp_xa = (base["xa_p90"] * att_scale * rd_mod * min_factor) if line != "GK" else 0.0
        exp_chances = round(base["chances_p90"] * att_scale * rd_mod * min_factor, 1) if line != "GK" else 0.0
        exp_def = round(base["def_p90"] * def_scale * rd_mod * min_factor, 1) if line != "GK" else 0.0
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
            "exp_rating": exp_rating,
            "exp_chances": exp_chances,
            "exp_def": exp_def,
            "exp_gp": exp_gp,
            "_raw_base_xg": raw_base_xg,
            "_raw_base_xa": raw_base_xa,
            "_raw_exp_xg": raw_exp_xg,
            "_raw_exp_xa": raw_exp_xa,
        })

    # Dual Hamilton Conservation with red-card scaling `scale_mins = min(1.0, sum_outfield_mins / 900.0)`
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
    cons_exp_xg, cons_exp_xa = conserve_team_xg_xa_budget(
        prelim,
        target_npxg=exp_npxg_f,
        target_xa=exp_npxg_f * causal_xa_ratio,
        scale_mins=scale_mins,
        xg_key="_raw_exp_xg",
        xa_key="_raw_exp_xa",
        mins_key="minutes_played",
    )

    # Pass 2: Two-stage decomposition, performance scoring & strict three-source causal attribution
    all_rows: List[Dict[str, Any]] = []
    for item, season_base_xg, exp_xg, exp_xa in zip(prelim, cons_base_xg, cons_exp_xg, cons_exp_xa):
        r = item["row"]
        pid = item["pid"]
        pname = item["pname"]
        line = item["line"]
        role = item["tactical_role"]
        mins = item["minutes_played"]
        base = item["base"]
        base_src = item["base_src"]
        prior_mins = item["prior_mins"]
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

        delta_rating = round(act_rating - exp_rating, 2) if act_rating > 0 else 0.0
        delta_xg = round(act_xg - exp_xg, 2)
        two_stage_xg = (
            decompose_player_two_stage_delta(
                season_baseline_metric=season_base_xg,
                tactical_env_conditional_expected=exp_xg,
                actual_metric=act_xg,
            )
            if line != "GK"
            else None
        )
        delta_xa = round(act_xa - exp_xa, 2)
        act_gi = goals + assists
        exp_gi = round(exp_xg + exp_xa, 2)
        delta_gi = round(act_gi - exp_gi, 2)
        fin_delta = round(act_xgot - act_xg, 2)
        delta_def = round(act_def - exp_def, 1)
        delta_duel_pct = round(act_duel_pct - base["duel_pct"], 1) if (act_duel_pct is not None and du_t >= 4) else None
        delta_gp = round(act_gp - exp_gp, 2) if line == "GK" else 0.0

        # Composite standardized score: positive = overperformed, negative = underperformed
        min_damp = min(1.0, (max(mins, 1) / 45.0) ** 0.5)
        if line == "GK":
            raw_score = delta_rating * 1.35 + delta_gp * 0.90 + 0.25 * obs_y_ath - 0.85 * err_shot - 0.85 * rc
        else:
            delta_chances = clamp(act_chances - exp_chances, -3.0, 5.0)
            raw_score = (
                delta_rating * 1.35
                + delta_gi * 0.40
                + 0.25 * (delta_xg + delta_xa)
                + 0.10 * delta_chances
                + 0.40 * fin_delta
                + 0.25 * obs_y_ath
                + (0.015 * delta_duel_pct if delta_duel_pct is not None else 0.0)
                - 0.65 * err_shot
                - 0.55 * bcm
                - 0.90 * rc
            )
        perf_score = round(clamp(raw_score * min_damp, -3.5, 3.5), 2)

        # Strict Three-Source Causal Attribution:
        # 1) true_pre_fatigue ONLY when pre_freshness < 68 or pre_quad in (Q2_OVERLOAD_RISK, Q3_FATIGUE_COLLAPSE)
        # 2) tact_suppressed when environment_tactical_delta depressed opportunity supply
        # 3) form_duel_dip when fresh player had cold finishing / duel / execution dip (NEVER blame fatigue!)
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

            # 3) Cold finishing / starved attack (strictly separating true fatigue vs tactical compression vs form/duel dip)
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

        # Strict three-source separation: NEVER emit fatigue attribution unless true_pre_fatigue holds!
        has_cause_already = any(("负荷" in x or "状态" in x or "伤退" in x or "脚风" in x) for x in neg_reasons)
        if (not has_cause_already) and obs_y_ath <= -0.35 and line != "GK":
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

        if evaluated and perf_score >= 0.45 and genuine_pos_surprise and not (bcm >= 1 and goals == 0 and fin_delta <= -0.35):
            status = "OVERPERFORMED"
            causes = pos_reasons or [f"整体攻防发挥超出常态水准（评分{act_rating:.1f}高于赛前预期{exp_rating:.1f}）"]
        elif evaluated and perf_score <= -0.45 and not (delta_rating >= 0.0 and err_shot == 0 and bcm == 0 and rc == 0):
            status = "UNDERPERFORMED"
            causes = neg_reasons or [f"本场投入度与进攻参与不及个人常态（评分{act_rating:.1f}低于预期{exp_rating:.1f}）"]
        else:
            if evaluated and perf_score >= 0.45 and (not genuine_pos_surprise or (bcm >= 1 and goals == 0 and fin_delta <= -0.35)):
                perf_score = round(min(perf_score, 0.44), 2)
            status = "ON_EXPECTATION"
            causes = pos_reasons[:1] + neg_reasons[:1] or ["整体发挥平稳，基本符合赛前预期"]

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
        else:
            short_note = f"评{r_disp} vs 期{exp_rating:.1f}"

        all_rows.append({
            "player_id": pid,
            "player_name": pname,
            "line": line,
            "tactical_role": role,
            "is_starter": is_starter,
            "minutes_played": mins,
            "sub_on_min": sub_on,
            "sub_off_min": sub_off,
            "evaluated": evaluated,
            "baseline_source": base_src,
            "prior_mins": prior_mins,
            "exp_rating": exp_rating,
            "actual_rating": act_rating,
            "delta_rating": delta_rating,
            "goals": goals,
            "assists": assists,
            "season_base_xg": season_base_xg,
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

    # MVP selection (highest combined match rating + perf_vs_exp_score among >= 20m or decisive G+A players)
    mvp_pool = [x for x in all_rows if x["minutes_played"] >= 20 or (x["goals"] + x["assists"] >= 1)] or all_rows
    mvp = max(mvp_pool, key=lambda x: (x["actual_rating"] + 0.35 * x["perf_vs_exp_score"], x["goals"] + x["assists"]))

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
        "match_scaling_used": {
            "attack_scale": round(att_scale, 3),
            "defense_scale": round(def_scale, 3),
            "prior_smoothed_npxg_for": round(prior_npxg_f, 3),
            "prior_smoothed_npxg_against": round(prior_npxg_a, 3),
            "scale_mins": round(scale_mins, 4),
            "sum_season_base_xg": round(sum(float(x["season_base_xg"]) for x in all_rows), 2),
            "sum_exp_xg": round(sum(float(x["exp_xg"]) for x in all_rows), 2),
            "target_prior_npxg_for_scaled": round(prior_npxg_f * scale_mins, 2),
            "target_exp_npxg_for_scaled": round(exp_npxg_f * scale_mins, 2),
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
