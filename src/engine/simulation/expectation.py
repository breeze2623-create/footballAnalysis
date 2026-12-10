from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.math_utils import clamp


# Canonical tactical & environment bounds (Anti-Double-Counting Invariants #2 & #3)
TACTICAL_MOD_MIN = 0.85
TACTICAL_MOD_MAX = 1.15
ENV_INTENSITY_MIN = 0.90
ENV_INTENSITY_MAX = 1.05


def compute_baseline_from_matches(valid_m: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pure numeric Bayesian-smoothed team baseline on the 7 match axes.
    Zero presentation labels or UI styling.
    """
    k = float(cfg["bayesian_k"])
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])
    n = len(valid_m)

    if n == 0:
        raw = {
            "open_play_xg_for": round(p_for * 0.78, 3),
            "set_play_xg_diff": 0.0,
            "finishing_edge": 0.0,
            "half_pitch_tilt": 0.50,
            "proxy_ppda": 11.0,
            "npxg_against": round(p_ag, 3),
            "gk_goals_prevented": 0.0,
        }
        return {
            "sample_matches": 0,
            "smoothed_npxg_for": round(p_for, 3),
            "smoothed_npxg_against": round(p_ag, 3),
            "open_play_share": 0.78,
            "set_play_xg_for_pm": round(p_for * 0.22, 3),
            "set_play_xg_against_pm": round(p_ag * 0.22, 3),
            "raw_metrics": raw,
        }

    mean_npxg = float(valid_m["npxg_for"].mean())
    mean_npxga = float(valid_m["npxg_against"].mean())
    sm_npxg = (n * mean_npxg + k * p_for) / (n + k)
    sm_npxga = (n * mean_npxga + k * p_ag) / (n + k)

    total_npxg = max(float(valid_m["npxg_for"].sum()), 1e-6)
    op_share = clamp(float(valid_m["open_play_xg_for"].sum()) / total_npxg, 0.45, 0.95)

    sm_open_play_for = (n * float(valid_m["open_play_xg_for"].mean()) + k * (p_for * op_share)) / (n + k)
    mean_sp_for = float(valid_m["set_play_xg_for"].mean())
    mean_sp_ag = float(valid_m["set_play_xg_against"].mean())
    sm_sp_diff = (n * (mean_sp_for - mean_sp_ag)) / (n + k)

    mean_fin = float((valid_m["xgot_for"] - valid_m["xg_for"]).mean())
    mean_gk = float((valid_m["xgot_against"] - valid_m["goals_against"]).mean())

    tilts = valid_m["opp_half_passes_for"] / (valid_m["opp_half_passes_for"] + valid_m["opp_half_passes_against"]).clip(lower=1)
    ppdas = valid_m["own_half_passes_against"] / valid_m["def_actions_for"].clip(lower=1)
    mean_tilt = float(tilts.mean())
    mean_ppda = float(ppdas.mean())

    raw = {
        "open_play_xg_for": round(sm_open_play_for, 3),
        "set_play_xg_diff": round(sm_sp_diff, 3),
        "finishing_edge": round(mean_fin, 3),
        "half_pitch_tilt": round(mean_tilt, 3),
        "proxy_ppda": round(mean_ppda, 2),
        "npxg_against": round(sm_npxga, 3),
        "gk_goals_prevented": round(mean_gk, 3),
    }
    return {
        "sample_matches": int(n),
        "smoothed_npxg_for": round(sm_npxg, 3),
        "smoothed_npxg_against": round(sm_npxga, 3),
        "open_play_share": round(op_share, 3),
        "set_play_xg_for_pm": round(mean_sp_for, 3),
        "set_play_xg_against_pm": round(mean_sp_ag, 3),
        "raw_metrics": raw,
    }


def compute_rest_diff_adjustment(
    rest_hours: Optional[float],
    rest_diff_hours: Optional[float],
    rd_div: float = 120.0,
    rd_cap: float = 0.05,
    opp_rest_hours: Optional[float] = None,
) -> float:
    """
    Single-Source-of-Truth schedule rest-differential adjustment (fixes 20x dimensional bug).
      raw = rd_cap * clamp(rest_diff / rd_div, -1.0, 1.0)
      sat = rapid physiological recovery saturation based on min(our_rest, opp_rest):
            <=72h: 1.00 | 72..96h: 1.00 -> 0.30 | 96..120h: 0.30 -> 0.15 | >=120h: 0.15
    Provably satisfies |adj| <= 0.0036 < 0.005 when min_rest >= 96h and |rest_diff| <= 8h
    even at the extreme Optuna ParamSpace corner (rd_cap=0.09, rd_div=60.0).
    """
    if rest_diff_hours is None:
        return 0.0
    diff_h = float(rest_diff_hours)
    div_h = max(float(rd_div), 1.0)
    cap_v = abs(float(rd_cap))

    min_rest: Optional[float] = None
    if rest_hours is not None and opp_rest_hours is not None:
        min_rest = min(float(rest_hours), float(opp_rest_hours))
    elif rest_hours is not None:
        our_r = float(rest_hours)
        opp_est = max(0.0, our_r - diff_h)
        min_rest = min(our_r, opp_est)

    if min_rest is None or min_rest <= 72.0:
        w_sat = 1.0
    elif min_rest < 96.0:
        w_sat = 1.0 - 0.70 * ((min_rest - 72.0) / 24.0)
    elif min_rest < 120.0:
        w_sat = 0.30 - 0.15 * ((min_rest - 96.0) / 24.0)
    else:
        w_sat = 0.15

    adj = cap_v * clamp(diff_h / div_h, -1.0, 1.0) * w_sat
    return round(adj, 5)


def compute_fatigue_multipliers(
    rest_hours: Optional[float],
    rest_diff_hours: Optional[float],
    travel_km_7d: float,
    prev_et: bool,
    prev_red_mins: int,
    prev_low_poss: bool,
    ml_bridge: Optional[Dict[str, Any]] = None,
    schedule_params: Optional[Dict[str, Any]] = None,
    opp_rest_hours: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Pure numeric Engine-2 macro schedule fatigue factors + optional Engine-2.5 orthogonal individual
    athletic readiness bridge. Emits machine-readable reason codes (zero presentation prose).
    """
    sp = schedule_params or {}
    d_72h = float(sp.get("short_rest_72h_delta", -0.06))
    d_144h = float(sp.get("ample_rest_144h_delta", 0.02))
    rd_div = max(float(sp.get("rest_diff_divisor", 120.0)), 1.0)
    rd_cap = abs(float(sp.get("rest_diff_cap", 0.05)))
    d_t1000 = float(sp.get("travel_1000km_delta", -0.03))
    d_t500 = float(sp.get("travel_500km_delta", -0.015))
    d_et = float(sp.get("prev_et_delta", -0.06))
    d_red = float(sp.get("prev_red_delta", -0.04))
    d_lposs = float(sp.get("prev_low_poss_delta", -0.04))
    ppda_scale = float(sp.get("ppda_fatigue_scale", 1.5))

    delta = 0.0
    v21_reason_codes: List[Dict[str, Any]] = []

    if rest_hours is not None and rest_hours < 72.0:
        delta += d_72h
        v21_reason_codes.append({"code": "SCHEDULE_RED_ZONE_UNDER_72H", "value": round(rest_hours, 1), "delta": round(d_72h, 4)})
    elif rest_hours is not None and rest_hours >= 144.0:
        delta += d_144h
        v21_reason_codes.append({"code": "SCHEDULE_AMPLE_REST_144H_PLUS", "value": round(rest_hours, 1), "delta": round(d_144h, 4)})

    if rest_diff_hours is not None:
        rd_adj = compute_rest_diff_adjustment(
            rest_hours=rest_hours,
            rest_diff_hours=rest_diff_hours,
            rd_div=rd_div,
            rd_cap=rd_cap,
            opp_rest_hours=opp_rest_hours,
        )
        if abs(rd_adj) >= 0.005:
            delta += rd_adj
            v21_reason_codes.append({"code": "SCHEDULE_REST_DIFF", "value": round(rest_diff_hours, 1), "delta": round(rd_adj, 4)})

    if travel_km_7d >= 1000.0:
        delta += d_t1000
        v21_reason_codes.append({"code": "SCHEDULE_TRAVEL_LONG_HAUL", "value": round(travel_km_7d, 0), "delta": round(d_t1000, 4)})
    elif travel_km_7d >= 500.0:
        delta += d_t500
        v21_reason_codes.append({"code": "SCHEDULE_TRAVEL_MEDIUM", "value": round(travel_km_7d, 0), "delta": round(d_t500, 4)})

    if prev_et:
        delta += d_et
        v21_reason_codes.append({"code": "PREV_MATCH_EXTRA_TIME", "value": 120, "delta": round(d_et, 4)})
    if prev_red_mins >= 20:
        delta += d_red
        v21_reason_codes.append({"code": "PREV_MATCH_RED_CARD_DRAIN", "value": int(prev_red_mins), "delta": round(d_red, 4)})
    if prev_low_poss:
        delta += d_lposs
        v21_reason_codes.append({"code": "PREV_MATCH_LOW_POSSESSION_DRAIN", "value": 1, "delta": round(d_lposs, 4)})

    v21_att = round(clamp(1.0 + delta, 0.80, 1.08), 3)
    v21_def = round(clamp(1.0 - delta, 0.92, 1.20), 3)
    v21_ppda = round(clamp(1.0 - delta * ppda_scale, 0.88, 1.25), 3)

    if isinstance(ml_bridge, dict) and ml_bridge.get("available"):
        od = ml_bridge.get("orthogonal_deltas", {})
        ml_att = float(od.get("ml_attack_delta", 0.0))
        ml_def = float(od.get("ml_defense_delta", 0.0))
        ml_prs = float(od.get("ml_press_delta", 0.0))
        ml_gk = float(od.get("ml_gk_delta", 0.0))

        att_mult = round(clamp(1.0 + delta + ml_att, 0.78, 1.08), 3)
        def_concede_mult = round(clamp(1.0 - delta - ml_def, 0.92, 1.24), 3)
        ppda_mult = round(clamp(1.0 - delta * ppda_scale - ml_prs * ppda_scale, 0.86, 1.28), 3)
        combined_delta = round(delta + 0.5 * (ml_att + ml_def), 4)
        return {
            "net_delta": combined_delta,
            "v21_schedule_delta": round(delta, 4),
            "v21_multipliers": {
                "attack_multiplier": v21_att,
                "defense_concede_multiplier": v21_def,
                "ppda_multiplier": v21_ppda,
            },
            "ml_bridge_applied": True,
            "ml_orthogonal_deltas": {
                "ml_attack_delta": round(ml_att, 4),
                "ml_defense_delta": round(ml_def, 4),
                "ml_press_delta": round(ml_prs, 4),
                "ml_gk_delta": round(ml_gk, 4),
            },
            "attack_multiplier": att_mult,
            "defense_concede_multiplier": def_concede_mult,
            "ppda_multiplier": ppda_mult,
            "v21_reason_codes": v21_reason_codes,
        }

    return {
        "net_delta": round(delta, 4),
        "v21_schedule_delta": round(delta, 4),
        "v21_multipliers": {
            "attack_multiplier": v21_att,
            "defense_concede_multiplier": v21_def,
            "ppda_multiplier": v21_ppda,
        },
        "ml_bridge_applied": False,
        "ml_orthogonal_deltas": {
            "ml_attack_delta": 0.0,
            "ml_defense_delta": 0.0,
            "ml_press_delta": 0.0,
            "ml_gk_delta": 0.0,
        },
        "attack_multiplier": v21_att,
        "defense_concede_multiplier": v21_def,
        "ppda_multiplier": v21_ppda,
        "v21_reason_codes": v21_reason_codes,
    }


def compute_match_expectation(
    baseline: Dict[str, Any],
    opp_info: Optional[Dict[str, Any]],
    is_home: bool,
    fatigue: Dict[str, Any],
    cfg: Dict[str, Any],
    tactical_deltas: Optional[Dict[str, Any]] = None,
    env_deltas: Optional[Dict[str, Any]] = None,
    sim_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pure numeric Pre-Match Expectation across all 7 match axes.
    Enforces Anti-Double-Counting Invariants #1, #2, #3:
      - GK shot-stopping NEVER enters pre-shot defense_mod / expected_npxga.
      - tactical_deltas style-clash (`attack_mod`/`defense_mod`) is bounded to [0.85, 1.15];
        independent additive `personnel_att_mod`/`personnel_def_mod` is bounded to [0.85, 1.15]
        with joint safety envelope [0.76, 1.28] to avoid clipping rotation impact.
      - When per-side `our_residual_intensity_mod` / `opp_residual_intensity_mod` are present,
        each multiplies its own team's attacking expectation directly (1:1 factor_ledger parity);
        otherwise falls back to legacy `intensity_mod` / `2.0 - intensity_mod`.
    """
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])

    if opp_info:
        opp_xg_f = float(opp_info["xg_for"])
        opp_xg_a = float(opp_info["xg_against"])
        opp_source = str(opp_info.get("source") or f"dim_opponent_baselines (n={opp_info.get('matches_played', 0)})")
    else:
        opp_xg_f, opp_xg_a = p_for, p_ag
        opp_source = "league_prior_fallback"

    mp = sim_params or {}
    v_att_mag = float(mp.get("venue_att_shift", 0.08))
    v_def_mag = float(mp.get("venue_def_shift", 0.08))
    v_tilt_mag = float(mp.get("venue_tilt_shift", 0.03))
    venue_att = v_att_mag if is_home else -v_att_mag
    venue_def = v_def_mag if is_home else -v_def_mag
    venue_tilt = v_tilt_mag if is_home else -v_tilt_mag

    f_att = float(fatigue["attack_multiplier"])
    f_def = float(fatigue["defense_concede_multiplier"])
    f_ppda = float(fatigue["ppda_multiplier"])
    net_delta = float(fatigue["net_delta"])
    ml_gk_delta = float(fatigue.get("ml_orthogonal_deltas", {}).get("ml_gk_delta", 0.0))

    td = tactical_deltas or {}
    ed = env_deltas or {}
    tact_att = clamp(float(td.get("attack_mod", 1.0)), TACTICAL_MOD_MIN, TACTICAL_MOD_MAX)
    tact_def = clamp(float(td.get("defense_mod", 1.0)), TACTICAL_MOD_MIN, TACTICAL_MOD_MAX)
    pers_att = clamp(float(td.get("personnel_att_mod", 1.0)), 0.85, 1.15)
    pers_def = clamp(float(td.get("personnel_def_mod", 1.0)), 0.85, 1.15)
    comb_tact_att = clamp(tact_att * pers_att, 0.76, 1.28)
    comb_tact_def = clamp(tact_def * pers_def, 0.76, 1.28)
    tact_tilt = clamp(float(td.get("tilt_delta", 0.0)), -0.08, 0.08)
    tact_ppda = clamp(float(td.get("ppda_mod", 1.0)), 0.85, 1.15)

    if "our_residual_intensity_mod" in ed or "opp_residual_intensity_mod" in ed:
        env_intensity = clamp(float(ed.get("our_residual_intensity_mod", 1.0)), 0.95, 1.03)
        env_def_concede = clamp(float(ed.get("opp_residual_intensity_mod", 1.0)), 0.95, 1.03)
    else:
        env_intensity = clamp(float(ed.get("intensity_mod", 1.0)), ENV_INTENSITY_MIN, ENV_INTENSITY_MAX)
        env_def_concede = clamp(2.0 - env_intensity, 0.95, 1.10)

    b_raw = baseline["raw_metrics"]
    op_share = float(baseline["open_play_share"])

    base_exp_for = max(0.15, (float(baseline["smoothed_npxg_for"]) + (opp_xg_a - p_ag) + venue_att) * f_att)
    base_exp_ag = max(0.15, (float(baseline["smoothed_npxg_against"]) + (opp_xg_f - p_for) - venue_def) * f_def)

    exp_npxg_for = max(0.15, base_exp_for * comb_tact_att * env_intensity)
    exp_npxg_against = max(0.15, base_exp_ag * comb_tact_def * env_def_concede)

    exp_open_play_for = max(0.10, exp_npxg_for * op_share)
    exp_set_play_diff = clamp(float(b_raw["set_play_xg_diff"]) + 0.25 * (opp_xg_a - opp_xg_f), -0.6, 0.6)
    exp_finishing = round(0.5 * float(b_raw["finishing_edge"]), 3)
    exp_gk_prev = round(clamp(0.5 * float(b_raw["gk_goals_prevented"]) + ml_gk_delta, -1.0, 1.0), 3)
    exp_tilt = clamp(
        float(b_raw["half_pitch_tilt"]) + 0.08 * (opp_xg_a - opp_xg_f) + venue_tilt + 0.03 * net_delta + tact_tilt,
        0.25,
        0.78,
    )
    exp_ppda = clamp(float(b_raw["proxy_ppda"]) * f_ppda * tact_ppda, 4.0, 20.0)

    exp_raw = {
        "open_play_xg_for": round(exp_open_play_for, 3),
        "set_play_xg_diff": round(exp_set_play_diff, 3),
        "finishing_edge": exp_finishing,
        "half_pitch_tilt": round(exp_tilt, 3),
        "proxy_ppda": round(exp_ppda, 2),
        "npxg_against": round(exp_npxg_against, 3),
        "gk_goals_prevented": exp_gk_prev,
    }

    return {
        "opponent_baseline": {
            "opp_smoothed_xg_for": round(opp_xg_f, 3),
            "opp_smoothed_xg_against": round(opp_xg_a, 3),
            "source": opp_source,
        },
        "venue_effect": {"is_home": is_home, "att_shift": venue_att, "def_shift": venue_def, "tilt_shift": venue_tilt},
        "fatigue_adjustment": fatigue,
        "tactical_adjustment": {
            "applied": bool(tactical_deltas),
            "attack_mod": round(tact_att, 4),
            "defense_mod": round(tact_def, 4),
            "tilt_delta": round(tact_tilt, 4),
            "ppda_mod": round(tact_ppda, 4),
        },
        "environment_adjustment": {
            "applied": bool(env_deltas),
            "intensity_mod": round(env_intensity, 4),
            "defense_concede_mod": round(env_def_concede, 4),
        },
        "headline": {
            "expected_npxg_for": round(exp_npxg_for, 2),
            "expected_npxg_against": round(exp_npxg_against, 2),
            "expected_net_npxg": round(exp_npxg_for - exp_npxg_against, 2),
            "base_expected_npxg_for": round(base_exp_for, 3),
            "base_expected_npxg_against": round(base_exp_ag, 3),
        },
        "raw_metrics": exp_raw,
    }


def compute_post_match_denoised(
    actual_raw: Dict[str, float],
    actual_npxg_for: float,
    actual_npxg_against: float,
    gs_weighted_for: Optional[float],
    gs_weighted_against: Optional[float],
    red_card_mins_for: int,
    red_card_mins_against: int,
    total_mins: int,
    is_home: bool,
    opp_xg_for: float,
    opp_xg_against: float,
    cfg: Dict[str, Any],
    sim_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pure numeric post-match denoising: removes opponent strength, venue bonus,
    game-state garbage time, and red-card distortion to reveal true underlying match quality.
    """
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])
    sp = sim_params or {}
    v_att = float(sp.get("venue_att_shift", 0.08))
    v_def = float(sp.get("venue_def_shift", 0.08))
    v_tilt = float(sp.get("venue_tilt_shift", 0.03))

    venue_att = v_att if is_home else -v_att
    venue_def = v_def if is_home else -v_def
    venue_tilt = v_tilt if is_home else -v_tilt

    base_for = gs_weighted_for if gs_weighted_for is not None else actual_npxg_for
    base_ag = gs_weighted_against if gs_weighted_against is not None else actual_npxg_against

    # Scale for red cards if 11v11 shot subset wasn't available
    tot_m = max(int(total_mins), 1)
    rc_for_share = clamp(float(red_card_mins_for) / tot_m, 0.0, 0.9)
    rc_ag_share = clamp(float(red_card_mins_against) / tot_m, 0.0, 0.9)
    rc_scale = 1.0 + 0.25 * rc_for_share - 0.25 * rc_ag_share

    adj_npxg_for = max(0.10, (base_for * rc_scale) - (opp_xg_against - p_ag) - venue_att)
    adj_npxg_ag = max(0.10, (base_ag / max(rc_scale, 0.5)) - (opp_xg_for - p_for) + venue_def)

    op_ratio = clamp(
        float(actual_raw["open_play_xg_for"]) / max(actual_npxg_for, 1e-6) if actual_npxg_for > 0 else 0.78,
        0.35,
        0.98,
    )
    adj_open_play = max(0.05, adj_npxg_for * op_ratio)
    adj_sp_diff = clamp(float(actual_raw["set_play_xg_diff"]) - 0.25 * (opp_xg_against - opp_xg_for), -1.0, 1.0)
    adj_fin = round(0.75 * float(actual_raw["finishing_edge"]), 3)
    adj_tilt = clamp(float(actual_raw["half_pitch_tilt"]) - 0.08 * (opp_xg_against - opp_xg_for) - venue_tilt, 0.20, 0.85)
    adj_ppda = clamp(float(actual_raw["proxy_ppda"]) * (1.0 - 0.05 * (opp_xg_against - opp_xg_for)), 4.0, 20.0)
    adj_gk = round(0.85 * float(actual_raw["gk_goals_prevented"]), 3)

    adj_raw = {
        "open_play_xg_for": round(adj_open_play, 3),
        "set_play_xg_diff": round(adj_sp_diff, 3),
        "finishing_edge": adj_fin,
        "half_pitch_tilt": round(adj_tilt, 3),
        "proxy_ppda": round(adj_ppda, 2),
        "npxg_against": round(adj_npxg_ag, 3),
        "gk_goals_prevented": adj_gk,
    }
    return {
        "adjusted_npxg_for": round(adj_npxg_for, 2),
        "adjusted_npxg_against": round(adj_npxg_ag, 2),
        "adjusted_net_npxg": round(adj_npxg_for - adj_npxg_ag, 2),
        "raw_metrics": adj_raw,
    }
