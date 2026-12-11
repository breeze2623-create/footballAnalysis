from __future__ import annotations

import math
from typing import Any, Dict, Optional

from src.common.math_utils import clamp as _clamp
from src.engine.ml_readiness.constants import (
    ROLE_ACTION_NORM_P90,
    ROLE_CTL_FLOOR,
    ROLE_METABOLIC_WEIGHT,
)


def age_recovery_tau_days(age: int) -> float:
    """Smooth, strictly monotone acute fatigue clearance half-life (days) by physiological age."""
    if age <= 0:
        return 7.0
    a = float(age)
    if a <= 23.0:
        return 5.5
    if a <= 30.0:
        return 5.5 + (a - 23.0) * (2.0 / 7.0)  # 5.5 -> 7.5
    if a <= 36.0:
        return 7.5 + (a - 30.0) * (2.5 / 6.0)  # 7.5 -> 10.0
    return min(10.0 + (a - 36.0) * 0.30, 11.5)


def resolve_tactical_role(tactical_role: Any, position_line: Any) -> str:
    tr = str(tactical_role or "").strip()
    if tr in ROLE_METABOLIC_WEIGHT:
        return tr
    line = str(position_line or "MID").strip().upper()
    return {"GK": "GK", "DEF": "CB", "MID": "CM_DM", "FWD": "ST"}.get(line, "CM_DM")


def compute_weather_multiplier(temp: Optional[float], humidity: Optional[float], precip: Optional[float]) -> float:
    """Compute public matchday weather physiological drain multiplier in [0.98, 1.12]."""
    mult = 1.0
    if temp is not None and not math.isnan(temp):
        hum = float(humidity) if (humidity is not None and not math.isnan(humidity)) else 60.0
        if temp >= 27.0:
            mult += 0.08
        elif temp >= 24.0 and hum >= 65.0:
            mult += 0.06
        elif temp >= 22.0 and hum >= 75.0:
            mult += 0.04
        elif temp <= 2.0:
            mult += 0.02
    if precip is not None and not math.isnan(precip) and precip > 0.5:
        mult += 0.03
    return round(_clamp(mult, 0.98, 1.12), 3)


def compute_match_equivalent_load(row: Dict[str, Any]) -> float:
    """Compute position-, intensity-, and weather-adjusted equivalent minutes for one appearance."""
    mins = float(row.get("minutes_played") or 0.0)
    if mins <= 0.0:
        return 0.0
    role = resolve_tactical_role(row.get("tactical_role"), row.get("position_line"))
    if role == "GK":
        diving = float(row.get("diving_saves") or 0.0)
        saves = float(row.get("saves") or 0.0)
        xgot_f = float(row.get("xgot_faced") or 0.0)
        sweeper = float(row.get("sweeper_actions") or 0.0)
        return round(mins * ROLE_METABOLIC_WEIGHT["GK"] + 2.5 * diving + 1.2 * saves + 4.0 * xgot_f + 1.5 * sweeper, 2)

    w_role = ROLE_METABOLIC_WEIGHT.get(role, 1.0)
    intensity = 1.0
    if bool(row.get("is_extra_time")):
        intensity += 0.12
    tot_m = max(float(row.get("total_mins") or 90.0), 90.0)
    red_for = float(row.get("red_card_mins_for") or 0.0)
    if red_for > 0:
        intensity += 0.20 * _clamp(red_for / tot_m, 0.0, 1.0)
    poss = float(row.get("possession_pct") if row.get("possession_pct") is not None else 50.0)
    if poss < 42.0:
        intensity += min((42.0 - poss) / 100.0, 0.14)
    density = float(row.get("total_duels_density") or 140.0)
    intensity += _clamp((density - 140.0) / 400.0, -0.08, 0.10)

    p90 = max(mins / 90.0, 1e-6)
    has_optical = (
        bool(row.get("tracking_available"))
        and row.get("distance_km") is not None
        and not math.isnan(float(row.get("distance_km") or 0.0))
        and float(row.get("distance_km") or 0.0) > 0.0
    )
    if has_optical:
        from src.engine.context.effort_features import _OPTICAL_DIST_PRIORS, _OPTICAL_HSR_PRIORS

        dist_p90 = float(row["distance_km"]) / p90
        mu_d, _ = _OPTICAL_DIST_PRIORS.get(role, (10.5, 0.90))
        spr_raw = row.get("sprints")
        if spr_raw is not None and not math.isnan(float(spr_raw)):
            spr_p90 = float(spr_raw) / p90
            mu_s, _ = _OPTICAL_HSR_PRIORS.get(role, (16.0, 5.5))
            opt_ratio = (dist_p90 + 0.04 * spr_p90) / max(mu_d + 0.04 * mu_s, 1.0)
        else:
            opt_ratio = dist_p90 / max(mu_d, 1.0)
        phi_opt = _clamp(opt_ratio, 0.82, 1.30)
        intensity = _clamp(intensity * phi_opt, 0.82, 1.45)
    else:
        duels_tot = float(row.get("duels_total") or 0.0)
        if duels_tot <= 0.0:
            duels_tot = float(row.get("duels_won") or 0.0) + float(row.get("duels_lost") or 0.0)
        ind_actions_p90 = (
            float(row.get("recoveries") or 0.0)
            + duels_tot
            + float(row.get("tackles_won") or 0.0)
            + float(row.get("interceptions") or 0.0)
            + float(row.get("blocks") or 0.0)
        ) / p90
        role_norm = ROLE_ACTION_NORM_P90.get(role, 20.0)
        intensity += _clamp((ind_actions_p90 - role_norm) / 60.0, -0.08, 0.12)
        intensity = _clamp(intensity, 0.82, 1.45)

    w_mult = compute_weather_multiplier(
        row.get("temperature"), row.get("relative_humidity"), row.get("precipitation")
    )
    return round(mins * w_role * intensity * w_mult, 2)


def compute_physiological_freshness(feats: Dict[str, Any], is_gk: bool) -> float:
    """
    Deterministic, strictly monotone 0-100 Physiological Freshness score driven by
    position-weighted Banister ATL, ACWR, 28d chronic load, rest hours, travel, age, and injury-return.
    """
    atl = float(feats["atl_eq"])
    acwr = float(feats["acwr"])
    eq28 = float(feats["eq_mins_28d"])
    srp = float(feats["short_rest_penalty"])
    travel_k = float(feats["travel_km_7d"]) / 1000.0
    age_ex = float(feats["age_excess"])
    inj_r = float(feats["injury_return_risk"])

    if is_gk:
        penalty = (
            0.14 * atl
            + 5.0 * max(0.0, acwr - 1.25)
            + 5.0 * srp
            + 2.5 * travel_k
            + 18.0 * inj_r
        )
        return round(_clamp(96.0 - penalty, 25.0, 98.0), 1)

    penalty = (
        0.135 * atl
        + 10.5 * max(0.0, acwr - 1.05)
        + 0.020 * max(0.0, eq28 - 180.0)
        + 12.0 * srp
        + 2.5 * travel_k
        + 6.5 * age_ex * (atl / 100.0)
        + 24.0 * inj_r
    )
    return round(_clamp(95.0 - penalty, 10.0, 98.0), 1)


def build_debutant_pre_features(role: str, age: int = 24) -> Dict[str, Any]:
    """Deterministic zero-load pre-match feature prior for debut appearances (matches causal_panel ROLE_CTL_FLOOR)."""
    eff_role = resolve_tactical_role(role, role)
    eff_age = int(age) if int(age or 0) > 0 else 24
    ctl_floor = ROLE_CTL_FLOOR.get(eff_role, 50.0)
    return {
        "atl_eq": 0.0,
        "ctl_eq": float(ctl_floor),
        "acwr": 0.0,
        "eq_mins_28d": 0.0,
        "short_rest_penalty": 0.0,
        "travel_km_7d": 0.0,
        "age_excess": round(max(0.0, (float(eff_age) - 26.0) / 10.0), 4),
        "injury_return_risk": 0.0,
    }


def compute_immediate_post_match_state(
    pre_features: Optional[Dict[str, Any]],
    eq_load_this_match: float,
    minutes_played: int,
    role: str,
    age: int,
    pre_freshness_override: Optional[float] = None,
) -> Dict[str, float]:
    """
    Frozen-window instantaneous full-time (T_FT) physical depletion operator.

    Mathematical guarantees:
      - Historical rolling windows (travel_km_7d, injury_return_risk, short_rest_penalty) remain frozen at T_0
        so no phantom window-boundary jumps or 2h exponential recovery reversals can occur during a match.
      - Reuses the exact `ROLE_CTL_FLOOR[role]` denominator and `age_excess = max(0, (age - 26)/10)` from
        `causal_panel.py`, guaranteeing ACWR_FT >= ACWR_T0 and incremental Banister penalty dP_ban >= 0 unconditionally.
      - When minutes_played == 0: acute_freshness_drain == 0.0 and immediate_post_freshness == pre_freshness.
      - When minutes_played > 0: acute_freshness_drain <= -0.1 strictly and immediate_post_freshness < pre_freshness
        (with immediate floor 1.0 vs T_0 floor 10.0 preventing lower-clamp collision), strictly monotone in load.
    """
    eff_role = resolve_tactical_role(role, role)
    is_gk = (eff_role == "GK")
    eff_age = int(age) if int(age or 0) > 0 else 26
    base_feats = dict(pre_features) if isinstance(pre_features, dict) and pre_features else build_debutant_pre_features(eff_role, eff_age)

    pre_atl = float(base_feats.get("atl_eq") or 0.0)
    pre_ctl = float(base_feats.get("ctl_eq") or 0.0)
    pre_eq28 = float(base_feats.get("eq_mins_28d") or 0.0)
    ctl_floor = ROLE_CTL_FLOOR.get(eff_role, 50.0)
    ctl_denom = max(pre_ctl, ctl_floor)
    pre_acwr = _clamp(pre_atl / ctl_denom, 0.0, 2.5)
    age_ex_ban = max(0.0, (float(eff_age) - 26.0) / 10.0)

    if pre_freshness_override is not None:
        pre_fresh = round(float(pre_freshness_override), 1)
    else:
        pre_fresh = compute_physiological_freshness(
            {
                "atl_eq": pre_atl,
                "acwr": pre_acwr,
                "eq_mins_28d": pre_eq28,
                "short_rest_penalty": float(base_feats.get("short_rest_penalty") or 0.0),
                "travel_km_7d": float(base_feats.get("travel_km_7d") or 0.0),
                "age_excess": age_ex_ban,
                "injury_return_risk": float(base_feats.get("injury_return_risk") or 0.0),
            },
            is_gk=is_gk,
        )

    mins = int(minutes_played or 0)
    load = max(float(eq_load_this_match or 0.0), 0.0)
    if mins <= 0:
        return {
            "pre_freshness": pre_fresh,
            "pre_atl": round(pre_atl, 1),
            "immediate_post_atl": round(pre_atl, 1),
            "immediate_post_acwr": round(pre_acwr, 3),
            "immediate_post_freshness": pre_fresh,
            "acute_freshness_drain": 0.0,
        }

    # Ensure positive load even if a 1m cameo had 0.0 recorded events
    eff_load = max(load, mins * ROLE_METABOLIC_WEIGHT.get(eff_role, 1.0) * 0.80)
    post_atl = pre_atl + eff_load
    post_eq28 = pre_eq28 + eff_load
    post_acwr = _clamp(post_atl / ctl_denom, 0.0, 2.5)

    if is_gk:
        d_ban = (
            0.14 * (post_atl - pre_atl)
            + 5.0 * (max(0.0, post_acwr - 1.25) - max(0.0, pre_acwr - 1.25))
        )
    else:
        d_ban = (
            0.135 * (post_atl - pre_atl)
            + 10.5 * (max(0.0, post_acwr - 1.05) - max(0.0, pre_acwr - 1.05))
            + 0.020 * (max(0.0, post_eq28 - 180.0) - max(0.0, pre_eq28 - 180.0))
            + 6.5 * age_ex_ban * ((post_atl - pre_atl) / 100.0)
        )
    d_ban = max(0.0, d_ban)

    alpha_role = 1.5 if is_gk else 3.5
    age_acute = max(0.0, (float(eff_age) - 29.0) / 10.0)
    d_acute = alpha_role * ((eff_load / 90.0) ** 0.85) * (1.0 + 0.25 * age_acute)

    drain = -max(0.1, round(d_ban + d_acute, 1))
    imm_post = round(max(1.0, pre_fresh + drain), 1)
    if imm_post >= pre_fresh:
        imm_post = round(max(1.0, pre_fresh - 0.1), 1)
        drain = round(imm_post - pre_fresh, 1)

    return {
        "pre_freshness": pre_fresh,
        "pre_atl": round(pre_atl, 1),
        "immediate_post_atl": round(post_atl, 1),
        "immediate_post_acwr": round(post_acwr, 3),
        "immediate_post_freshness": imm_post,
        "acute_freshness_drain": drain,
    }


def compute_athletic_trend_score(feats: Dict[str, Any], is_gk: bool) -> float:
    """
    Deterministic 0-100 Individual Athletic Form & Trend score driven by causal Kalman level/trend,
    recent duel win-rate & work-rate proxy deviations, motor-control decay, and persistent CUSUM alarm.
    """
    k_lvl = float(feats["kalman_level"])
    k_trd = float(feats["kalman_trend"])
    cusum = float(feats["cusum_neg"])
    if is_gk:
        score = 74.0 + 16.0 * k_lvl + 12.0 * k_trd - 8.0 * cusum
        return round(_clamp(score, 15.0, 98.0), 1)

    score = (
        73.0
        + 17.0 * k_lvl
        + 14.0 * k_trd
        + 8.5 * float(feats["duel_ewma_z"])
        + 8.5 * float(feats["workrate_ewma_z"])
        - 7.0 * float(feats["motor_decay_ewma_z"])
        - 9.5 * cusum
    )
    return round(_clamp(score, 10.0, 98.0), 1)
