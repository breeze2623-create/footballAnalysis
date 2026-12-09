from __future__ import annotations

import math
from typing import Any, Dict, Optional

from src.common.math_utils import clamp as _clamp
from src.engine.ml_readiness.constants import (
    ROLE_ACTION_NORM_P90,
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
