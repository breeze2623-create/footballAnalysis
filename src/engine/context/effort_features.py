from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.math_utils import clamp


_PROXY_LOCOMOTOR_PRIORS: Dict[str, Tuple[float, float]] = {
    # (mean, std) of composite active locomotor volume per 90 by physiological role
    "CB": (18.5, 4.8),
    "WB_FB": (23.5, 5.6),
    "CM_DM": (24.5, 5.8),
    "AM_W": (22.0, 5.5),
    "ST": (19.0, 5.2),
    "GK": (5.0, 2.5),
}

_OPTICAL_DIST_PRIORS: Dict[str, Tuple[float, float]] = {
    "CB": (9.7, 0.85),
    "WB_FB": (10.7, 0.90),
    "CM_DM": (11.3, 0.95),
    "AM_W": (10.6, 0.95),
    "ST": (9.8, 0.95),
    "GK": (4.8, 0.60),
}

_OPTICAL_HSR_PRIORS: Dict[str, Tuple[float, float]] = {
    "CB": (12.0, 4.5),
    "WB_FB": (19.5, 6.0),
    "CM_DM": (15.5, 5.5),
    "AM_W": (20.5, 6.5),
    "ST": (17.5, 6.0),
    "GK": (1.0, 1.0),
}


def compute_pure_locomotor_proxy_raw(row: Mapping[str, Any]) -> Tuple[float, float]:
    """
    Channel B pure active locomotor/pressing volume proxy per 90:
    Strictly EXCLUDES low-intensity possession circulation (passes_total, touches) AND
    strictly EXCLUDES duel win percentage / dribbled_past / fouls_committed so Channel B
    remains orthogonal to `y_duel_motor`.
    Returns (raw_composite_p90, role_standardized_z).
    """
    mins = max(float(row.get("minutes_played") or 0.0), 1.0)
    p90 = mins / 90.0
    role = str(row.get("tactical_role") or "CM_DM")
    rec = float(row.get("recoveries") or 0.0)
    def_raw = max(
        float(row.get("defensive_actions_total") or 0.0),
        float(row.get("tackles_won") or 0.0)
        + float(row.get("interceptions") or 0.0)
        + float(row.get("blocks") or 0.0)
        + float(row.get("clearances") or 0.0),
    )
    duels_tot = float(row.get("duels_total") or 0.0)
    drb_att = float(row.get("dribbles_att") or 0.0)
    fd = float(row.get("fouls_drawn") or 0.0)
    box_t = float(row.get("touches_opp_box") or 0.0)

    comp = (
        1.15 * rec
        + 0.85 * def_raw
        + 0.70 * duels_tot
        + 0.80 * (drb_att + fd)
        + 0.55 * box_t
    ) / p90
    mu, sd = _PROXY_LOCOMOTOR_PRIORS.get(role, (22.0, 5.5))
    z_val = float(clamp((comp - mu) / max(sd, 1.0), -3.0, 3.0))
    return round(float(comp), 3), round(z_val, 4)


def compute_optical_effort_z(row: Mapping[str, Any]) -> Optional[float]:
    """
    Channel A direct optical locomotor z-score when `tracking_available == True` (PL/UCL).
    Weights: 0.50 * z_role(dist_p90) + 0.38 * z_role(sprints_p90) + 0.12 * z_min_adj(top_speed_kmh).
    Returns None whenever optical tracking is unavailable or minutes_played <= 0.
    """
    if not bool(row.get("tracking_available")):
        return None
    mins = float(row.get("minutes_played") or 0.0)
    if mins <= 0.0:
        return None
    dist = row.get("distance_km")
    if dist is None or pd.isna(dist) or float(dist) <= 0.0:
        return None
    role = str(row.get("tactical_role") or "CM_DM")
    p90 = mins / 90.0
    dist_p90 = float(dist) / p90
    mu_d, sd_d = _OPTICAL_DIST_PRIORS.get(role, (10.5, 0.90))
    z_d = clamp((dist_p90 - mu_d) / max(sd_d, 0.2), -3.0, 3.0)

    spr = row.get("sprints")
    if spr is not None and not pd.isna(spr):
        spr_p90 = float(spr) / p90
        mu_s, sd_s = _OPTICAL_HSR_PRIORS.get(role, (16.0, 5.5))
        z_s = clamp((spr_p90 - mu_s) / max(sd_s, 1.0), -3.0, 3.0)
    else:
        z_s = z_d

    ts = row.get("top_speed_kmh")
    if ts is not None and not pd.isna(ts) and float(ts) > 0.0:
        exp_ts = 31.0 + 1.45 * float(math.log(max(mins, 10.0) / 90.0))
        z_v = clamp((float(ts) - exp_ts) / 2.2, -2.5, 2.5)
    else:
        z_v = 0.0

    return round(float(0.50 * z_d + 0.38 * z_s + 0.12 * z_v), 4)
