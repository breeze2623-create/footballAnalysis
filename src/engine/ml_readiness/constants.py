from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# 6-Tier Physiological Metabolic Multipliers (grounded in UEFA/FIFA GPS literature)
ROLE_METABOLIC_WEIGHT: Dict[str, float] = {
    "GK": 0.25,
    "CB": 0.85,
    "ST": 0.95,
    "AM_W": 1.05,
    "CM_DM": 1.10,
    "WB_FB": 1.12,
}

# Chronic load floor per role to avoid ACWR blow-ups on returning/low-minute players
ROLE_CTL_FLOOR: Dict[str, float] = {
    "GK": 18.0,
    "CB": 42.0,
    "ST": 45.0,
    "AM_W": 50.0,
    "CM_DM": 52.0,
    "WB_FB": 52.0,
}

# Role-typical individual active actions per 90m (recoveries + duels + tackles + interceptions + blocks)
ROLE_ACTION_NORM_P90: Dict[str, float] = {
    "GK": 8.0,
    "CB": 18.0,
    "ST": 18.0,
    "AM_W": 21.0,
    "CM_DM": 23.0,
    "WB_FB": 22.0,
}

# Transparent domain reference scales (mean, std) per tactical role for strictly causal athletic index
ROLE_METRIC_PRIORS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "CB": {
        "rec_p90": (4.5, 2.2), "def_p90": (7.5, 3.2), "tch_p90": (68.0, 20.0),
        "box_p90": (0.8, 1.0), "duel_vol_p90": (7.0, 3.2), "att_act_p90": (1.0, 1.1),
        "duel_pct": (0.60, 0.14), "aerial_pct": (0.60, 0.18), "drb_pct": (0.55, 0.22),
        "dp_p90": (0.55, 0.70), "lost_p90": (0.50, 0.65), "fc_p90": (1.00, 0.90),
    },
    "WB_FB": {
        "rec_p90": (4.8, 2.3), "def_p90": (5.5, 2.8), "tch_p90": (64.0, 18.0),
        "box_p90": (2.5, 2.2), "duel_vol_p90": (9.5, 3.8), "att_act_p90": (3.2, 2.2),
        "duel_pct": (0.52, 0.14), "aerial_pct": (0.48, 0.18), "drb_pct": (0.52, 0.22),
        "dp_p90": (0.95, 0.95), "lost_p90": (1.10, 1.05), "fc_p90": (1.15, 0.95),
    },
    "CM_DM": {
        "rec_p90": (5.5, 2.5), "def_p90": (5.2, 2.7), "tch_p90": (70.0, 20.0),
        "box_p90": (1.8, 1.8), "duel_vol_p90": (10.0, 4.0), "att_act_p90": (2.6, 1.9),
        "prog_p90": (5.8, 3.2),
        "duel_pct": (0.53, 0.14), "aerial_pct": (0.50, 0.18), "drb_pct": (0.56, 0.22),
        "dp_p90": (1.10, 1.00), "lost_p90": (1.15, 1.05), "fc_p90": (1.30, 1.05),
    },
    "AM_W": {
        "rec_p90": (4.0, 2.2), "def_p90": (3.2, 2.2), "tch_p90": (52.0, 16.0),
        "box_p90": (4.5, 2.8), "duel_vol_p90": (10.5, 4.0), "att_act_p90": (4.5, 2.6),
        "duel_pct": (0.47, 0.14), "aerial_pct": (0.42, 0.18), "drb_pct": (0.50, 0.22),
        "dp_p90": (0.85, 0.85), "lost_p90": (1.80, 1.30), "fc_p90": (1.10, 0.95),
    },
    "ST": {
        "rec_p90": (2.5, 1.8), "def_p90": (1.8, 1.6), "tch_p90": (36.0, 12.0),
        "box_p90": (5.0, 2.8), "duel_vol_p90": (11.5, 4.2), "att_act_p90": (3.4, 2.2),
        "duel_pct": (0.43, 0.14), "aerial_pct": (0.45, 0.18), "drb_pct": (0.45, 0.22),
        "dp_p90": (0.50, 0.65), "lost_p90": (1.70, 1.25), "fc_p90": (1.40, 1.10),
    },
}

OUTFIELD_FEATURES: List[str] = [
    "atl_eq_scaled",
    "acwr",
    "eq_mins_28d_scaled",
    "short_rest_penalty",
    "travel_km_7d_scaled",
    "age_excess",
    "age_x_atl",
    "kalman_level",
    "kalman_trend",
    "cusum_neg",
    "duel_ewma_z",
    "workrate_ewma_z",
    "motor_decay_ewma_z",
    "injury_return_risk",
]

# Strict physiological monotonicity: -1 = higher value lowers next-match athletic output; +1 = raises it
OUTFIELD_MONOTONE_CST: List[int] = [
    -1,  # atl_eq_scaled
    -1,  # acwr
    -1,  # eq_mins_28d_scaled
    -1,  # short_rest_penalty
    -1,  # travel_km_7d_scaled
    -1,  # age_excess
    -1,  # age_x_atl
    +1,  # kalman_level
    +1,  # kalman_trend
    -1,  # cusum_neg
    +1,  # duel_ewma_z
    +1,  # workrate_ewma_z
    -1,  # motor_decay_ewma_z
    -1,  # injury_return_risk
]

# Bayesian prior weights on standardized features (used gently when sample is small; data takes over as N grows)
OUTFIELD_PRIOR_W: np.ndarray = np.array([
    -0.08,  # atl_eq_scaled
    -0.06,  # acwr
    -0.05,  # eq_mins_28d_scaled
    -0.07,  # short_rest_penalty
    -0.02,  # travel_km_7d_scaled
    -0.04,  # age_excess
    -0.06,  # age_x_atl
    +0.18,  # kalman_level
    +0.10,  # kalman_trend
    -0.10,  # cusum_neg
    +0.09,  # duel_ewma_z
    +0.08,  # workrate_ewma_z
    -0.06,  # motor_decay_ewma_z
    -0.10,  # injury_return_risk
], dtype=float)

GK_FEATURES: List[str] = [
    "atl_eq_scaled",
    "acwr",
    "short_rest_penalty",
    "age_excess",
    "kalman_level",
    "kalman_trend",
    "cusum_neg",
    "injury_return_risk",
]
GK_MONOTONE_CST: List[int] = [-1, -1, -1, -1, +1, +1, -1, -1]
GK_PRIOR_W: np.ndarray = np.array([-0.04, -0.03, -0.03, -0.02, +0.16, +0.08, -0.08, -0.08], dtype=float)
