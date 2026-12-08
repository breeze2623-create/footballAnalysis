from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score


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


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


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


def _load_panel_from_db(conn) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load unified player-match panel + unavailable events + opponent baselines from a DuckDB connection."""
    has_ctx = conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
    if has_ctx:
        ctx_sql = """
            SELECT match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc,
                   is_home, possession_pct, total_duels_density, is_extra_time,
                   red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
            FROM fact_team_match_context
        """
    else:
        ctx_sql = """
            SELECT match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc,
                   is_home, possession_pct, total_duels_density, is_extra_time,
                   red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
            FROM fact_matches_all_comps
        """

    df = conn.execute(f"""
        WITH mctx AS ({ctx_sql})
        SELECT p.*,
               m.opponent_id, m.opponent_name, m.competition, m.kickoff_utc, m.is_home,
               m.possession_pct, m.total_duels_density, m.is_extra_time,
               m.red_card_mins_for, m.red_card_mins_against, m.total_mins, m.imputed_flag,
               w.temperature, w.relative_humidity, w.precipitation
        FROM fact_player_match p
        JOIN mctx m ON p.match_id = m.match_id AND p.team_id = m.team_id
        LEFT JOIN fact_match_weather w ON p.match_id = w.match_id
        ORDER BY m.kickoff_utc ASC, p.match_id ASC, p.player_id ASC
    """).df()

    df_unavail = conn.execute(f"""
        WITH mctx AS ({ctx_sql})
        SELECT u.match_id, u.team_id, u.player_id, u.player_name, u.age, u.unavail_type,
               m.kickoff_utc
        FROM fact_player_unavailable u
        JOIN mctx m ON u.match_id = m.match_id AND u.team_id = m.team_id
        ORDER BY m.kickoff_utc ASC
    """).df()

    df_opp = conn.execute("SELECT team_id, smoothed_xg_for_pm, smoothed_xg_against_pm FROM dim_opponent_baselines").df()
    return df, df_unavail, df_opp


def _extract_raw_athletic_components(
    row: Dict[str, Any],
    role: str,
    prior_duel_rate: float,
    prior_aerial_rate: float,
    prior_drb_rate: float,
) -> Tuple[float, float, float, float]:
    """
    Compute (athletic_raw_A, workrate_z, duel_exec_z, motor_decay_z) using ONLY public FotMob metrics
    and transparent role priors (zero future leakage).
    """
    mins = max(float(row.get("minutes_played") or 0.0), 1.0)
    p90 = mins / 90.0

    if role == "GK":
        gp = _clamp(float(row.get("goals_prevented") or 0.0), -2.5, 2.5)
        p_tot = max(float(row.get("passes_total") or 0.0), 1.0)
        p_acc = float(row.get("passes_accurate") or 0.0) / p_tot
        cs = (float(row.get("high_claims") or 0.0) + float(row.get("sweeper_actions") or 0.0)) / p90
        a_gk = 0.55 * gp + 0.25 * _clamp((p_acc - 0.72) / 0.12, -2.5, 2.5) + 0.20 * _clamp((cs - 1.0) / 1.5, -2.0, 2.5)
        return float(a_gk), 0.0, float(gp), 0.0

    pri = ROLE_METRIC_PRIORS.get(role, ROLE_METRIC_PRIORS["CM_DM"])

    def z(val: float, key: str) -> float:
        mu, sd = pri[key]
        return _clamp((val - mu) / max(sd, 1e-6), -3.0, 3.0)

    duels_won = float(row.get("duels_won") or 0.0)
    duels_tot = float(row.get("duels_total") or 0.0)
    duels_lost = float(row.get("duels_lost") or 0.0)
    if duels_tot <= 0.0 and (duels_won + duels_lost) > 0.0:
        duels_tot = duels_won + duels_lost

    rec = float(row.get("recoveries") or 0.0)
    clearances = float(row.get("clearances") or 0.0)
    def_raw = max(
        float(row.get("defensive_actions_total") or 0.0),
        float(row.get("tackles_won") or 0.0)
        + float(row.get("interceptions") or 0.0)
        + float(row.get("blocks") or 0.0)
        + clearances,
    )
    touches = float(row.get("touches") or 0.0)
    if touches <= 0.0:
        # Graceful fallback for minimal synthetic test fixtures lacking 'touches'
        touches = float(row.get("passes_total") or 0.0) + float(row.get("dribbles_att") or 0.0) + duels_tot
    box_t = float(row.get("touches_opp_box") or 0.0)
    drb_att = float(row.get("dribbles_att") or 0.0)
    fd = float(row.get("fouls_drawn") or 0.0)

    # 1) Work-rate / running proxy sub-index
    w_terms = [
        (0.26, z(rec / p90, "rec_p90")) if rec > 0 else (0.10, z(def_raw / p90, "def_p90")),
        (0.24, z(def_raw / p90, "def_p90")),
        (0.18, z(touches / p90, "tch_p90")),
        (0.18, z(duels_tot / p90, "duel_vol_p90")),
        (0.14, z((drb_att + fd) / p90, "att_act_p90")),
    ]
    if role in ("ST", "AM_W", "WB_FB"):
        w_terms.append((0.18, z(box_t / p90, "box_p90")))
    w_sum_wt = sum(wt for wt, _ in w_terms)
    workrate_z = sum(wt * v for wt, v in w_terms) / max(w_sum_wt, 1e-6)

    # 2) Empirical-Bayes shrunk duel execution sub-index (strictly separate ground agility from static aerials!)
    ae_w = float(row.get("aerials_won") or 0.0)
    ae_t = float(row.get("aerials_total") or 0.0)
    gd_w = max(duels_won - ae_w, 0.0)
    gd_t = max(duels_tot - ae_t, 0.0)
    if gd_t <= 0.0 and duels_tot > 0.0:
        # Fallback if a fixture only supplied combined duels without aerial split
        gd_w, gd_t = duels_won, duels_tot

    ground_pct = (gd_w + 4.0 * prior_duel_rate) / (gd_t + 4.0)
    aerial_pct = (ae_w + 3.0 * prior_aerial_rate) / (ae_t + 3.0)
    drb_s = float(row.get("dribbles_succ") or 0.0)
    drb_pct = (drb_s + 2.0 * prior_drb_rate) / (drb_att + 2.0)

    duel_exec_z = 0.55 * z(ground_pct, "duel_pct") + 0.25 * z(drb_pct, "drb_pct") + 0.20 * z(aerial_pct, "aerial_pct")

    # 3) Neuromuscular fatigue / motor-control error sub-index (higher = worse)
    dp_p90 = float(row.get("dribbled_past") or 0.0) / p90
    lost_p90 = float(row.get("possession_lost") or 0.0) / p90
    fc_p90 = float(row.get("fouls_committed") or 0.0) / p90
    motor_decay_z = 0.40 * z(dp_p90, "dp_p90") + 0.35 * z(lost_p90, "lost_p90") + 0.25 * z(fc_p90, "fc_p90")

    a_raw = 0.40 * workrate_z + 0.42 * duel_exec_z - 0.18 * motor_decay_z
    return float(a_raw), float(workrate_z), float(duel_exec_z), float(motor_decay_z)


def build_causal_feature_panel(
    conn,
    cfg: Dict[str, Any],
    cutoff_utc: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """
    Build strictly causal (zero future leakage) player-match feature & target panel across all teams in conn,
    and return latest per-player causal state snapshot for next-match readiness inference.
    """
    df_all, df_unavail, df_opp = _load_panel_from_db(conn)
    if df_all.empty:
        return pd.DataFrame(), {}

    df_all = df_all.copy()
    df_all["kickoff_dt"] = pd.to_datetime(df_all["kickoff_utc"]).dt.tz_localize(None)
    if cutoff_utc is not None:
        cut = cutoff_utc.replace(tzinfo=None)
        df_all = df_all[df_all["kickoff_dt"] <= cut].copy()
        if not df_unavail.empty:
            df_unavail = df_unavail.copy()
            df_unavail["kickoff_dt"] = pd.to_datetime(df_unavail["kickoff_utc"]).dt.tz_localize(None)
            df_unavail = df_unavail[df_unavail["kickoff_dt"] <= cut].copy()
    elif not df_unavail.empty:
        df_unavail = df_unavail.copy()
        df_unavail["kickoff_dt"] = pd.to_datetime(df_unavail["kickoff_utc"]).dt.tz_localize(None)

    if df_all.empty:
        return pd.DataFrame(), {}

    # Opponent smoothed strength map (for causal match context control)
    p_for = float(cfg.get("league_prior_npxg", 1.32))
    p_ag = float(cfg.get("league_prior_npxga", 1.32))
    opp_map = {
        int(r["team_id"]): (float(r["smoothed_xg_for_pm"]), float(r["smoothed_xg_against_pm"]))
        for _, r in df_opp.iterrows()
    } if not df_opp.empty else {}

    # Index public injury unavailable dates per player for causal post-injury-return & future injury-onset labels
    injury_dates_by_pid: Dict[int, List[datetime]] = {}
    if not df_unavail.empty:
        inj_u = df_unavail[df_unavail["unavail_type"].astype(str).str.lower() == "injury"]
        for _, ur in inj_u.iterrows():
            pid_u = int(ur["player_id"])
            injury_dates_by_pid.setdefault(pid_u, []).append(ur["kickoff_dt"].to_pydatetime())
    for pid_u in injury_dates_by_pid:
        injury_dates_by_pid[pid_u].sort()

    # Coordinates for 7d away travel calculation
    home_lat = float(cfg.get("home_stadium", {}).get("lat", 45.4781))
    home_lon = float(cfg.get("home_stadium", {}).get("lon", 9.1240))
    coords = cfg.get("stadium_coords", {})

    # Per-player causal state dictionary
    pstate: Dict[int, Dict[str, Any]] = {}
    # History buffer for strictly causal context regression (only matches strictly BEFORE current kickoff_dt)
    ctx_hist_X: List[List[float]] = []
    ctx_hist_y: List[float] = []
    ctx_model_cache: Optional[Ridge] = None
    ctx_model_n = 0

    feature_rows: List[Dict[str, Any]] = []

    # Process strictly in chronological batches by kickoff_dt so same-timestamp matches never leak into each other
    df_played = df_all[df_all["minutes_played"] > 0].sort_values(["kickoff_dt", "match_id", "player_id"]).copy()
    if df_played.empty:
        return pd.DataFrame(), {}

    for ko_ts, batch in df_played.groupby("kickoff_dt", sort=True):
        ko_dt = ko_ts.to_pydatetime()

        # Refit causal context adjustment model strictly on prior observations (< ko_dt)
        if len(ctx_hist_y) >= 40 and (ctx_model_cache is None or len(ctx_hist_y) - ctx_model_n >= 20):
            ctx_model_cache = Ridge(alpha=15.0)
            ctx_model_cache.fit(np.asarray(ctx_hist_X, dtype=float), np.asarray(ctx_hist_y, dtype=float))
            ctx_model_n = len(ctx_hist_y)

        batch_ctx_updates: List[Tuple[List[float], float]] = []

        for _, r_ser in batch.iterrows():
            r = r_ser.to_dict()
            pid = int(r["player_id"])
            tid = int(r["team_id"])
            mid = int(r["match_id"])
            pname = str(r["player_name"])
            mins = int(r["minutes_played"])
            role = resolve_tactical_role(r.get("tactical_role"), r.get("position_line"))
            is_gk = (role == "GK")
            age = int(r.get("age") or 0)

            st = pstate.get(pid)
            if st is None:
                pri = ROLE_METRIC_PRIORS.get(role, ROLE_METRIC_PRIORS["CM_DM"])
                st = {
                    "player_id": pid,
                    "player_name": pname,
                    "team_id": tid,
                    "position_line": str(r.get("position_line") or "MID"),
                    "last_role": role,
                    "age": age,
                    "n_matches": 0,
                    "total_mins": 0,
                    "last_ko": None,
                    "last_injured_out": False,
                    # History of (ko_dt, eq_load, raw_mins, is_home, opp_name, is_starter)
                    "load_hist": [],
                    # Expanding player baseline for A_ctx
                    "a_ctx_wsum": 0.0,
                    "a_ctx_msum": 0.0,
                    # Expanding duel/aerial/dribble rate priors
                    "duel_w": 4.0 * (pri["duel_pct"][0] if not is_gk else 0.5),
                    "duel_t": 4.0,
                    "aer_w": 3.0 * (pri["aerial_pct"][0] if not is_gk else 0.5),
                    "aer_t": 3.0,
                    "drb_w": 2.0 * (pri["drb_pct"][0] if not is_gk else 0.5),
                    "drb_t": 2.0,
                    # 1D Local Level + Trend Kalman state [level, trend] & 2x2 cov P
                    "k_x": np.array([0.0, 0.0], dtype=float),
                    "k_P": np.array([[0.50, 0.0], [0.0, 0.05]], dtype=float),
                    # Sub-component EWMAs & CUSUM
                    "cusum_neg": 0.0,
                    "duel_ewma_z": 0.0,
                    "workrate_ewma_z": 0.0,
                    "motor_decay_ewma_z": 0.0,
                    "duel_base_z": 0.0,
                    "work_base_z": 0.0,
                    "motor_base_z": 0.0,
                    "n_sub": 0,
                    # Short-rest vs normal-rest residual accumulator
                    "short_rest_sum": 0.0,
                    "short_rest_n": 0,
                    "norm_rest_sum": 0.0,
                    "norm_rest_n": 0,
                    "last_rating": 0.0,
                    "last_y_ath": 0.0,
                }
                pstate[pid] = st
            else:
                st["team_id"] = tid
                st["player_name"] = pname
                st["position_line"] = str(r.get("position_line") or st["position_line"])
                if mins >= 20 or st["total_mins"] < 20:
                    st["last_role"] = role
                if age > 0:
                    st["age"] = age

            eff_age = st["age"] if st["age"] > 0 else 26
            tau_a = age_recovery_tau_days(eff_age)

            # ---- A. Compute strictly PRE-MATCH (t-1) features at kickoff ko_dt ----
            feats = _compute_pre_match_features_from_state(
                st=st,
                target_ko=ko_dt,
                target_role=role,
                eff_age=eff_age,
                tau_a=tau_a,
                injury_dates=injury_dates_by_pid.get(pid, []),
                home_lat=home_lat,
                home_lon=home_lon,
                coords=coords,
            )

            # ---- B. Observe match t athletic performance & target y_ath ----
            prior_duel_r = st["duel_w"] / max(st["duel_t"], 1.0)
            prior_aer_r = st["aer_w"] / max(st["aer_t"], 1.0)
            prior_drb_r = st["drb_w"] / max(st["drb_t"], 1.0)
            a_raw, wr_z, dl_z, md_z = _extract_raw_athletic_components(
                r, role, prior_duel_r, prior_aer_r, prior_drb_r
            )

            opp_id = int(r.get("opponent_id") or 0)
            opp_xgf, opp_xga = opp_map.get(opp_id, (p_for, p_ag))
            tot_m = max(float(r.get("total_mins") or 90.0), 90.0)
            red_share = float(r.get("red_card_mins_for") or 0.0) / tot_m
            poss_c = (float(r.get("possession_pct") if r.get("possession_pct") is not None else 50.0) / 100.0) - 0.50
            ctx_vec = [poss_c, opp_xgf - p_for, opp_xga - p_ag, (0.5 if bool(r.get("is_home")) else -0.5), red_share]

            if (not is_gk) and ctx_model_cache is not None:
                ctx_hat = float(ctx_model_cache.predict(np.asarray([ctx_vec], dtype=float))[0])
            else:
                ctx_hat = 0.0
            a_ctx = a_raw - ctx_hat

            # Player's strictly historical personal baseline (shrunk with k=450m = 5 full matches, aligned with V2.1 k=5 prior, preventing finite-sample Nickell bias)
            mu_player_prior = st["a_ctx_wsum"] / (st["a_ctx_msum"] + 450.0)
            y_ath = _clamp(a_ctx - mu_player_prior, -3.0, 3.0)

            # Public injury-onset external validation label (ONLY used for evaluation, NEVER as an input feature!):
            # True if player suffered injured_sub_out in this match OR appeared in unavailable(type='injury') within 10 days after
            inj_sub_now = bool(r.get("injured_sub_out"))
            inj_after_10d = any(
                0.5 <= (d_inj - ko_dt).total_seconds() / 86400.0 <= 10.5
                for d_inj in injury_dates_by_pid.get(pid, [])
            )
            injury_onset_event = bool(inj_sub_now or inj_after_10d)

            eq_load = compute_match_equivalent_load(r)

            feature_rows.append({
                "match_id": mid,
                "team_id": tid,
                "player_id": pid,
                "player_name": pname,
                "position_line": str(r.get("position_line") or "MID"),
                "tactical_role": role,
                "is_gk": is_gk,
                "age": eff_age,
                "kickoff_utc": ko_dt,
                "opponent_name": str(r.get("opponent_name") or ""),
                "competition": str(r.get("competition") or ""),
                "minutes_played": mins,
                "rating": float(r.get("rating") or 0.0),
                "eq_load_this_match": eq_load,
                "a_raw": round(a_raw, 4),
                "a_ctx": round(a_ctx, 4),
                "y_ath": round(y_ath, 4),
                "workrate_z_obs": round(wr_z, 4),
                "duel_exec_z_obs": round(dl_z, 4),
                "motor_decay_z_obs": round(md_z, 4),
                "injured_sub_out": inj_sub_now,
                "injury_onset_event": injury_onset_event,
                **feats,
            })

            # ---- C. Update causal state AFTER observing match t ----
            if (not is_gk) and mins >= 30:
                batch_ctx_updates.append((ctx_vec, a_raw))

            # Advance Kalman over gap and perform measurement update
            _kalman_update_state(st, ko_dt, y_ath, mins)

            # Update CUSUM & sub-component EWMAs (relative to player's own expanding baseline)
            delta_d = (ko_dt - st["last_ko"]).total_seconds() / 86400.0 if st["last_ko"] is not None else 7.0
            cusum_decay = math.exp(-max(delta_d, 0.0) / 21.0)
            w_m = min(mins / 90.0, 1.0)
            st["cusum_neg"] = max(0.0, st["cusum_neg"] * cusum_decay + (-y_ath - 0.15) * w_m)

            if not is_gk and mins >= 20:
                n_s = st["n_sub"]
                dl_dev = dl_z - st["duel_base_z"] if n_s >= 1 else 0.0
                wr_dev = wr_z - st["work_base_z"] if n_s >= 1 else 0.0
                md_dev = md_z - st["motor_base_z"] if n_s >= 1 else 0.0
                alpha_e = 0.45 * w_m
                st["duel_ewma_z"] = (1.0 - alpha_e) * st["duel_ewma_z"] + alpha_e * dl_dev
                st["workrate_ewma_z"] = (1.0 - alpha_e) * st["workrate_ewma_z"] + alpha_e * wr_dev
                st["motor_decay_ewma_z"] = (1.0 - alpha_e) * st["motor_decay_ewma_z"] + alpha_e * md_dev
                # Slowly update expanding personal baseline (shrunk)
                st["duel_base_z"] = (st["duel_base_z"] * n_s + dl_z) / (n_s + 1.0)
                st["work_base_z"] = (st["work_base_z"] * n_s + wr_z) / (n_s + 1.0)
                st["motor_base_z"] = (st["motor_base_z"] * n_s + md_z) / (n_s + 1.0)
                st["n_sub"] = n_s + 1

            # Update short-rest vs normal-rest historical gap
            if mins >= 30 and feats["rest_hours"] is not None:
                if feats["rest_hours"] < 96.0:
                    st["short_rest_sum"] += y_ath
                    st["short_rest_n"] += 1
                elif feats["rest_hours"] >= 120.0:
                    st["norm_rest_sum"] += y_ath
                    st["norm_rest_n"] += 1

            # Update expanding player baseline & ground/aerial/dribble rate priors
            st["a_ctx_wsum"] += mins * a_ctx
            st["a_ctx_msum"] += mins
            duels_won = float(r.get("duels_won") or 0.0)
            duels_tot = float(r.get("duels_total") or 0.0) or (duels_won + float(r.get("duels_lost") or 0.0))
            ae_w_u = float(r.get("aerials_won") or 0.0)
            ae_t_u = float(r.get("aerials_total") or 0.0)
            gd_w_u = max(duels_won - ae_w_u, 0.0)
            gd_t_u = max(duels_tot - ae_t_u, 0.0)
            st["duel_w"] += gd_w_u if gd_t_u > 0 else duels_won
            st["duel_t"] += gd_t_u if gd_t_u > 0 else duels_tot
            st["aer_w"] += ae_w_u
            st["aer_t"] += ae_t_u
            st["drb_w"] += float(r.get("dribbles_succ") or 0.0)
            st["drb_t"] += float(r.get("dribbles_att") or 0.0)

            st["load_hist"].append({
                "ko_dt": ko_dt,
                "eq_load": eq_load,
                "raw_mins": mins,
                "is_home": bool(r.get("is_home")),
                "opp_name": str(r.get("opponent_name") or ""),
                "is_starter": bool(r.get("is_starter")),
            })
            st["n_matches"] += 1
            st["total_mins"] += mins
            st["last_ko"] = ko_dt
            st["last_injured_out"] = inj_sub_now
            st["last_rating"] = float(r.get("rating") or 0.0)
            st["last_y_ath"] = y_ath

        for cv, ay in batch_ctx_updates:
            ctx_hist_X.append(cv)
            ctx_hist_y.append(ay)

    return pd.DataFrame(feature_rows), pstate


def _kalman_predict_state(st: Dict[str, Any], target_ko: datetime) -> Tuple[float, float, float]:
    """Propagate player's Kalman [level, trend] state causally to target_ko without mutating state."""
    x = st["k_x"].copy()
    P = st["k_P"].copy()
    if st["last_ko"] is None:
        return 0.0, 0.0, float(P[0, 0])
    delta_d = _clamp((target_ko - st["last_ko"]).total_seconds() / 86400.0, 0.5, 45.0)
    trend_decay = math.exp(-delta_d / 14.0)
    step = min(delta_d / 7.0, 1.5)
    F = np.array([[1.0, step], [0.0, trend_decay]], dtype=float)
    # Process noise scales with elapsed days (widens uncertainty across 14-21d FIFA international breaks)
    q_scale = delta_d / 7.0
    Q = np.array([[0.06 * q_scale, 0.0], [0.0, 0.015 * q_scale]], dtype=float)
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return float(_clamp(x_pred[0], -2.5, 2.5)), float(_clamp(x_pred[1], -1.2, 1.2)), float(P_pred[0, 0])


def _kalman_update_state(st: Dict[str, Any], ko_dt: datetime, y_obs: float, mins: int) -> None:
    """In-place causal Kalman prediction + measurement update on match ko_dt."""
    x = st["k_x"].copy()
    P = st["k_P"].copy()
    if st["last_ko"] is not None:
        delta_d = _clamp((ko_dt - st["last_ko"]).total_seconds() / 86400.0, 0.5, 45.0)
        trend_decay = math.exp(-delta_d / 14.0)
        step = min(delta_d / 7.0, 1.5)
        F = np.array([[1.0, step], [0.0, trend_decay]], dtype=float)
        q_scale = delta_d / 7.0
        Q = np.array([[0.06 * q_scale, 0.0], [0.0, 0.015 * q_scale]], dtype=float)
        x = F @ x
        P = F @ P @ F.T + Q

    # Measurement noise R inversely proportional to minutes played (cameos have weak update weight)
    R = 0.65 * (90.0 / max(float(mins), 15.0))
    H = np.array([[1.0, 0.0]], dtype=float)
    S = float((H @ P @ H.T)[0, 0] + R)
    K = (P @ H.T).ravel() / max(S, 1e-6)
    innov = y_obs - float(x[0])
    x_new = x + K * innov
    P_new = (np.eye(2) - np.outer(K, H.ravel())) @ P
    st["k_x"] = np.array([_clamp(x_new[0], -2.5, 2.5), _clamp(x_new[1], -1.2, 1.2)], dtype=float)
    st["k_P"] = P_new


def _compute_pre_match_features_from_state(
    st: Dict[str, Any],
    target_ko: datetime,
    target_role: str,
    eff_age: int,
    tau_a: float,
    injury_dates: List[datetime],
    home_lat: float,
    home_lon: float,
    coords: Dict[str, List[float]],
) -> Dict[str, Any]:
    """Compute strictly pre-match physiological load + causal athletic state features at target_ko."""
    atl_eq = 0.0
    ctl_sum = 0.0
    raw_mins_14d = 0
    eq_mins_14d = 0.0
    eq_mins_28d = 0.0
    starts_21d = 0
    travel_km_7d = 0.0

    for rec in st["load_hist"]:
        dt_days = (target_ko - rec["ko_dt"]).total_seconds() / 86400.0
        if dt_days <= 0.0:
            continue
        eq_l = float(rec["eq_load"])
        if dt_days <= 60.0:
            atl_eq += eq_l * math.exp(-dt_days / tau_a)
            ctl_sum += eq_l * math.exp(-dt_days / 28.0)
        if dt_days <= 14.0:
            raw_mins_14d += int(rec["raw_mins"])
            eq_mins_14d += eq_l
        if dt_days <= 28.0:
            eq_mins_28d += eq_l
        if dt_days <= 21.0 and rec["is_starter"]:
            starts_21d += 1
        if dt_days <= 7.0 and not rec["is_home"]:
            olat, olon = coords.get(rec["opp_name"], [home_lat, home_lon])
            travel_km_7d += 2.0 * _haversine_km(home_lat, home_lon, float(olat), float(olon))

    # Normalize CTL to match ATL's 7-day acute scale (~1/4 of 28-day exponential integral)
    ctl_eq = ctl_sum * (tau_a / 28.0)
    ctl_floor = ROLE_CTL_FLOOR.get(target_role, 50.0)
    acwr = _clamp(atl_eq / max(ctl_eq, ctl_floor), 0.0, 2.5)

    rest_hours: Optional[float] = None
    if st["last_ko"] is not None:
        rest_hours = round(max((target_ko - st["last_ko"]).total_seconds() / 3600.0, 0.0), 1)
    short_rest_penalty = _clamp((96.0 - rest_hours) / 96.0, 0.0, 1.0) if (rest_hours is not None and rest_hours < 96.0) else 0.0

    # Causal Kalman prediction & decayed CUSUM at target_ko
    k_lvl, k_trd, k_var = _kalman_predict_state(st, target_ko)
    delta_d = (target_ko - st["last_ko"]).total_seconds() / 86400.0 if st["last_ko"] is not None else 7.0
    cusum_now = st["cusum_neg"] * math.exp(-max(delta_d, 0.0) / 21.0)

    # Public injury return / last-match injury-sub risk (strictly < target_ko)
    prior_inj_21d = any(0.1 <= (target_ko - d).total_seconds() / 86400.0 <= 21.0 for d in injury_dates)
    prior_inj_90d = sum(1 for d in injury_dates if 0.1 <= (target_ko - d).total_seconds() / 86400.0 <= 90.0)
    last_inj_out = bool(st["last_injured_out"]) and (delta_d <= 14.0)
    injury_return_risk = 1.0 if last_inj_out else (0.5 if prior_inj_21d else 0.0)

    age_excess = max(0.0, (float(eff_age) - 26.0) / 10.0)
    atl_scaled = atl_eq / 100.0

    # Personal short-rest gap (shrunk)
    if st["short_rest_n"] >= 1 and st["norm_rest_n"] >= 1:
        sr_mean = st["short_rest_sum"] / st["short_rest_n"]
        nr_mean = st["norm_rest_sum"] / st["norm_rest_n"]
        shrink = min(st["short_rest_n"], st["norm_rest_n"]) / (min(st["short_rest_n"], st["norm_rest_n"]) + 3.0)
        personal_sr_gap = round(shrink * (sr_mean - nr_mean), 3)
    else:
        personal_sr_gap = 0.0

    return {
        "n_prior_matches": int(st["n_matches"]),
        "raw_mins_14d": int(raw_mins_14d),
        "eq_mins_14d": round(eq_mins_14d, 1),
        "eq_mins_28d": round(eq_mins_28d, 1),
        "eq_mins_28d_scaled": round(eq_mins_28d / 500.0, 4),
        "atl_eq": round(atl_eq, 1),
        "atl_eq_scaled": round(atl_scaled, 4),
        "ctl_eq": round(ctl_eq, 1),
        "acwr": round(acwr, 3),
        "rest_hours": rest_hours,
        "short_rest_penalty": round(short_rest_penalty, 4),
        "starts_21d": int(starts_21d),
        "travel_km_7d": round(travel_km_7d, 1),
        "travel_km_7d_scaled": round(travel_km_7d / 1000.0, 4),
        "age_excess": round(age_excess, 4),
        "age_x_atl": round(age_excess * atl_scaled, 4),
        "kalman_level": round(k_lvl, 4),
        "kalman_trend": round(k_trd, 4),
        "kalman_var": round(k_var, 4),
        "cusum_neg": round(cusum_now, 4),
        "duel_ewma_z": round(float(st["duel_ewma_z"]), 4),
        "workrate_ewma_z": round(float(st["workrate_ewma_z"]), 4),
        "motor_decay_ewma_z": round(float(st["motor_decay_ewma_z"]), 4),
        "personal_short_rest_gap": personal_sr_gap,
        "post_injury_return_flag": bool(prior_inj_21d),
        "last_match_injured_out": bool(last_inj_out),
        "recent_injuries_90d": int(prior_inj_90d),
        "injury_return_risk": round(injury_return_risk, 3),
    }


class SignConstrainedHierarchicalRidge:
    """
    Bayesian Prior-Centered, Physiologically Sign-Constrained Ridge Regression
    with Empirical-Bayes player random intercepts & fatigue sensitivity slopes.
    Never violates monotone sports-science signs even in cold-start regimes.
    """

    def __init__(
        self,
        feature_names: List[str],
        monotone_cst: List[int],
        prior_w: np.ndarray,
        alpha: float = 25.0,
    ):
        self.feature_names = feature_names
        self.monotone_cst = monotone_cst
        self.prior_w = np.asarray(prior_w, dtype=float)
        self.alpha = float(alpha)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.coef_: np.ndarray = self.prior_w.copy()
        self.intercept_: float = 0.0
        self.player_intercepts_: Dict[int, float] = {}
        self.player_atl_slopes_: Dict[int, float] = {}
        self.fitted_n_: int = 0

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return (X - self.mean_) / self.std_

    def fit(self, df: pd.DataFrame, target_col: str = "y_ath") -> "SignConstrainedHierarchicalRidge":
        sub = df[df["minutes_played"] >= 30].copy()
        self.fitted_n_ = len(sub)
        if self.fitted_n_ < 15:
            self.mean_ = np.zeros(len(self.feature_names), dtype=float)
            self.std_ = np.ones(len(self.feature_names), dtype=float)
            self.coef_ = self.prior_w.copy()
            self.intercept_ = 0.0
            return self

        X_raw = sub[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        y = sub[target_col].fillna(0.0).to_numpy(dtype=float)
        self.mean_ = X_raw.mean(axis=0)
        std = X_raw.std(axis=0)
        self.std_ = np.where(std < 1e-6, 1.0, std)
        Xs = self._standardize(X_raw)

        # Solve min ||[Xs, 1] [w; b] - y||^2 + alpha * ||w - w_prior||^2
        # subject to sign(w_j) == monotone_cst[j]
        n_f = len(self.feature_names)
        sqrt_a = math.sqrt(self.alpha)
        A_top = np.hstack([Xs, np.ones((len(Xs), 1), dtype=float)])
        A_reg = np.hstack([sqrt_a * np.eye(n_f, dtype=float), np.zeros((n_f, 1), dtype=float)])
        A = np.vstack([A_top, A_reg])
        b_vec = np.concatenate([y, sqrt_a * self.prior_w])

        lb = np.array([0.0 if c > 0 else -np.inf for c in self.monotone_cst] + [-1.0], dtype=float)
        ub = np.array([0.0 if c < 0 else np.inf for c in self.monotone_cst] + [1.0], dtype=float)
        res = lsq_linear(A, b_vec, bounds=(lb, ub), method="trf")
        self.coef_ = res.x[:n_f]
        self.intercept_ = float(res.x[n_f])

        # Empirical-Bayes player random intercept & ATL fatigue-sensitivity slope (shrunk strongly for stability)
        preds_global = Xs @ self.coef_ + self.intercept_
        resid = y - preds_global
        atl_idx = self.feature_names.index("atl_eq_scaled") if "atl_eq_scaled" in self.feature_names else 0
        atl_z = Xs[:, atl_idx]

        self.player_intercepts_ = {}
        self.player_atl_slopes_ = {}
        pids = sub["player_id"].to_numpy()
        for pid in np.unique(pids):
            mask = pids == pid
            n_p = int(mask.sum())
            if n_p < 3:
                continue
            r_p = resid[mask]
            # Shrink random intercept tightly toward 0 (k=20) so early-season form cannot mask recent decline
            self.player_intercepts_[int(pid)] = float(_clamp(r_p.sum() / (n_p + 20.0), -0.20, 0.20))
            # Strictly non-positive extra individual fatigue sensitivity (never rewards higher acute load)
            az_p = atl_z[mask]
            denom = float(np.dot(az_p, az_p)) + 16.0
            slope_p = float(np.dot(az_p, r_p) / denom)
            self.player_atl_slopes_[int(pid)] = float(_clamp(slope_p, -0.15, 0.0))

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.array([], dtype=float)
        X_raw = df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        Xs = self._standardize(X_raw)
        base = Xs @ self.coef_ + self.intercept_
        atl_idx = self.feature_names.index("atl_eq_scaled") if "atl_eq_scaled" in self.feature_names else 0
        atl_z = Xs[:, atl_idx]
        adj = np.zeros(len(df), dtype=float)
        if "player_id" in df.columns:
            for i, pid in enumerate(df["player_id"].to_numpy()):
                p_int = self.player_intercepts_.get(int(pid), 0.0)
                p_slp = self.player_atl_slopes_.get(int(pid), 0.0)
                adj[i] = p_int + p_slp * atl_z[i]
        return np.clip(base + adj, -2.5, 2.5)

    def explain_row(self, row_df: pd.DataFrame) -> Dict[str, float]:
        """Exact additive feature contributions on standardized scale for transparent interpretability."""
        X_raw = row_df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        Xs = self._standardize(X_raw)[0]
        return {name: round(float(Xs[i] * self.coef_[i]), 4) for i, name in enumerate(self.feature_names)}


class MonotoneHistGBMReadiness:
    """Physiologically monotone-constrained HistGradientBoostingRegressor for nonlinear thresholds."""

    def __init__(self, feature_names: List[str], monotone_cst: List[int]):
        self.feature_names = feature_names
        self.monotone_cst = monotone_cst
        self.model: Optional[HistGradientBoostingRegressor] = None
        self.fitted_n_: int = 0

    def fit(self, df: pd.DataFrame, target_col: str = "y_ath") -> "MonotoneHistGBMReadiness":
        sub = df[df["minutes_played"] >= 30].copy()
        self.fitted_n_ = len(sub)
        if self.fitted_n_ < 200:
            self.model = None
            return self
        X = sub[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        y = sub[target_col].fillna(0.0).to_numpy(dtype=float)
        self.model = HistGradientBoostingRegressor(
            monotonic_cst=self.monotone_cst,
            max_depth=3,
            min_samples_leaf=30,
            l2_regularization=6.0,
            max_iter=80,
            learning_rate=0.04,
            random_state=42,
        )
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty or self.model is None:
            return np.zeros(len(df), dtype=float)
        X = df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        return np.clip(self.model.predict(X), -2.5, 2.5)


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
        # Goalkeeper metabolic drain is dramatically smaller than outfield
        penalty = (
            0.14 * atl
            + 5.0 * max(0.0, acwr - 1.25)
            + 5.0 * srp
            + 2.5 * travel_k
            + 18.0 * inj_r
        )
        return round(_clamp(96.0 - penalty, 25.0, 98.0), 1)

    # Outfield freshness: captures acute load, chronic 28d accumulation, age interaction, short rest & injury sub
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


def _map_readiness_and_quadrant(
    y_hat: float,
    freshness: float,
    trend_score: float,
    last_inj_out: bool,
    ci_half_sigma: float,
) -> Tuple[float, float, float, str, str, str]:
    """Map ML predicted delta + freshness + trend into calibrated 0-100 readiness, CI, tier, quadrant, and minute cap."""
    # Predicted next-match athletic delta (regularized ML predictions have smaller variance than raw y_ath -> scale x28)
    ml_comp = _clamp(73.0 + 28.0 * float(y_hat), 8.0, 98.0)
    # Empirically validated weighting: 40% ML prediction + 25% Banister freshness + 35% individual athletic trend
    readiness = 0.40 * ml_comp + 0.25 * freshness + 0.35 * trend_score
    if last_inj_out:
        readiness = min(readiness, 46.0)
    readiness = round(_clamp(readiness, 5.0, 98.0), 1)

    ci_pts = round(0.40 * 28.0 * float(ci_half_sigma), 1)
    ci_lo = round(_clamp(readiness - ci_pts, 0.0, 100.0), 1)
    ci_hi = round(_clamp(readiness + ci_pts, 0.0, 100.0), 1)

    if readiness >= 75.0:
        tier = "GREEN_READY"
    elif readiness >= 55.0:
        tier = "AMBER_WATCH"
    else:
        tier = "RED_HIGH_RISK"

    if last_inj_out:
        quad = "Q3_FATIGUE_COLLAPSE"
        cap = "上场伤退·必须先过第10项队医核查/建议轮休"
    elif freshness >= 68.0 and trend_score >= 65.0:
        quad = "Q1_FRESH_STRONG"
        cap = "90m OK（状态充沛）"
    elif freshness < 68.0 and trend_score >= 65.0:
        quad = "Q2_OVERLOAD_RISK"
        cap = "建议 60-65m 保护性换人（防过载拉伤）"
    elif freshness < 68.0 and trend_score < 65.0:
        quad = "Q3_FATIGUE_COLLAPSE"
        cap = "强烈建议轮休或替补 20-30m（高负荷+机能下滑）"
    else:
        quad = "Q4_NON_LOAD_DECLINE"
        cap = "触发第10项人工核查（低负荷却机能下滑：排查轻伤/心态/战术）"

    return readiness, ci_lo, ci_hi, tier, quad, cap


def _build_top_drivers(
    feats: Dict[str, Any],
    role: str,
    age: int,
    freshness: float,
    trend_score: float,
    contribs: Dict[str, float],
) -> List[str]:
    drivers: List[Tuple[float, str]] = []
    if feats["last_match_injured_out"]:
        drivers.append((9.9, "上一场因伤被换下(injuredPlayerOut=True)"))
    elif feats["post_injury_return_flag"]:
        drivers.append((5.0, "近21天有公开伤缺复出记录"))

    if role == "GK":
        drivers.append((3.0, f"门将低代谢系数(0.25×)，14天等效负荷仅{feats['eq_mins_14d']:.0f}m"))
    else:
        if feats["atl_eq"] >= 140.0 or feats["acwr"] >= 1.25:
            drivers.append((abs(contribs.get("atl_eq_scaled", 0.0)) + 2.5, f"{role}高负荷累积(ATL={feats['atl_eq']:.0f}, ACWR={feats['acwr']:.2f})"))
        if feats["eq_mins_28d"] >= 420.0:
            drivers.append((abs(contribs.get("eq_mins_28d_scaled", 0.0)) + 1.8, f"28天慢性等效负荷偏高({feats['eq_mins_28d']:.0f}m)"))
        if feats["short_rest_penalty"] > 0.15 and feats["rest_hours"] is not None:
            drivers.append((abs(contribs.get("short_rest_penalty", 0.0)) + 2.0, f"短休整间隔({feats['rest_hours']:.0f}h)"))
        if age >= 30 and feats["atl_eq"] >= 90.0:
            drivers.append((abs(contribs.get("age_x_atl", 0.0)) + 1.5, f"{age}岁恢复半衰期较长(τ={age_recovery_tau_days(age):.1f}天)"))
        if feats["kalman_level"] <= -0.18:
            drivers.append((abs(feats["kalman_level"]) * 3.0 + 2.3, f"Kalman个体运动水平低于基线({feats['kalman_level']:+.2f}σ)"))
        if feats["duel_ewma_z"] <= -0.18:
            drivers.append((abs(feats["duel_ewma_z"]) + 2.2, f"近期地面对抗/过人成功率下滑(Z={feats['duel_ewma_z']:+.2f})"))
        elif feats["duel_ewma_z"] >= 0.30:
            drivers.append((abs(feats["duel_ewma_z"]) + 0.8, f"近期对抗成功率高于个人基线(Z={feats['duel_ewma_z']:+.2f})"))
        if feats["workrate_ewma_z"] <= -0.18:
            drivers.append((abs(feats["workrate_ewma_z"]) + 2.0, f"跑动覆盖代理(回收/触球/反抢)下滑(Z={feats['workrate_ewma_z']:+.2f})"))
        elif feats["workrate_ewma_z"] >= 0.30:
            drivers.append((abs(feats["workrate_ewma_z"]) + 0.7, f"跑动覆盖活跃度充沛(Z={feats['workrate_ewma_z']:+.2f})"))
        if feats["motor_decay_ewma_z"] >= 0.25:
            drivers.append((abs(feats["motor_decay_ewma_z"]) + 1.6, f"1v1被过/被断/犯规上升(Z={feats['motor_decay_ewma_z']:+.2f})"))
        if feats["cusum_neg"] >= 0.65:
            drivers.append((feats["cusum_neg"] + 1.9, f"连续多场运动机能负向累积警报(CUSUM={feats['cusum_neg']:.2f})"))
        if feats["kalman_trend"] <= -0.08:
            drivers.append((abs(feats["kalman_trend"]) * 5.0 + 1.5, f"Kalman运动状态呈下降斜率({feats['kalman_trend']:+.2f}/场)"))

    if not drivers:
        if trend_score < 65.0:
            drivers.append((
                2.0,
                f"综合运动机能低于个人基线(趋势{trend_score:.0f}；Kalman={feats['kalman_level']:+.2f}σ, 对抗Z={feats['duel_ewma_z']:+.2f}, 跑动Z={feats['workrate_ewma_z']:+.2f})",
            ))
        else:
            drivers.append((1.0, f"生理负荷平稳(充沛度{freshness:.0f})且运动机能接近基线(趋势{trend_score:.0f})"))

    drivers.sort(key=lambda x: -x[0])
    return [d[1] for d in drivers[:3]]


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 5 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    val = spearmanr(y_true, y_pred).statistic
    return round(float(val), 4) if (val is not None and not math.isnan(val)) else 0.0


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> Optional[float]:
    if len(y_bin) < 10 or len(np.unique(y_bin)) < 2:
        return None
    return round(float(roc_auc_score(y_bin, score)), 4)


def run_walk_forward_backtest(
    panel: pd.DataFrame,
    min_train_rows: int = 250,
    n_folds: int = 8,
) -> Dict[str, Any]:
    """
    Strict chronological expanding-window walk-forward validation across outfield appearances (>=30m).
    Compares:
      B0: V2.1 raw_mins_14d (negative risk)
      B1: Position-adjusted Banister physiological freshness only
      M1: Sign-Constrained Hierarchical Bayesian Ridge
      M2: Monotone-Constrained HistGradientBoostingRegressor
      M3: Equal Blend (0.5*M1 + 0.5*M2)
    Also evaluates public injury-onset external validity (injuredPlayerOut or next-10d unavailable injury).
    """
    out_df = panel[(~panel["is_gk"]) & (panel["minutes_played"] >= 30) & (panel["n_prior_matches"] >= 2)].copy()
    out_df = out_df.sort_values(["kickoff_utc", "match_id", "player_id"]).reset_index(drop=True)
    if len(out_df) < 40:
        return {
            "available": False,
            "reason": f"有效外场样本不足 ({len(out_df)} < 40)，使用贝叶斯生理先验模式。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    # Build chronological date cutoffs so every fold tests strictly unseen future dates
    unique_dates = sorted(out_df["kickoff_utc"].dt.normalize().unique())
    if len(unique_dates) < 4:
        return {
            "available": False,
            "reason": "时间跨度不足 4 个比赛日，跳过滚动回测。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    # Determine first date with >= min_train_rows (or 40% of dates for smaller single-team DBs)
    eff_min_train = min(min_train_rows, max(int(len(out_df) * 0.35), 25))
    start_idx = 0
    for i, d in enumerate(unique_dates):
        if int((out_df["kickoff_utc"].dt.normalize() < d).sum()) >= eff_min_train:
            start_idx = i
            break
    if start_idx == 0 or start_idx >= len(unique_dates) - 1:
        start_idx = max(1, len(unique_dates) // 2)

    test_dates = unique_dates[start_idx:]
    # Group test_dates into <= n_folds contiguous chronological chunks
    chunk_size = max(1, math.ceil(len(test_dates) / max(n_folds, 1)))
    date_chunks = [test_dates[i:i + chunk_size] for i in range(0, len(test_dates), chunk_size)]

    eval_records: List[pd.DataFrame] = []
    for chunk in date_chunks:
        c_start = chunk[0]
        c_end = chunk[-1]
        tr = out_df[out_df["kickoff_utc"].dt.normalize() < c_start]
        te = out_df[
            (out_df["kickoff_utc"].dt.normalize() >= c_start)
            & (out_df["kickoff_utc"].dt.normalize() <= c_end)
        ].copy()
        if tr.empty or te.empty:
            continue

        # B0: V2.1 raw 14d mins (standardized negatively as naive readiness predictor)
        m14_std = max(float(tr["raw_mins_14d"].std()), 1.0)
        m14_mean = float(tr["raw_mins_14d"].mean())
        te["pred_B0"] = -0.35 * ((te["raw_mins_14d"] - m14_mean) / m14_std)

        # B1: Position+age Banister freshness only (linearly mapped to z-scale via train fit)
        tr_fresh = np.array([compute_physiological_freshness(row, False) for _, row in tr.iterrows()])
        te_fresh = np.array([compute_physiological_freshness(row, False) for _, row in te.iterrows()])
        f_std = max(float(tr_fresh.std()), 1.0)
        f_mean = float(tr_fresh.mean())
        te["freshness_eval"] = te_fresh
        te["pred_B1"] = 0.25 * ((te_fresh - f_mean) / f_std)

        # M1: Sign-Constrained Hierarchical Bayesian Ridge
        m1 = SignConstrainedHierarchicalRidge(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST, OUTFIELD_PRIOR_W, alpha=30.0)
        m1.fit(tr)
        p_m1 = m1.predict(te)
        te["pred_M1"] = p_m1

        # M2: Monotone-Constrained HistGBM (falls back to M1 when train < 200)
        m2 = MonotoneHistGBMReadiness(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST)
        m2.fit(tr)
        p_m2 = m2.predict(te) if m2.model is not None else p_m1
        te["pred_M2"] = p_m2
        te["pred_M3"] = 0.5 * p_m1 + 0.5 * p_m2
        eval_records.append(te)

    if not eval_records:
        return {
            "available": False,
            "reason": "回测切分后无测试样本。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    ev = pd.concat(eval_records, ignore_index=True)
    y_true = ev["y_ath"].to_numpy(dtype=float)
    y_drop = (y_true <= -0.75).astype(int)  # Bottom-tail meaningful athletic drop
    y_inj = ev["injury_onset_event"].astype(int).to_numpy()

    models_meta = [
        ("B0_V21_RawMins14d", "pred_B0"),
        ("B1_PosBanister_Only", "pred_B1"),
        ("M1_Hierarchical_Ridge", "pred_M1"),
        ("M2_Monotone_HistGBM", "pred_M2"),
        ("M3_Ridge_HistGBM_Blend", "pred_M3"),
    ]
    benchmark: Dict[str, Dict[str, Any]] = {}
    for mname, col in models_meta:
        yp = ev[col].to_numpy(dtype=float)
        mae = round(float(np.mean(np.abs(y_true - yp))), 4)
        rmse = round(float(np.sqrt(np.mean((y_true - yp) ** 2))), 4)
        ic = _safe_spearman(y_true, yp)
        drop_auc = _safe_auc(y_drop, -yp)  # lower predicted readiness => higher drop risk
        inj_auc = _safe_auc(y_inj, -yp)

        # Top-20% highest predicted risk group vs rest
        q20 = float(np.quantile(yp, 0.20))
        hi_risk = yp <= q20
        drop_rate_hi = float(y_drop[hi_risk].mean()) if hi_risk.any() else 0.0
        drop_rate_all = max(float(y_drop.mean()), 1e-6)
        drop_lift = round(drop_rate_hi / drop_rate_all, 2)

        inj_rate_hi = float(y_inj[hi_risk].mean()) if hi_risk.any() else 0.0
        inj_rate_all = float(y_inj.mean())
        inj_lift = round(inj_rate_hi / inj_rate_all, 2) if inj_rate_all > 0 else None

        benchmark[mname] = {
            "mae": mae,
            "rmse": rmse,
            "spearman_ic": ic,
            "drop_auroc": drop_auc,
            "top20_drop_lift": drop_lift,
            "injury_onset_auroc": inj_auc,
            "top20_injury_lift": inj_lift,
        }

    # Select champion among M1 / M2 / M3 by lowest out-of-sample MAE (tie-break by higher drop_auroc)
    cand_names = ["M1_Hierarchical_Ridge", "M2_Monotone_HistGBM", "M3_Ridge_HistGBM_Blend"]
    if len(out_df) < 400:
        champion = "M1_Hierarchical_Ridge"
    else:
        champion = min(
            cand_names,
            key=lambda n: (benchmark[n]["mae"], -(benchmark[n]["drop_auroc"] or 0.5)),
        )

    champ_col = dict(models_meta)[champion]
    champ_pred = ev[champ_col].to_numpy(dtype=float)
    abs_res = np.abs(y_true - champ_pred)
    q80 = round(float(np.quantile(abs_res, 0.80)), 4)

    # Also evaluate the deployed 0-100 composite readiness_score out-of-sample (strictly causal)
    comp_scores = np.array([
        _map_readiness_and_quadrant(
            y_hat=float(champ_pred[idx]),
            freshness=float(ev["freshness_eval"].iloc[idx]),
            trend_score=compute_athletic_trend_score(ev.iloc[idx], is_gk=False),
            last_inj_out=bool(ev["last_match_injured_out"].iloc[idx]),
            ci_half_sigma=q80,
        )[0]
        for idx in range(len(ev))
    ], dtype=float)
    comp_q20 = float(np.quantile(comp_scores, 0.20))
    comp_hi = comp_scores <= comp_q20
    comp_drop_lift = round(float(y_drop[comp_hi].mean()) / max(float(y_drop.mean()), 1e-6), 2) if comp_hi.any() else 0.0
    comp_inj_lift = (
        round(float(y_inj[comp_hi].mean()) / float(y_inj.mean()), 2)
        if (comp_hi.any() and float(y_inj.mean()) > 0)
        else None
    )

    return {
        "available": True,
        "oof_samples": int(len(ev)),
        "oof_folds": int(len(eval_records)),
        "drop_events_count": int(y_drop.sum()),
        "public_injury_events_count": int(y_inj.sum()),
        "champion": champion,
        "conformal_q80_sigma": q80,
        "models": benchmark,
        "composite_readiness_oof": {
            "spearman_ic": _safe_spearman(y_true, comp_scores),
            "drop_auroc": _safe_auc(y_drop, -comp_scores),
            "top20_drop_lift": comp_drop_lift,
            "injury_onset_auroc": _safe_auc(y_inj, -comp_scores),
            "top20_injury_lift": comp_inj_lift,
        },
        "oof_df": ev,  # stripped before JSON serialization
    }


def summarize_squad_readiness_for_match(ml_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Application Layer Bridge Contract.
    Aggregates individual ML readiness into:
      1) Line-level readiness (GK / DEF / MID / FWD) weighted by recent playing relevance.
      2) Strictly orthogonal, bounded individual athletic readiness deltas (no double-counting V2.1 schedule rest/travel).
      3) Strict GK exemption: goalkeeper workload NEVER penalizes outfield attack or pressing (PPDA).
      4) Deterministic rotation & 60m protection action plan + 10th manual veto gate watchlist.
    """
    if not isinstance(ml_result, dict) or not ml_result.get("available") or not ml_result.get("players"):
        return {
            "available": False,
            "reason": "Engine 2.5 不可用或无球员就绪度数据",
        }

    players: List[Dict[str, Any]] = list(ml_result["players"])

    def _player_weight(p: Dict[str, Any]) -> float:
        # Favor active rotation / core starters over 1m cameos while staying positive if recent 14d=0 (e.g. post-break)
        eq28 = float(p.get("eq_mins_28d") or 0.0)
        raw14 = float(p.get("raw_mins_14d") or 0.0)
        n_m = float(p.get("sample_matches") or 0.0)
        if p.get("tactical_role") == "GK":
            w = max(raw14 * 1.2, eq28 * 2.5, n_m * 18.0)
        else:
            w = max(eq28, raw14 * 1.5, n_m * 16.0)
        # De-emphasize ultra-brief single-appearance cameos (<15m recent and <=2 appearances)
        if raw14 < 15.0 and eq28 < 45.0 and n_m <= 2.0:
            w *= 0.25
        return max(w, 1.0)

    def _pool_stats(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not pool:
            return {
                "count": 0,
                "weighted_readiness": 75.0,
                "weighted_freshness": 80.0,
                "weighted_trend": 72.0,
                "red_weight_share": 0.0,
                "q4_weight_share": 0.0,
                "overload_excess": 0.0,
                "flagged_players": [],
            }
        ws = [_player_weight(p) for p in pool]
        w_sum = max(sum(ws), 1e-6)
        w_rd = sum(w * float(p.get("readiness_score", 75.0)) for w, p in zip(ws, pool)) / w_sum
        w_fr = sum(w * float(p.get("physiological_freshness", 80.0)) for w, p in zip(ws, pool)) / w_sum
        w_tr = sum(w * float(p.get("athletic_trend_score", 72.0)) for w, p in zip(ws, pool)) / w_sum

        red_share = sum(
            w for w, p in zip(ws, pool)
            if p.get("risk_tier") == "RED_HIGH_RISK" or bool(p.get("last_match_injured_out"))
        ) / w_sum
        q4_share = sum(
            w for w, p in zip(ws, pool)
            if p.get("quadrant") == "Q4_NON_LOAD_DECLINE"
        ) / w_sum

        # Role + age-specific chronic/acute overload excess (strictly orthogonal to V2.1 team rest_hours / travel_km)
        ov_sum = 0.0
        for w, p in zip(ws, pool):
            if p.get("tactical_role") == "GK":
                continue
            atl = float(p.get("atl_eq") or 0.0)
            eq28 = float(p.get("eq_mins_28d") or 0.0)
            age_ex = max(0.0, (float(p.get("age") or 26) - 26.0) / 10.0)
            ov_p = (
                max(0.0, (atl - 95.0) / 140.0) * (1.0 + 0.8 * age_ex)
                + max(0.0, (eq28 - 380.0) / 500.0) * 0.40
            )
            ov_sum += w * ov_p
        ov_avg = ov_sum / w_sum

        flagged = [
            f"{p['player_name']}({p['readiness_score']:.1f})"
            for p in pool
            if p.get("risk_tier") != "GREEN_READY" or p.get("quadrant") != "Q1_FRESH_STRONG"
        ][:4]
        return {
            "count": len(pool),
            "weighted_readiness": round(w_rd, 1),
            "weighted_freshness": round(w_fr, 1),
            "weighted_trend": round(w_tr, 1),
            "red_weight_share": round(red_share, 4),
            "q4_weight_share": round(q4_share, 4),
            "overload_excess": round(ov_avg, 4),
            "flagged_players": flagged,
        }

    # Partition by position line (strictly separating GK from outfield)
    line_pools: Dict[str, List[Dict[str, Any]]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in players:
        if p.get("tactical_role") == "GK" or str(p.get("position_line", "")).upper() == "GK":
            line_pools["GK"].append(p)
        else:
            ln = str(p.get("position_line", "MID")).upper()
            if ln not in ("DEF", "MID", "FWD"):
                ln = "MID"
            line_pools[ln].append(p)

    line_readiness = {ln: _pool_stats(line_pools[ln]) for ln in ("GK", "DEF", "MID", "FWD")}

    outfield_all = line_pools["DEF"] + line_pools["MID"] + line_pools["FWD"]
    outfield_stats = _pool_stats(outfield_all)

    # Functional tactical pools (ALL strictly excluding GK!)
    attack_pool = line_pools["MID"] + line_pools["FWD"]
    defense_pool = line_pools["DEF"] + line_pools["MID"]
    press_pool = [
        p for p in outfield_all
        if p.get("position_line") in ("MID", "FWD") or p.get("tactical_role") in ("WB_FB", "CM_DM", "AM_W")
    ] or outfield_all

    att_st = _pool_stats(attack_pool or outfield_all)
    def_st = _pool_stats(defense_pool or outfield_all)
    prs_st = _pool_stats(press_pool)
    gk_st = line_readiness["GK"]

    def _orthogonal_delta(st: Dict[str, Any], lo: float, hi: float) -> float:
        # 1) Individual athletic fluctuation trend deviation around neutral 72.0 (Kalman + ground duels + workrate + CUSUM)
        trend_term = _clamp((st["weighted_trend"] - 72.0) / 300.0, -0.05, 0.025)
        # 2) Core RED / last-match injury-sub availability shock
        red_term = _clamp(-0.18 * st["red_weight_share"], -0.06, 0.0)
        # 3) Role- & age-adjusted outfield acute/chronic overload excess beyond normal schedule
        overload_term = _clamp(-0.025 * st["overload_excess"], -0.03, 0.0)
        return round(_clamp(trend_term + red_term + overload_term, lo, hi), 4)

    ml_attack_delta = _orthogonal_delta(att_st, -0.08, 0.03)
    ml_defense_delta = _orthogonal_delta(def_st, -0.08, 0.03)
    ml_press_delta = _orthogonal_delta(prs_st, -0.10, 0.04)

    # GK delta applies ONLY to GK shot-stopping axis when GK itself suffers trend collapse or injury-out
    gk_players = line_pools["GK"]
    gk_injured = any(bool(p.get("last_match_injured_out")) for p in gk_players)
    if gk_injured:
        ml_gk_delta = -0.10
    elif gk_st["count"] > 0 and gk_st["weighted_trend"] < 65.0:
        ml_gk_delta = round(_clamp((gk_st["weighted_trend"] - 65.0) / 250.0, -0.06, 0.0), 4)
    else:
        ml_gk_delta = 0.0

    # Build deterministic rotation & protection plan
    rest_red = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "quadrant": p["quadrant"],
            "reason": p["top_drivers"][0] if p.get("top_drivers") else p["recommended_minutes_cap"],
            "action": p["recommended_minutes_cap"],
        }
        for p in players
        if p.get("risk_tier") == "RED_HIGH_RISK" or p.get("quadrant") == "Q3_FATIGUE_COLLAPSE"
    ]
    cap_60m_q2 = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "freshness": p["physiological_freshness"],
            "atl_eq": p["atl_eq"],
            "action": p["recommended_minutes_cap"],
        }
        for p in players
        if p.get("quadrant") == "Q2_OVERLOAD_RISK"
    ]
    gate10_q4 = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "trend_score": p["athletic_trend_score"],
            "reason": p["top_drivers"][0] if p.get("top_drivers") else "低负荷机能下滑",
        }
        for p in players
        if p.get("quadrant") == "Q4_NON_LOAD_DECLINE"
    ]
    gk_exempt = [
        {
            "player_name": p["player_name"],
            "raw_mins_14d": p["raw_mins_14d"],
            "eq_mins_14d": p["eq_mins_14d"],
            "freshness": p["physiological_freshness"],
            "readiness": p["readiness_score"],
        }
        for p in gk_players
        if p.get("risk_tier") == "GREEN_READY" and int(p.get("raw_mins_14d") or 0) >= 90
    ]

    # Transparent human-readable attribution reasons for match preview/review
    ml_reasons: List[str] = []
    if rest_red:
        names = "/".join(f"{x['player_name']}({x['readiness']:.1f})" for x in rest_red[:3])
        ml_reasons.append(f"引擎2.5红危/伤退核心({names})")
    if cap_60m_q2:
        names = "/".join(f"{x['player_name']}(充沛{x['freshness']:.0f})" for x in cap_60m_q2[:3])
        ml_reasons.append(f"引擎2.5 Q2负荷过载({names})")
    if gate10_q4:
        names = "/".join(f"{x['player_name']}(趋势{x['trend_score']:.0f})" for x in gate10_q4[:3])
        ml_reasons.append(f"引擎2.5 Q4非赛程滑坡({names})")
    if not ml_reasons:
        if outfield_stats["weighted_trend"] >= 75.0:
            ml_reasons.append(f"引擎2.5外场核心机能充沛(趋势{outfield_stats['weighted_trend']:.1f})")
        else:
            ml_reasons.append(f"引擎2.5外场个体状态平稳(核心就绪{outfield_stats['weighted_readiness']:.1f})")
    if gk_exempt:
        g0 = gk_exempt[0]
        ml_reasons.append(f"门将低代谢豁免({g0['player_name']} 14d={g0['raw_mins_14d']}m→等效{g0['eq_mins_14d']:.0f}m，不拖累外场)")

    return {
        "available": True,
        "core_outfield_readiness": outfield_stats["weighted_readiness"],
        "core_outfield_freshness": outfield_stats["weighted_freshness"],
        "core_outfield_trend": outfield_stats["weighted_trend"],
        "gk_readiness": gk_st["weighted_readiness"],
        "line_readiness": line_readiness,
        "orthogonal_deltas": {
            "ml_attack_delta": ml_attack_delta,
            "ml_defense_delta": ml_defense_delta,
            "ml_press_delta": ml_press_delta,
            "ml_gk_delta": ml_gk_delta,
            "ml_net_delta": round(0.5 * (ml_attack_delta + ml_defense_delta), 4),
        },
        "ml_reasons": ml_reasons,
        "rotation_plan": {
            "rest_or_medical_red": rest_red,
            "sub_cap_60m_q2": cap_60m_q2,
            "manual_gate_10_q4": gate10_q4,
            "gk_low_drain_exempt": gk_exempt,
        },
        "manual_gate_10_triggers": [p["player_name"] for p in players if p.get("triggers_manual_gate_10")],
    }


def run_engine2_ml_readiness(
    conn,
    cfg: Dict[str, Any],
    corpus_conn=None,
    ref_utc: Optional[datetime] = None,
    include_backtest: bool = True,
    target_ko_override: Optional[datetime] = None,
    champion_override: Optional[str] = None,
    precomputed_corpus_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Engine 2.5 — Public-Data Individual Fatigue & Athletic Readiness ML Engine.
    - Trains on multi-team public FotMob corpus (corpus_conn) if available, else gracefully trains on conn.
    - Predicts strictly causal next-match readiness for every player on cfg['fotmob_team_id'].
    - Never touches V2.1 Engine 1 / Engine 2 math; never ingests 10th manual gate signals.
    """
    tid = int(cfg["fotmob_team_id"])
    now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)

    # Resolve target inference time (explicit override > upcoming fixture > ref_utc)
    target_ko = target_ko_override.replace(tzinfo=None) if target_ko_override is not None else now_utc
    next_opp = "Next Match"
    if target_ko_override is None:
        df_up = conn.execute("SELECT * FROM meta_upcoming_fixture WHERE team_id = ?", [tid]).df()
        if not df_up.empty:
            raw_nko = df_up.iloc[0]["next_kickoff_utc"]
            if pd.notna(raw_nko):
                nko = raw_nko.to_pydatetime()
                if nko > now_utc - timedelta(hours=12):
                    target_ko = nko
                    next_opp = str(df_up.iloc[0]["next_opponent_name"] or next_opp)

    # 1. Build target team's causal panel & latest state (strictly <= now_utc)
    team_panel, team_pstate = build_causal_feature_panel(conn, cfg, cutoff_utc=now_utc)
    if team_panel.empty:
        return {"available": False, "reason": "暂无足够完赛出场记录以运行 ML 体能引擎。"}

    # 2. Choose training corpus: prefer full multi-team public corpus if populated, else team_panel
    train_source = "single_team_fallback"
    train_panel = team_panel
    if precomputed_corpus_panel is not None and not precomputed_corpus_panel.empty:
        c_panel = precomputed_corpus_panel[precomputed_corpus_panel["kickoff_utc"] <= now_utc].copy()
        if len(c_panel) > len(team_panel):
            train_panel = c_panel
            train_source = f"public_league_corpus ({int(c_panel['match_id'].nunique())} matches, {int(c_panel['team_id'].nunique())} teams)"
    elif corpus_conn is not None:
        c_panel, _ = build_causal_feature_panel(corpus_conn, cfg, cutoff_utc=now_utc)
        if len(c_panel) > len(team_panel):
            train_panel = c_panel
            train_source = f"public_league_corpus ({int(c_panel['match_id'].nunique())} matches, {int(c_panel['team_id'].nunique())} teams)"

    # 3. Walk-forward validation & conformal quantile calibration
    bt_raw = run_walk_forward_backtest(train_panel) if include_backtest else {
        "available": False,
        "champion": champion_override or ("M3_Ridge_HistGBM_Blend" if len(train_panel[~train_panel["is_gk"]]) >= 400 else "M1_Hierarchical_Ridge"),
        "conformal_q80_sigma": 0.55 if len(train_panel) >= 400 else 0.90,
    }
    champion = str(champion_override or bt_raw.get("champion", "M1_Hierarchical_Ridge"))
    q80_sigma = float(bt_raw.get("conformal_q80_sigma", 0.90))
    bt_clean = {k: v for k, v in bt_raw.items() if k != "oof_df"}

    # 4. Fit final models on all historical training observations (<= now_utc)
    out_train = train_panel[~train_panel["is_gk"]].copy()
    gk_train = train_panel[train_panel["is_gk"]].copy()

    m1_out = SignConstrainedHierarchicalRidge(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST, OUTFIELD_PRIOR_W, alpha=30.0).fit(out_train)
    m2_out = MonotoneHistGBMReadiness(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST).fit(out_train)
    m_gk = SignConstrainedHierarchicalRidge(GK_FEATURES, GK_MONOTONE_CST, GK_PRIOR_W, alpha=20.0).fit(gk_train)

    # 5. Load team's public injury unavailable dates for inference
    _, df_unavail_team, _ = _load_panel_from_db(conn)
    inj_dates_by_pid: Dict[int, List[datetime]] = {}
    if not df_unavail_team.empty:
        df_unavail_team["kickoff_dt"] = pd.to_datetime(df_unavail_team["kickoff_utc"]).dt.tz_localize(None)
        sub_u = df_unavail_team[
            (df_unavail_team["kickoff_dt"] <= now_utc)
            & (df_unavail_team["unavail_type"].astype(str).str.lower() == "injury")
        ]
        for _, ur in sub_u.iterrows():
            inj_dates_by_pid.setdefault(int(ur["player_id"]), []).append(ur["kickoff_dt"].to_pydatetime())

    home_lat = float(cfg.get("home_stadium", {}).get("lat", 45.4781))
    home_lon = float(cfg.get("home_stadium", {}).get("lon", 9.1240))
    coords = cfg.get("stadium_coords", {})

    # 6. Infer next-match readiness for every player who played for target team
    players_out: List[Dict[str, Any]] = []
    for pid, st in team_pstate.items():
        if int(st["team_id"]) != tid or int(st["n_matches"]) == 0:
            continue
        role = str(st["last_role"])
        is_gk = (role == "GK")
        eff_age = int(st["age"]) if int(st["age"]) > 0 else 26
        tau_a = age_recovery_tau_days(eff_age)

        feats = _compute_pre_match_features_from_state(
            st=st,
            target_ko=target_ko,
            target_role=role,
            eff_age=eff_age,
            tau_a=tau_a,
            injury_dates=inj_dates_by_pid.get(pid, []),
            home_lat=home_lat,
            home_lon=home_lon,
            coords=coords,
        )
        row_df = pd.DataFrame([{"player_id": pid, **feats}])

        if is_gk:
            y_hat = float(m_gk.predict(row_df)[0])
            contribs = m_gk.explain_row(row_df)
        else:
            p1 = float(m1_out.predict(row_df)[0])
            p2 = float(m2_out.predict(row_df)[0]) if m2_out.model is not None else p1
            if champion == "M2_Monotone_HistGBM" and m2_out.model is not None:
                y_hat = p2
            elif champion == "M3_Ridge_HistGBM_Blend" and m2_out.model is not None:
                y_hat = 0.5 * p1 + 0.5 * p2
            else:
                y_hat = p1
            contribs = m1_out.explain_row(row_df)

        freshness = compute_physiological_freshness(feats, is_gk=is_gk)
        trend_score = compute_athletic_trend_score(feats, is_gk=is_gk)

        # Widen conformal CI for small-sample players or post-FIFA-break uncertainty
        sample_inflate = math.sqrt(1.0 + 3.0 / max(float(st["n_matches"]), 1.0))
        break_inflate = math.sqrt(max(float(feats["kalman_var"]) / 0.5, 1.0))
        ci_half_sigma = min(q80_sigma * sample_inflate * min(break_inflate, 1.35), 1.8)

        readiness, ci_lo, ci_hi, tier, quad, cap = _map_readiness_and_quadrant(
            y_hat=y_hat,
            freshness=freshness,
            trend_score=trend_score,
            last_inj_out=bool(feats["last_match_injured_out"]),
            ci_half_sigma=ci_half_sigma,
        )
        drivers = _build_top_drivers(feats, role, eff_age, freshness, trend_score, contribs)

        players_out.append({
            "player_id": pid,
            "player_name": st["player_name"],
            "position_line": st["position_line"],
            "tactical_role": role,
            "role_metabolic_weight": ROLE_METABOLIC_WEIGHT.get(role, 1.0),
            "age": eff_age,
            "recovery_tau_days": round(tau_a, 1),
            "sample_matches": int(st["n_matches"]),
            "raw_mins_14d": feats["raw_mins_14d"],
            "eq_mins_14d": feats["eq_mins_14d"],
            "eq_mins_28d": feats["eq_mins_28d"],
            "atl_eq": feats["atl_eq"],
            "ctl_eq": feats["ctl_eq"],
            "acwr": feats["acwr"],
            "rest_hours": feats["rest_hours"],
            "physiological_freshness": freshness,
            "athletic_trend_score": trend_score,
            "predicted_athletic_delta_sigma": round(y_hat, 3),
            "readiness_score": readiness,
            "readiness_ci80": [ci_lo, ci_hi],
            "risk_tier": tier,
            "quadrant": quad,
            "recommended_minutes_cap": cap,
            "kalman_level": feats["kalman_level"],
            "kalman_trend": feats["kalman_trend"],
            "cusum_neg": feats["cusum_neg"],
            "duel_ewma_z": feats["duel_ewma_z"],
            "workrate_ewma_z": feats["workrate_ewma_z"],
            "motor_decay_ewma_z": feats["motor_decay_ewma_z"],
            "personal_short_rest_gap": feats["personal_short_rest_gap"],
            "last_match_injured_out": feats["last_match_injured_out"],
            "post_injury_return_flag": feats["post_injury_return_flag"],
            "triggers_manual_gate_10": bool(quad == "Q4_NON_LOAD_DECLINE" or feats["last_match_injured_out"]),
            "top_drivers": drivers,
        })

    # Sort ascending by readiness_score so highest-risk players appear at the top for the coach
    players_out.sort(key=lambda x: (x["readiness_score"], -x["eq_mins_28d"]))

    quad_counts = {
        q: sum(1 for p in players_out if p["quadrant"] == q)
        for q in ("Q1_FRESH_STRONG", "Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")
    }
    tier_counts = {
        t: sum(1 for p in players_out if p["risk_tier"] == t)
        for t in ("RED_HIGH_RISK", "AMBER_WATCH", "GREEN_READY")
    }

    result: Dict[str, Any] = {
        "available": True,
        "model_version": "2.5-ml-readiness-public",
        "as_of_utc": now_utc.isoformat(),
        "target_kickoff_utc": target_ko.isoformat(),
        "target_opponent": next_opp,
        "train_source": train_source,
        "train_outfield_rows": int(len(out_train[out_train["minutes_played"] >= 30])),
        "train_gk_rows": int(len(gk_train[gk_train["minutes_played"] >= 30])),
        "champion_model": champion,
        "conformal_q80_sigma": q80_sigma,
        "outfield_ridge_weights": {
            name: round(float(m1_out.coef_[i]), 4) for i, name in enumerate(OUTFIELD_FEATURES)
        },
        "summary_counts": {
            "total_players": len(players_out),
            "tiers": tier_counts,
            "quadrants": quad_counts,
            "manual_gate_10_triggers": [p["player_name"] for p in players_out if p["triggers_manual_gate_10"]],
        },
        "walk_forward_backtest": bt_clean,
        "players": players_out,
    }
    result["squad_readiness_bridge"] = summarize_squad_readiness_for_match(result)
    return result


def replay_team_player_trajectories(
    conn,
    cfg: Dict[str, Any],
    player_names: List[str],
    corpus_conn=None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Chronological pre-match replay for selected players (e.g. Rabiot, Gonçalo Ramos, Maignan, Modrić)
    using strictly causal pre-match features at every fixture, for transparent validation & reporting.
    """
    tid = int(cfg["fotmob_team_id"])
    team_panel, _ = build_causal_feature_panel(conn, cfg)
    if team_panel.empty:
        return {}
    train_panel = team_panel
    if corpus_conn is not None:
        cp, _ = build_causal_feature_panel(corpus_conn, cfg)
        if len(cp) > len(team_panel):
            train_panel = cp

    out_tr = train_panel[~train_panel["is_gk"]]
    gk_tr = train_panel[train_panel["is_gk"]]

    # Evaluate each fixture strictly causally by fitting on dates < fixture kickoff
    target_rows = team_panel[
        (team_panel["team_id"] == tid) & (team_panel["player_name"].isin(player_names))
    ].sort_values("kickoff_utc")

    replays: Dict[str, List[Dict[str, Any]]] = {n: [] for n in player_names}
    for ko_ts, grp in target_rows.groupby("kickoff_utc", sort=True):
        tr_o = out_tr[out_tr["kickoff_utc"] < ko_ts]
        tr_g = gk_tr[gk_tr["kickoff_utc"] < ko_ts]
        m_o = SignConstrainedHierarchicalRidge(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST, OUTFIELD_PRIOR_W, alpha=30.0).fit(tr_o)
        m2_o = MonotoneHistGBMReadiness(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST).fit(tr_o)
        m_g = SignConstrainedHierarchicalRidge(GK_FEATURES, GK_MONOTONE_CST, GK_PRIOR_W, alpha=20.0).fit(tr_g)

        for _, row in grp.iterrows():
            r = row.to_dict()
            is_gk = bool(r["is_gk"])
            rdf = pd.DataFrame([r])
            if is_gk:
                y_hat = float(m_g.predict(rdf)[0])
            else:
                p1 = float(m_o.predict(rdf)[0])
                y_hat = 0.5 * p1 + 0.5 * float(m2_o.predict(rdf)[0]) if m2_o.model is not None else p1
            fresh = compute_physiological_freshness(r, is_gk=is_gk)
            trend = compute_athletic_trend_score(r, is_gk=is_gk)
            readiness, ci_lo, ci_hi, tier, quad, _ = _map_readiness_and_quadrant(
                y_hat=y_hat,
                freshness=fresh,
                trend_score=trend,
                last_inj_out=bool(r["last_match_injured_out"]),
                ci_half_sigma=0.85,
            )
            replays[str(r["player_name"])].append({
                "date": str(r["kickoff_utc"])[:10],
                "opponent": str(r["opponent_name"]),
                "role": str(r["tactical_role"]),
                "mins": int(r["minutes_played"]),
                "raw_mins_14d": int(r["raw_mins_14d"]),
                "eq_mins_14d": float(r["eq_mins_14d"]),
                "atl_eq": float(r["atl_eq"]),
                "acwr": float(r["acwr"]),
                "freshness": fresh,
                "trend_score": trend,
                "pre_match_readiness": readiness,
                "risk_tier": tier,
                "quadrant": quad,
                "observed_y_ath": float(r["y_ath"]),
                "injured_sub_out_in_match": bool(r["injured_sub_out"]),
            })
    return replays


def build_causal_match_physical_audit(
    conn,
    cfg: Dict[str, Any],
    target_match_id: Optional[int] = None,
    corpus_conn=None,
    precomputed_corpus_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Post-Match Review Audit Contract (strictly zero future leakage).
    For a completed match_id:
      1) Reconstructs strictly pre-match (kickoff - 1s) Engine 2.5 squad readiness & orthogonal multipliers.
      2) Captures in-match physical load (eq_load), observed athletic delta (y_ath), and injuredPlayerOut events.
      3) Computes post-match updated readiness & quadrant migration for every player who appeared.
    """
    tid = int(cfg["fotmob_team_id"])
    df_m = conn.execute(
        "SELECT match_id, kickoff_utc, opponent_name, competition FROM fact_matches_all_comps "
        "WHERE team_id = ? ORDER BY kickoff_utc ASC",
        [tid],
    ).df()
    if df_m.empty:
        return {"available": False, "reason": "暂无完赛记录，无法生成单场体能审计。"}

    if target_match_id is not None:
        sel = df_m[df_m["match_id"] == int(target_match_id)]
        if sel.empty:
            return {"available": False, "reason": f"未找到 match_id={target_match_id}"}
        mrow = sel.iloc[0]
    else:
        mrow = df_m.iloc[-1]

    mid = int(mrow["match_id"])
    m_ko = mrow["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
    is_latest_match = (mid == int(df_m.iloc[-1]["match_id"]))

    # Build/reuse causal corpus panel strictly up to m_ko + 3h (zero future leakage beyond this match)
    corpus_slice = precomputed_corpus_panel
    if corpus_slice is None and corpus_conn is not None:
        corpus_slice, _ = build_causal_feature_panel(
            corpus_conn, cfg, cutoff_utc=m_ko + timedelta(hours=3)
        )

    # 1) Strictly PRE-MATCH snapshot (cutoff = m_ko - 1 second -> zero leakage from match `mid` or after)
    pre_ml = run_engine2_ml_readiness(
        conn=conn,
        cfg=cfg,
        corpus_conn=None if corpus_slice is not None else corpus_conn,
        ref_utc=m_ko - timedelta(seconds=1),
        include_backtest=False,
        target_ko_override=m_ko,
        precomputed_corpus_panel=corpus_slice,
    )
    pre_bridge = pre_ml.get("squad_readiness_bridge", {"available": False}) if pre_ml.get("available") else {"available": False}
    pre_by_pid = {int(p["player_id"]): p for p in pre_ml.get("players", [])} if pre_ml.get("available") else {}

    # 2) Post-match target horizon: use next upcoming kickoff if reviewing latest match, else standard +96h turnaround
    post_target_ko = m_ko + timedelta(days=4)
    if is_latest_match:
        df_up = conn.execute("SELECT next_kickoff_utc FROM meta_upcoming_fixture WHERE team_id = ?", [tid]).df()
        if not df_up.empty and pd.notna(df_up.iloc[0]["next_kickoff_utc"]):
            nko = df_up.iloc[0]["next_kickoff_utc"].to_pydatetime().replace(tzinfo=None)
            if nko > m_ko:
                post_target_ko = nko

    post_ml = run_engine2_ml_readiness(
        conn=conn,
        cfg=cfg,
        corpus_conn=None if corpus_slice is not None else corpus_conn,
        ref_utc=m_ko + timedelta(hours=3),
        include_backtest=False,
        target_ko_override=post_target_ko,
        precomputed_corpus_panel=corpus_slice,
    )
    post_bridge = post_ml.get("squad_readiness_bridge", {"available": False}) if post_ml.get("available") else {"available": False}
    post_by_pid = {int(p["player_id"]): p for p in post_ml.get("players", [])} if post_ml.get("available") else {}

    # 3) Extract exact in-match observed physical load & athletic performance strictly from panel <= m_ko + 3h
    team_panel, _ = build_causal_feature_panel(conn, cfg, cutoff_utc=m_ko + timedelta(hours=3))
    m_rows = team_panel[(team_panel["team_id"] == tid) & (team_panel["match_id"] == mid)].copy()

    quad_rank = {
        "Q1_FRESH_STRONG": 4,
        "Q2_OVERLOAD_RISK": 3,
        "Q4_NON_LOAD_DECLINE": 2,
        "Q3_FATIGUE_COLLAPSE": 1,
    }

    audit_rows: List[Dict[str, Any]] = []
    for _, r in m_rows.iterrows():
        pid = int(r["player_id"])
        pre_p = pre_by_pid.get(pid)
        post_p = post_by_pid.get(pid)
        pre_rd = float(pre_p["readiness_score"]) if pre_p else None
        pre_q = str(pre_p["quadrant"]) if pre_p else "NEW_SAMPLE"
        post_rd = float(post_p["readiness_score"]) if post_p else None
        post_q = str(post_p["quadrant"]) if post_p else "UNKNOWN"
        delta_rd = round(post_rd - pre_rd, 1) if (pre_rd is not None and post_rd is not None) else None

        if pre_p is None:
            shift = f"首样本 → {post_q}"
            downgraded = False
        elif pre_q == post_q:
            shift = f"维持 {post_q}"
            downgraded = False
        else:
            shift = f"{pre_q} → {post_q}"
            downgraded = quad_rank.get(post_q, 2) < quad_rank.get(pre_q, 2)

        audit_rows.append({
            "player_id": pid,
            "player_name": str(r["player_name"]),
            "position_line": str(r["position_line"]),
            "tactical_role": str(r["tactical_role"]),
            "age": int(r["age"]),
            "minutes_played": int(r["minutes_played"]),
            "eq_load_this_match": round(float(r["eq_load_this_match"]), 1),
            "observed_y_ath": round(float(r["y_ath"]), 2),
            "injured_sub_out": bool(r["injured_sub_out"]),
            "pre_readiness": pre_rd,
            "pre_freshness": float(pre_p["physiological_freshness"]) if pre_p else None,
            "pre_trend": float(pre_p["athletic_trend_score"]) if pre_p else None,
            "pre_quadrant": pre_q,
            "post_readiness": post_rd,
            "post_freshness": float(post_p["physiological_freshness"]) if post_p else None,
            "post_trend": float(post_p["athletic_trend_score"]) if post_p else None,
            "post_quadrant": post_q,
            "post_risk_tier": str(post_p["risk_tier"]) if post_p else "GREEN_READY",
            "delta_readiness": delta_rd,
            "quadrant_shift": shift,
            "quadrant_downgraded": downgraded,
            "triggers_manual_gate_10": bool(post_p["triggers_manual_gate_10"]) if post_p else bool(r["injured_sub_out"]),
        })

    # Prioritize injured_sub_out, then sharpest readiness drop, then lowest post_readiness
    audit_rows.sort(
        key=lambda x: (
            0 if x["injured_sub_out"] else 1,
            x["delta_readiness"] if x["delta_readiness"] is not None else 0.0,
            x["post_readiness"] if x["post_readiness"] is not None else 99.0,
        )
    )

    outfield_y = [x["observed_y_ath"] for x in audit_rows if x["tactical_role"] != "GK" and x["minutes_played"] >= 30]
    return {
        "available": True,
        "match_id": mid,
        "kickoff_utc": m_ko.isoformat(),
        "opponent": str(mrow["opponent_name"]),
        "pre_match_squad_bridge": pre_bridge,
        "post_match_squad_bridge": post_bridge,
        "summary": {
            "players_appeared": len(audit_rows),
            "injured_sub_outs": [x["player_name"] for x in audit_rows if x["injured_sub_out"]],
            "quadrant_downgrades": [x["player_name"] for x in audit_rows if x["quadrant_downgraded"]],
            "avg_outfield_y_ath_30m": round(float(np.mean(outfield_y)), 3) if outfield_y else 0.0,
            "manual_gate_10_triggers": [x["player_name"] for x in audit_rows if x["triggers_manual_gate_10"]],
        },
        "player_audit_rows": audit_rows,
    }

