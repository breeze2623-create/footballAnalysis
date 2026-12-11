from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.common.logging_setup import get_logger
from src.common.math_utils import clamp as _clamp, haversine_km as _haversine_km
from src.engine.ml_readiness.constants import ROLE_CTL_FLOOR, ROLE_METRIC_PRIORS
from src.engine.ml_readiness.physiology import (
    age_recovery_tau_days,
    compute_match_equivalent_load,
    resolve_tactical_role,
)
from src.storage.cache_store import FeatureCacheStore
from src.storage.repositories import StorageFacade

logger = get_logger("engine.ml_readiness.causal_panel")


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
        touches = float(row.get("passes_total") or 0.0) + float(row.get("dribbles_att") or 0.0) + duels_tot
    box_t = float(row.get("touches_opp_box") or 0.0)
    drb_att = float(row.get("dribbles_att") or 0.0)
    fd = float(row.get("fouls_drawn") or 0.0)

    w_terms = [
        (0.26, z(rec / p90, "rec_p90")) if rec > 0 else (0.10, z(def_raw / p90, "def_p90")),
        (0.24, z(def_raw / p90, "def_p90")),
        (0.18, z(touches / p90, "tch_p90")),
        (0.18, z(duels_tot / p90, "duel_vol_p90")),
        (0.14, z((drb_att + fd) / p90, "att_act_p90")),
    ]
    if role in ("ST", "AM_W", "WB_FB"):
        w_terms.append((0.18, z(box_t / p90, "box_p90")))
    elif role == "CM_DM" and "prog_p90" in pri:
        _pf3_v = row.get("passes_final3rd")
        _lbp_v = row.get("line_breaking_passes")
        _pf3 = 0.0 if (_pf3_v is None or pd.isna(_pf3_v)) else float(_pf3_v)
        _lbp = 0.0 if (_lbp_v is None or pd.isna(_lbp_v)) else float(_lbp_v)
        prog_tot = _pf3 + _lbp
        if prog_tot > 0.0:
            w_terms.append((0.12, z(prog_tot / p90, "prog_p90")))
    w_sum_wt = sum(wt for wt, _ in w_terms)
    workrate_z = sum(wt * v for wt, v in w_terms) / max(w_sum_wt, 1e-6)

    ae_w = float(row.get("aerials_won") or 0.0)
    ae_t = float(row.get("aerials_total") or 0.0)
    gd_w = max(duels_won - ae_w, 0.0)
    gd_t = max(duels_tot - ae_t, 0.0)
    if gd_t <= 0.0 and duels_tot > 0.0:
        gd_w, gd_t = duels_won, duels_tot

    # Stronger prior shrinkage when duel volume is tiny (<=4 duels) to suppress single-match noise
    gd_k = 8.0 if gd_t <= 4.0 else 4.0
    ae_k = 6.0 if ae_t <= 4.0 else 3.0
    ground_pct = (gd_w + gd_k * prior_duel_rate) / (gd_t + gd_k)
    aerial_pct = (ae_w + ae_k * prior_aerial_rate) / (ae_t + ae_k)
    drb_s = float(row.get("dribbles_succ") or 0.0)
    drb_pct = (drb_s + 2.0 * prior_drb_rate) / (drb_att + 2.0)

    duel_exec_z = 0.55 * z(ground_pct, "duel_pct") + 0.25 * z(drb_pct, "drb_pct") + 0.20 * z(aerial_pct, "aerial_pct")

    dp_p90 = float(row.get("dribbled_past") or 0.0) / p90
    lost_p90 = float(row.get("possession_lost") or 0.0) / p90
    fc_p90 = float(row.get("fouls_committed") or 0.0) / p90
    motor_decay_z = 0.40 * z(dp_p90, "dp_p90") + 0.35 * z(lost_p90, "lost_p90") + 0.25 * z(fc_p90, "fc_p90")

    a_raw = 0.40 * workrate_z + 0.42 * duel_exec_z - 0.18 * motor_decay_z
    return float(a_raw), float(workrate_z), float(duel_exec_z), float(motor_decay_z)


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

    ctl_eq = ctl_sum * (tau_a / 28.0)
    ctl_floor = ROLE_CTL_FLOOR.get(target_role, 50.0)
    acwr = _clamp(atl_eq / max(ctl_eq, ctl_floor), 0.0, 2.5)

    rest_hours: Optional[float] = None
    if st["last_ko"] is not None:
        rest_hours = round(max((target_ko - st["last_ko"]).total_seconds() / 3600.0, 0.0), 1)
    raw_srp = _clamp((96.0 - rest_hours) / 96.0, 0.0, 1.0) if (rest_hours is not None and rest_hours < 96.0) else 0.0
    if raw_srp > 0.0 and st.get("load_hist"):
        last_eq_load = float(st["load_hist"][-1].get("eq_load", 60.0))
        load_scale = _clamp(last_eq_load / 60.0, 0.0, 1.0)
        short_rest_penalty = raw_srp * load_scale
    else:
        short_rest_penalty = raw_srp

    k_lvl, k_trd, k_var = _kalman_predict_state(st, target_ko)
    delta_d = (target_ko - st["last_ko"]).total_seconds() / 86400.0 if st["last_ko"] is not None else 7.0
    cusum_now = st["cusum_neg"] * math.exp(-max(delta_d, 0.0) / 21.0)

    prior_inj_21d = any(0.1 <= (target_ko - d).total_seconds() / 86400.0 <= 21.0 for d in injury_dates)
    prior_inj_90d = sum(1 for d in injury_dates if 0.1 <= (target_ko - d).total_seconds() / 86400.0 <= 90.0)
    last_inj_out = bool(st["last_injured_out"]) and (delta_d <= 14.0)
    injury_return_risk = 1.0 if last_inj_out else (0.5 if prior_inj_21d else 0.0)

    age_excess = max(0.0, (float(eff_age) - 26.0) / 10.0)
    atl_scaled = atl_eq / 100.0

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


_POS_TOKEN_TO_ROLE: Dict[str, str] = {
    "GK": "GK",
    "CB": "CB",
    "LB": "WB_FB",
    "RB": "WB_FB",
    "LWB": "WB_FB",
    "RWB": "WB_FB",
    "WB": "WB_FB",
    "FB": "WB_FB",
    "CDM": "CM_DM",
    "DM": "CM_DM",
    "CM": "CM_DM",
    "CAM": "AM_W",
    "AM": "AM_W",
    "LM": "AM_W",
    "RM": "AM_W",
    "LW": "AM_W",
    "RW": "AM_W",
    "W": "AM_W",
    "ST": "ST",
    "CF": "ST",
    "SS": "ST",
    "FW": "ST",
}


def _canonical_role_from_master(master_rec: Optional[Dict[str, Any]]) -> str:
    """Derive a player's primary physiological/tactical role from dim_players_master.position_ids_desc."""
    if not isinstance(master_rec, dict):
        return ""
    desc = str(master_rec.get("position_ids_desc") or "").strip().upper()
    if desc:
        primary_tok = desc.split(",")[0].strip().split("/")[0].strip()
        if primary_tok in _POS_TOKEN_TO_ROLE:
            return _POS_TOKEN_TO_ROLE[primary_tok]
    return ""


def _compute_causal_panel_from_tables(
    df_all: pd.DataFrame,
    df_unavail: pd.DataFrame,
    df_opp: pd.DataFrame,
    cfg: Dict[str, Any],
    cutoff_utc: Optional[datetime] = None,
    teams_master: Optional[Dict[int, Dict[str, Any]]] = None,
    player_masters: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]:
    if df_all.empty:
        return pd.DataFrame(), {}, pd.DataFrame()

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
        return pd.DataFrame(), {}, df_unavail

    p_for = float(cfg.get("league_prior_npxg", 1.32))
    p_ag = float(cfg.get("league_prior_npxga", 1.32))
    k_opp = float(cfg.get("bayesian_k", 5.0))
    # Strictly causal rolling opponent baseline accumulators: team_id -> [sum_xgf, sum_xga, n_matches]
    # Updated ONLY AFTER processing each kickoff_dt batch so ZERO future/same-match opponent stats leak.
    rolling_opp_stats: Dict[int, List[float]] = {}
    seen_team_match_for_opp: set[Tuple[int, int]] = set()

    injury_dates_by_pid: Dict[int, List[datetime]] = {}
    if not df_unavail.empty:
        inj_u = df_unavail[df_unavail["unavail_type"].astype(str).str.lower() == "injury"]
        for _, ur in inj_u.iterrows():
            pid_u = int(ur["player_id"])
            injury_dates_by_pid.setdefault(pid_u, []).append(ur["kickoff_dt"].to_pydatetime())
    for pid_u in injury_dates_by_pid:
        injury_dates_by_pid[pid_u].sort()

    home_lat = float(cfg.get("home_stadium", {}).get("lat", 45.4781))
    home_lon = float(cfg.get("home_stadium", {}).get("lon", 9.1240))
    coords = dict(cfg.get("stadium_coords") or {})
    # Build per-team stadium coordinate directory from dim_teams_master + L0 stadium_coords (zero San Siro hardcoding!)
    team_home_coords: Dict[int, Tuple[float, float]] = {}
    if cfg.get("fotmob_team_id"):
        team_home_coords[int(cfg["fotmob_team_id"])] = (home_lat, home_lon)
    for t_id_m, t_rec in (teams_master or {}).items():
        slat = float(t_rec.get("stadium_lat") or 0.0)
        slon = float(t_rec.get("stadium_lon") or 0.0)
        tname_m = str(t_rec.get("team_name") or "").strip()
        if slat != 0.0 or slon != 0.0:
            team_home_coords[int(t_id_m)] = (slat, slon)
            if tname_m:
                coords.setdefault(tname_m, [slat, slon])
        elif tname_m and tname_m in coords:
            c = coords[tname_m]
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                team_home_coords[int(t_id_m)] = (float(c[0]), float(c[1]))
    pm_dir = player_masters or {}

    pstate: Dict[int, Dict[str, Any]] = {}
    ctx_hist_X: List[List[float]] = []
    ctx_hist_y: List[float] = []
    ctx_model_cache: Optional[Ridge] = None
    ctx_model_n = 0
    feature_rows: List[Dict[str, Any]] = []

    df_played = df_all[df_all["minutes_played"] > 0].sort_values(["kickoff_dt", "match_id", "player_id"]).copy()
    if df_played.empty:
        return pd.DataFrame(), {}, df_unavail

    for ko_ts, batch in df_played.groupby("kickoff_dt", sort=True):
        ko_dt = ko_ts.to_pydatetime()

        if len(ctx_hist_y) >= 40 and (ctx_model_cache is None or len(ctx_hist_y) - ctx_model_n >= 20):
            ctx_model_cache = Ridge(alpha=15.0)
            ctx_model_cache.fit(np.asarray(ctx_hist_X, dtype=float), np.asarray(ctx_hist_y, dtype=float))
            ctx_model_n = len(ctx_hist_y)

        batch_ctx_updates: List[Tuple[List[float], float]] = []
        batch_opp_updates: List[Tuple[int, int, float, float]] = []

        for _, r_ser in batch.iterrows():
            r = r_ser.to_dict()
            pid = int(r["player_id"])
            tid = int(r["team_id"])
            mid = int(r["match_id"])
            pname = str(r["player_name"])
            mins = int(r["minutes_played"])
            is_st = bool(r.get("is_starter"))
            raw_role = resolve_tactical_role(r.get("tactical_role"), r.get("position_line"))
            master_role = _canonical_role_from_master(pm_dir.get(pid))
            # For substitute cameos without starter coordinates, anchor role to master primary position if available
            role = raw_role if is_st else (master_role or raw_role)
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
                    "last_role": master_role or role,
                    "role_starter_mins": {},
                    "role_all_mins": {},
                    "age": age,
                    "n_matches": 0,
                    "total_mins": 0,
                    "last_ko": None,
                    "last_injured_out": False,
                    "load_hist": [],
                    "a_ctx_wsum": 0.0,
                    "a_ctx_msum": 0.0,
                    "duel_w": 4.0 * (pri["duel_pct"][0] if not is_gk else 0.5),
                    "duel_t": 4.0,
                    "aer_w": 3.0 * (pri["aerial_pct"][0] if not is_gk else 0.5),
                    "aer_t": 3.0,
                    "drb_w": 2.0 * (pri["drb_pct"][0] if not is_gk else 0.5),
                    "drb_t": 2.0,
                    "k_x": np.array([0.0, 0.0], dtype=float),
                    "k_P": np.array([[0.50, 0.0], [0.0, 0.05]], dtype=float),
                    "cusum_neg": 0.0,
                    "duel_ewma_z": 0.0,
                    "workrate_ewma_z": 0.0,
                    "motor_decay_ewma_z": 0.0,
                    "duel_base_z": 0.0,
                    "work_base_z": 0.0,
                    "motor_base_z": 0.0,
                    "n_sub": 0,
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
                if age > 0:
                    st["age"] = age

            # Update canonical role strictly from starter minutes (or master primary role for pure subs)
            st["role_all_mins"][role] = st["role_all_mins"].get(role, 0) + mins
            if is_st:
                st["role_starter_mins"][role] = st["role_starter_mins"].get(role, 0) + mins
                st["last_role"] = max(st["role_starter_mins"].items(), key=lambda kv: (kv[1], kv[0] == role))[0]
            elif not st["role_starter_mins"]:
                st["last_role"] = master_role or max(st["role_all_mins"].items(), key=lambda kv: kv[1])[0]

            eff_age = st["age"] if st["age"] > 0 else 26
            tau_a = age_recovery_tau_days(eff_age)
            t_lat, t_lon = team_home_coords.get(tid, (home_lat, home_lon))

            feats = _compute_pre_match_features_from_state(
                st=st,
                target_ko=ko_dt,
                target_role=role,
                eff_age=eff_age,
                tau_a=tau_a,
                injury_dates=injury_dates_by_pid.get(pid, []),
                home_lat=t_lat,
                home_lon=t_lon,
                coords=coords,
            )

            prior_duel_r = st["duel_w"] / max(st["duel_t"], 1.0)
            prior_aer_r = st["aer_w"] / max(st["aer_t"], 1.0)
            prior_drb_r = st["drb_w"] / max(st["drb_t"], 1.0)
            a_raw, wr_z, dl_z, md_z = _extract_raw_athletic_components(
                r, role, prior_duel_r, prior_aer_r, prior_drb_r
            )

            opp_id = int(r.get("opponent_id") or 0)
            r_opp_acc = rolling_opp_stats.get(opp_id)
            if r_opp_acc and r_opp_acc[2] > 0:
                opp_xgf = (r_opp_acc[0] + k_opp * p_for) / (r_opp_acc[2] + k_opp)
                opp_xga = (r_opp_acc[1] + k_opp * p_ag) / (r_opp_acc[2] + k_opp)
            else:
                opp_xgf, opp_xga = p_for, p_ag

            if int(r.get("imputed_flag") or 0) == 0:
                tm_f = r.get("team_match_npxg_for")
                tm_a = r.get("team_match_npxg_against")
                if tm_f is not None and tm_a is not None and not (pd.isna(tm_f) or pd.isna(tm_a)):
                    if (mid, tid) not in seen_team_match_for_opp:
                        seen_team_match_for_opp.add((mid, tid))
                        batch_opp_updates.append((tid, mid, float(tm_f), float(tm_a)))
                    if opp_id > 0 and (mid, opp_id) not in seen_team_match_for_opp:
                        seen_team_match_for_opp.add((mid, opp_id))
                        batch_opp_updates.append((opp_id, mid, float(tm_a), float(tm_f)))

            tot_m = max(float(r.get("total_mins") or 90.0), 90.0)
            red_share = float(r.get("red_card_mins_for") or 0.0) / tot_m
            poss_c = (float(r.get("possession_pct") if r.get("possession_pct") is not None else 50.0) / 100.0) - 0.50
            ctx_vec = [poss_c, opp_xgf - p_for, opp_xga - p_ag, (0.5 if bool(r.get("is_home")) else -0.5), red_share]

            if (not is_gk) and ctx_model_cache is not None:
                ctx_hat = float(ctx_model_cache.predict(np.asarray([ctx_vec], dtype=float))[0])
            else:
                ctx_hat = 0.0
            a_ctx = a_raw - ctx_hat

            mu_player_prior = st["a_ctx_wsum"] / (st["a_ctx_msum"] + 450.0)
            y_ath = _clamp(a_ctx - mu_player_prior, -3.0, 3.0)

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

            if (not is_gk) and mins >= 30:
                batch_ctx_updates.append((ctx_vec, a_raw))

            _kalman_update_state(st, ko_dt, y_ath, mins)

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
                st["duel_base_z"] = (st["duel_base_z"] * n_s + dl_z) / (n_s + 1.0)
                st["work_base_z"] = (st["work_base_z"] * n_s + wr_z) / (n_s + 1.0)
                st["motor_base_z"] = (st["motor_base_z"] * n_s + md_z) / (n_s + 1.0)
                st["n_sub"] = n_s + 1

            if mins >= 30 and feats["rest_hours"] is not None:
                if feats["rest_hours"] < 96.0:
                    st["short_rest_sum"] += y_ath
                    st["short_rest_n"] += 1
                elif feats["rest_hours"] >= 120.0:
                    st["norm_rest_sum"] += y_ath
                    st["norm_rest_n"] += 1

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
        for o_tid, _o_mid, o_xgf, o_xga in batch_opp_updates:
            acc = rolling_opp_stats.get(o_tid)
            if acc is None:
                rolling_opp_stats[o_tid] = [o_xgf, o_xga, 1.0]
            else:
                acc[0] += o_xgf
                acc[1] += o_xga
                acc[2] += 1.0

    return pd.DataFrame(feature_rows), pstate, df_unavail


def build_causal_feature_panel_bundle(
    conn,
    cfg: Dict[str, Any],
    cutoff_utc: Optional[datetime] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    cache_scope: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]:
    """
    Build strictly causal (zero future leakage) player-match feature panel + player Kalman state + unavailable table.
    Optionally backed by L3 Parquet `FeatureCacheStore` keyed strictly by `(cache_scope, db_fingerprint_upto_cutoff)`.
    """
    store = StorageFacade(conn)
    fp: Optional[str] = None
    if feature_cache is not None and cache_scope:
        fp = store.fingerprint(cutoff_utc=cutoff_utc)
        cached = feature_cache.load_causal_panel(cache_scope, fp, cutoff_utc=cutoff_utc)
        if cached is not None:
            return cached

    df_all, df_unavail, df_opp = store.players.get_unified_panel_tables()
    try:
        teams_master = store.lake.get_all_teams_master()
    except Exception:
        teams_master = {}
    try:
        player_masters = store.players.get_player_master_profiles()
    except Exception:
        player_masters = {}
    panel_df, pstate, unavail_cut = _compute_causal_panel_from_tables(
        df_all,
        df_unavail,
        df_opp,
        cfg,
        cutoff_utc=cutoff_utc,
        teams_master=teams_master,
        player_masters=player_masters,
    )

    if feature_cache is not None and cache_scope and fp is not None:
        feature_cache.save_causal_panel(cache_scope, fp, panel_df, pstate, df_unavail=unavail_cut, cutoff_utc=cutoff_utc)

    logger.debug("Built causal panel (scope=%s, rows=%d, players=%d)", cache_scope or "uncached", len(panel_df), len(pstate))
    return panel_df, pstate, unavail_cut


def build_causal_feature_panel(
    conn,
    cfg: Dict[str, Any],
    cutoff_utc: Optional[datetime] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    cache_scope: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """Backwards-compatible wrapper returning `(panel_df, pstate)`."""
    panel_df, pstate, _ = build_causal_feature_panel_bundle(
        conn,
        cfg,
        cutoff_utc=cutoff_utc,
        feature_cache=feature_cache,
        cache_scope=cache_scope,
    )
    return panel_df, pstate
