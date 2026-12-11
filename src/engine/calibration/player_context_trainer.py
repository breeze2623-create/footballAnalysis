from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.common.logging_setup import get_logger
from src.contracts.param_protocol import ParamSpace, ParamSpec
from src.engine.calibration.cv_splitter import PurgedFold, build_purged_expanding_folds
from src.engine.calibration.optimizer import _huber, prior_anchor_penalty, run_optuna_study
from src.engine.calibration.significance import (
    evaluate_slice_non_degradation,
    paired_block_bootstrap_test,
)
from src.engine.context.schedule_conservation import compute_schedule_conservation

logger = get_logger("engine.calibration.player_context_trainer")

OUTER_NONLINEAR_NAMES: Tuple[str, ...] = (
    "rating_anchor",
    "rating_min_gamma",
    "sched_window_hours",
    "sched_alpha_curr",
    "sched_base_conserv",
)


def compute_c_sched_vector(df: pd.DataFrame, params: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized evaluation of (u_time, c_sched_player) from parameter-free raw panel columns."""
    window_h = max(float(params.get("sched_window_hours", 120.0)), 72.0)
    alpha_curr = float(np.clip(float(params.get("sched_alpha_curr", 0.55)), 0.10, 1.00))
    theta_base = float(np.clip(float(params.get("sched_base_conserv", 0.32)), 0.10, 0.50))
    theta_safe = 1.0 - theta_base
    theta_dead = float(np.clip(float(params.get("sched_dead_rubber_conserv", 0.45)), 0.0, 0.80))

    h_next = df["hours_to_next"].to_numpy(dtype=float)
    up10 = df["upcoming_matches_10d"].to_numpy(dtype=float)
    valid_h = np.isfinite(h_next) & (h_next > 0.0)
    base_t = np.where(valid_h, (window_h - np.where(valid_h, h_next, window_h)) / max(window_h - 48.0, 24.0), 0.0)
    cluster = np.where(valid_h & (up10 >= 3.0) & (h_next <= window_h), 0.12, 0.0)
    u_time = np.clip(base_t + cluster, 0.0, 1.0)

    u_curr = np.clip(df["u_curr"].to_numpy(dtype=float), 0.0, 1.0)
    u_next = np.clip(df["u_next"].to_numpy(dtype=float), 0.0, 1.0)
    g_rel = np.clip(u_next - alpha_curr * u_curr, 0.0, 1.0)

    w_l2 = np.clip(df["w_lead2_plus"].to_numpy(dtype=float), 0.0, 1.0)
    w_l1 = np.clip(df["w_lead1"].to_numpy(dtype=float), 0.0, 1.0)
    w_tr = np.clip(df["w_trail"].to_numpy(dtype=float), 0.0, 1.0)
    u_safe = np.clip(w_l2 + 0.10 * w_l1, 0.0, 1.0)
    dead = df["is_dead_rubber"].fillna(False).to_numpy(dtype=float)
    e_i = np.maximum(df["player_elasticity"].to_numpy(dtype=float), 0.0)

    raw_team = (u_time * g_rel * theta_base + u_time * u_next * theta_safe * u_safe + theta_dead * dead) * np.clip(
        1.0 - w_tr, 0.0, 1.0
    )
    c_player = np.clip(raw_team * e_i, 0.0, 1.0)
    return u_time, c_player


def compute_prematch_c_sched_vector(df: pd.DataFrame, params: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly ex-ante (< ko_t) schedule conservation index without realized post-match
    scoreline shares (`w_lead2_plus`, `w_lead1`, `w_trail`). Safe for behavior policy pi_b,
    RL state phi(s_t), and pre-match causal effort evaluation.
    """
    window_h = max(float(params.get("sched_window_hours", 120.0)), 72.0)
    alpha_curr = float(np.clip(float(params.get("sched_alpha_curr", 0.55)), 0.10, 1.00))
    theta_base = float(np.clip(float(params.get("sched_base_conserv", 0.32)), 0.10, 0.50))
    theta_dead = float(np.clip(float(params.get("sched_dead_rubber_conserv", 0.45)), 0.0, 0.80))

    h_next = df["hours_to_next"].to_numpy(dtype=float)
    up10 = df["upcoming_matches_10d"].to_numpy(dtype=float)
    valid_h = np.isfinite(h_next) & (h_next > 0.0)
    base_t = np.where(valid_h, (window_h - np.where(valid_h, h_next, window_h)) / max(window_h - 48.0, 24.0), 0.0)
    cluster = np.where(valid_h & (up10 >= 3.0) & (h_next <= window_h), 0.12, 0.0)
    u_time = np.clip(base_t + cluster, 0.0, 1.0)

    u_curr = np.clip(df["u_curr"].to_numpy(dtype=float), 0.0, 1.0)
    u_next = np.clip(df["u_next"].to_numpy(dtype=float), 0.0, 1.0)
    g_rel = np.clip(u_next - alpha_curr * u_curr, 0.0, 1.0)
    dead = df["is_dead_rubber"].fillna(False).to_numpy(dtype=float)
    e_i = np.maximum(df["player_elasticity"].to_numpy(dtype=float), 0.0)

    raw_team = u_time * g_rel * theta_base + theta_dead * dead
    c_player = np.clip(raw_team * e_i, 0.0, 1.0)
    return u_time, c_player


def _poisson_deviance_per_row(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Exact element-wise Poisson deviance 2 * (y * log(y / mu) - (y - mu)), zero-inflation safe."""
    y_c = np.maximum(y, 0.0)
    mu_c = np.maximum(mu, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y_c > 1e-12, y_c * np.log(y_c / mu_c), 0.0)
    return 2.0 * np.maximum(term - (y_c - mu_c), 0.0)


def _predict_rating_head(df: pd.DataFrame, params: Mapping[str, Any], c_sched: np.ndarray) -> np.ndarray:
    """Continuous minute-compressed + exogenous entry_gd rating expectation (red-card exempt!)."""
    r0 = float(params.get("rating_anchor", 6.35))
    gamma = float(params.get("rating_min_gamma", 0.62))
    mins = np.maximum(df["minutes_played"].to_numpy(dtype=float), 1.0)
    rc = df["red_cards"].to_numpy(dtype=float)
    w_m = np.where(rc >= 1.0, 1.0, np.power(np.clip(mins / 90.0, 1.0 / 90.0, 1.0), gamma))

    base_r = df["base_rating"].to_numpy(dtype=float)
    s_sub = (~df["is_starter"].astype(bool)).to_numpy(dtype=float)
    net_edge = df["team_net_edge"].to_numpy(dtype=float)
    egd = np.clip(df["entry_gd"].to_numpy(dtype=float), -3.0, 3.0)

    b_sub = float(params.get("rating_sub_offset", -0.08))
    b_net = float(params.get("rating_net_beta", 0.18))
    b_egd = float(params.get("rating_egd_beta", 0.04))
    b_cons = float(params.get("rating_cons_beta", -0.18))

    pred = r0 + (base_r - r0) * w_m + b_sub * s_sub + b_net * net_edge * w_m + b_egd * egd * s_sub + b_cons * c_sched
    return np.clip(pred, 4.5, 9.2)


def _predict_att_multiplier(df: pd.DataFrame, params: Mapping[str, Any], c_sched: np.ndarray) -> np.ndarray:
    w_l2 = df["w_lead2_plus"].to_numpy(dtype=float)
    w_l1_l = df["w_lead1_late"].to_numpy(dtype=float)
    w_t1 = df["w_trail1"].to_numpy(dtype=float)
    w_t2 = df["w_trail2_plus"].to_numpy(dtype=float)
    w_md = df["w_man_down"].to_numpy(dtype=float)
    w_mu = df["w_man_up"].to_numpy(dtype=float)
    s_sub = (~df["is_starter"].astype(bool)).to_numpy(dtype=float)

    lin = (
        float(params.get("att_lead2_beta", -0.28)) * w_l2
        + float(params.get("att_lead1_late_beta", -0.18)) * w_l1_l
        + float(params.get("att_trail1_beta", 0.16)) * w_t1
        + float(params.get("att_trail2_beta", 0.08)) * w_t2
        + float(params.get("att_man_down_beta", -0.35)) * w_md
        + float(params.get("att_man_up_beta", 0.25)) * w_mu
        + float(params.get("att_cons_beta", -0.22)) * c_sched
        + float(params.get("att_sub_beta", 0.10)) * s_sub * (1.0 - w_l2)
    )
    return np.exp(np.clip(lin, -1.2, 1.0))


def _predict_prog_multiplier(df: pd.DataFrame, params: Mapping[str, Any], c_sched: np.ndarray) -> np.ndarray:
    w_l2 = df["w_lead2_plus"].to_numpy(dtype=float)
    w_t1 = df["w_trail1"].to_numpy(dtype=float)
    w_md = df["w_man_down"].to_numpy(dtype=float)
    w_mu = df["w_man_up"].to_numpy(dtype=float)
    poss = (df["poss_actual"].to_numpy(dtype=float) - 50.0) / 50.0

    lin = (
        float(params.get("prog_lead2_beta", -0.20)) * w_l2
        + float(params.get("prog_cons_beta", -0.16)) * c_sched
        + float(params.get("prog_trail1_beta", 0.14)) * w_t1
        + float(params.get("prog_man_down_beta", -0.30)) * w_md
        + float(params.get("prog_man_up_beta", 0.20)) * w_mu
        + float(params.get("prog_poss_beta", 0.35)) * poss
    )
    return np.exp(np.clip(lin, -1.2, 1.0))


def _predict_def_multiplier(df: pd.DataFrame, params: Mapping[str, Any]) -> np.ndarray:
    w_l2 = df["w_lead2_plus"].to_numpy(dtype=float)
    w_l1_l = df["w_lead1_late"].to_numpy(dtype=float)
    w_md = df["w_man_down"].to_numpy(dtype=float)
    w_mu = df["w_man_up"].to_numpy(dtype=float)
    non_st = (df["tactical_role"].astype(str) != "ST").to_numpy(dtype=float)
    oop = (50.0 - df["poss_actual"].to_numpy(dtype=float)) / 50.0

    lin = (
        float(params.get("def_lead2_beta", -0.06)) * w_l2
        + float(params.get("def_lead1_late_beta", 0.14)) * w_l1_l
        + float(params.get("def_man_down_beta", 0.25)) * w_md * non_st
        + float(params.get("def_man_up_beta", -0.22)) * w_mu
        + float(params.get("def_poss_beta", 0.40)) * oop
    )
    return np.exp(np.clip(lin, -1.2, 1.0))


def predict_tactical_effort_vector(
    df: pd.DataFrame,
    params: Mapping[str, Any],
    c_sched: np.ndarray,
    *,
    use_causal_prematch_tempo: bool = False,
) -> np.ndarray:
    """
    SSoT tactical effort baseline E_tact[o_t] strictly free of ATL/ACWR (shared by Stage D, Stage E,
    Pillar 2 physical radar, and Pillar 3 effort_model).
    When `use_causal_prematch_tempo=True`, strictly excludes ALL realized post-match scoreline/red-card
    shares (`w_lead2_plus`, `w_trail1`, `w_trail2_plus`, `w_man_down`, `w_man_up`) and uses only
    ex-ante `< ko_t` features (`base_effort_z`, pre-match `c_sched`, `z_duels_density_exp`, `poss_expected`).
    """
    base_e = df["base_effort_z"].to_numpy(dtype=float)
    n = len(df)
    if use_causal_prematch_tempo:
        w_l2 = np.zeros(n, dtype=float)
        w_t1 = np.zeros(n, dtype=float)
        w_t2 = np.zeros(n, dtype=float)
        w_md = np.zeros(n, dtype=float)
        w_mu = np.zeros(n, dtype=float)
        # Use causal starter propensity prior instead of realized lineup status
        lg_sh = (
            np.clip(df["league_start_share"].to_numpy(dtype=float), 0.0, 1.0)
            if "league_start_share" in df.columns
            else np.full(n, 0.5, dtype=float)
        )
        s_sub = 1.0 - lg_sh
        z_dens = df["z_duels_density_exp"].to_numpy(dtype=float)
        oop = (50.0 - df["poss_expected"].to_numpy(dtype=float)) / 50.0
    else:
        w_l2 = df["w_lead2_plus"].to_numpy(dtype=float)
        w_t1 = df["w_trail1"].to_numpy(dtype=float)
        w_t2 = df["w_trail2_plus"].to_numpy(dtype=float)
        w_md = df["w_man_down"].to_numpy(dtype=float)
        w_mu = df["w_man_up"].to_numpy(dtype=float)
        s_sub = (~df["is_starter"].astype(bool)).to_numpy(dtype=float)
        z_dens = df["z_duels_density_lpo"].to_numpy(dtype=float)
        oop = (50.0 - df["poss_actual"].to_numpy(dtype=float)) / 50.0

    pred = (
        base_e
        + float(params.get("eff_lead2_beta", -0.35)) * w_l2
        + float(params.get("eff_trail1_beta", 0.20)) * w_t1
        + float(params.get("eff_trail2_beta", 0.05)) * w_t2
        + float(params.get("eff_man_down_beta", 0.30)) * w_md
        + float(params.get("eff_man_up_beta", -0.20)) * w_mu
        + float(params.get("eff_cons_beta", -0.30)) * c_sched
        + float(params.get("eff_sub_burst_beta", 0.22)) * s_sub * (1.0 - 0.75 * w_l2)
        + float(params.get("eff_tempo_beta", 0.22)) * z_dens
        + float(params.get("eff_poss_beta", 0.18)) * oop
    )
    return np.clip(pred, -2.5, 2.5)


def estimate_causal_k_radar_in_fold(train_df: pd.DataFrame) -> Dict[str, float]:
    """
    Closed-form Empirical-Bayes variance-ratio estimation of `k_radar` per axis inside each training fold
    (never placed in the Optuna residual objective to prevent k -> +inf degenerate collapse).
    """
    out: Dict[str, float] = {}
    sub = train_df[(~train_df["is_gk"]) & (train_df["minutes_played"] >= 30)].copy()
    if len(sub) < 40:
        return {"finishing": 30.0, "creation": 30.0, "progression": 26.0, "def_duel": 30.0, "aerial_pivot": 34.0, "physical": 28.0}

    p90 = np.maximum(sub["minutes_played"].to_numpy(dtype=float) / 90.0, 0.33)
    axis_cols = {
        "finishing": sub["actual_npxg"].to_numpy(dtype=float) / p90,
        "creation": (sub["actual_xa"].to_numpy(dtype=float) + 0.12 * sub["actual_chances"].to_numpy(dtype=float)) / p90,
        "progression": sub["actual_prog"].to_numpy(dtype=float) / p90,
        "def_duel": sub["actual_def"].to_numpy(dtype=float) / p90,
        "aerial_pivot": sub["actual_aerial"].to_numpy(dtype=float) / p90,
        "physical": sub["effort_obs_z"].to_numpy(dtype=float),
    }
    pids = sub["player_id"].to_numpy(dtype=int)
    for ax, vals in axis_cols.items():
        tmp = pd.DataFrame({"pid": pids, "v": vals})
        grp = tmp.groupby("pid")["v"]
        cnts = grp.count()
        elig = cnts[cnts >= 3].index
        if len(elig) < 10:
            out[ax] = 30.0
            continue
        means = grp.mean().loc[elig]
        var_within = float(grp.var(ddof=1).loc[elig].mean())
        var_between = max(float(means.var(ddof=1)) - var_within / max(float(cnts.loc[elig].mean()), 2.0), 1e-4)
        k_est = float(np.clip(90.0 * var_within / max(var_between, 1e-4) * 0.25, 18.0, 48.0))
        out[ax] = round(k_est, 2)
    return out


def _fit_inner_monotone_slopes(
    train_df: pd.DataFrame,
    outer_params: Mapping[str, Any],
    space: ParamSpace,
    *,
    prior_strength: float = 0.08,
    lock_conservation_slopes: bool = False,
) -> Dict[str, float]:
    """
    Solve each head's monotone-constrained linear slopes via exact L-BFGS-B with analytical gradients
    (`jac=True`) and Gaussian MAP anchoring toward ParamSpec priors.
    """
    smap = space.spec_map()
    fitted: Dict[str, float] = {k: float(v) for k, v in space.defaults().items()}
    fitted.update({k: float(v) for k, v in outer_params.items() if k in smap})

    if train_df.empty or len(train_df) < 30:
        return fitted

    _, c_sched = compute_c_sched_vector(train_df, fitted)
    outfield_mask = (~train_df["is_gk"].astype(bool)).to_numpy()
    mins_arr = np.maximum(train_df["minutes_played"].to_numpy(dtype=float), 1.0)
    p90 = mins_arr / 90.0
    reg_scale = float(prior_strength) * 8.0 / max(float(len(train_df)), 50.0)

    def _split_design(
        names: Sequence[str],
        cols: Mapping[str, np.ndarray],
        base_off: np.ndarray,
    ) -> Tuple[List[str], np.ndarray, np.ndarray]:
        active = [
            n for n in names
            if n in smap and smap[n].tunable and not (lock_conservation_slopes and "cons" in n)
        ]
        off = base_off.copy()
        active_set = set(active)
        for n in names:
            if n not in active_set:
                off = off + float(fitted.get(n, 0.0)) * cols[n]
        if not active:
            return [], np.zeros((len(base_off), 0), dtype=float), off
        X = np.column_stack([cols[n] for n in active])
        return active, X, off

    def _solve_huber(
        names: Sequence[str],
        cols: Mapping[str, np.ndarray],
        base_off: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        scale: float,
        delta: float,
        clip_lo: float,
        clip_hi: float,
    ) -> None:
        active, X, off = _split_design(names, cols, base_off)
        if not active:
            return
        w_norm = weights / max(float(np.sum(weights)), 1e-9)
        x0 = np.array([float(smap[n].default) for n in active], dtype=float)
        bounds = [(float(smap[n].low), float(smap[n].high)) for n in active]
        pri_mu = np.array([float(smap[n].prior_mean) for n in active], dtype=float)
        pri_sd2 = np.array([max(float(smap[n].prior_std), 1e-3) ** 2 for n in active], dtype=float)

        def _obj_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            pred_raw = off + X @ x
            pred = np.clip(pred_raw, clip_lo, clip_hi)
            err = pred - y
            loss = float(np.sum(w_norm * _huber(err, delta=delta))) / scale
            diff_p = x - pri_mu
            loss += reg_scale * float(np.sum((diff_p ** 2) / pri_sd2))
            active_clip = ((pred_raw > clip_lo) & (pred_raw < clip_hi)).astype(float)
            dh = np.clip(err, -delta, delta) * active_clip
            grad = (X.T @ (w_norm * dh)) / scale + 2.0 * reg_scale * (diff_p / pri_sd2)
            return loss, grad

        res = minimize(_obj_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60, "ftol": 1e-7})
        best_x = res.x if res.success or np.isfinite(res.fun) else x0
        for nm, val in zip(active, best_x):
            fitted[nm] = float(smap[nm].clamp_value(float(val)))

    def _solve_poisson(
        names: Sequence[str],
        cols: Mapping[str, np.ndarray],
        outputs: Sequence[Tuple[np.ndarray, np.ndarray, float, float]],
    ) -> None:
        n_rows = len(outputs[0][0])
        active, X, off = _split_design(names, cols, np.zeros(n_rows, dtype=float))
        if not active:
            return
        x0 = np.array([float(smap[n].default) for n in active], dtype=float)
        bounds = [(float(smap[n].low), float(smap[n].high)) for n in active]
        pri_mu = np.array([float(smap[n].prior_mean) for n in active], dtype=float)
        pri_sd2 = np.array([max(float(smap[n].prior_std), 1e-3) ** 2 for n in active], dtype=float)
        inv_n = 1.0 / max(float(n_rows), 1.0)

        def _obj_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            eta_raw = off + X @ x
            eta = np.clip(eta_raw, -1.2, 1.0)
            m = np.exp(eta)
            loss = 0.0
            d_eta = np.zeros(n_rows, dtype=float)
            for y_k, b_k, w_k, null_k in outputs:
                mu_k = b_k * m
                loss += w_k * float(np.mean(_poisson_deviance_per_row(y_k, mu_k))) / null_k
                d_eta += (w_k * 2.0 * inv_n / null_k) * (mu_k - y_k)
            diff_p = x - pri_mu
            loss += reg_scale * float(np.sum((diff_p ** 2) / pri_sd2))
            active_clip = ((eta_raw > -1.2) & (eta_raw < 1.0)).astype(float)
            grad = X.T @ (d_eta * active_clip) + 2.0 * reg_scale * (diff_p / pri_sd2)
            return loss, grad

        res = minimize(_obj_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60, "ftol": 1e-7})
        best_x = res.x if res.success or np.isfinite(res.fun) else x0
        for nm, val in zip(active, best_x):
            fitted[nm] = float(smap[nm].clamp_value(float(val)))

    # Head 1: Rating Huber loss strictly on actual_rating > 0.1
    rat_y_all = train_df["actual_rating"].to_numpy(dtype=float)
    rat_mask = rat_y_all > 0.1
    if int(rat_mask.sum()) >= 30:
        r_y = rat_y_all[rat_mask]
        r_var = max(float(np.var(r_y)), 0.10)
        r0 = float(fitted.get("rating_anchor", 6.35))
        gamma = float(fitted.get("rating_min_gamma", 0.62))
        r_mins = mins_arr[rat_mask]
        r_rc = train_df["red_cards"].to_numpy(dtype=float)[rat_mask]
        w_m = np.where(r_rc >= 1.0, 1.0, np.power(np.clip(r_mins / 90.0, 1.0 / 90.0, 1.0), gamma))
        base_r = train_df["base_rating"].to_numpy(dtype=float)[rat_mask]
        s_sub = (~train_df["is_starter"].astype(bool)).to_numpy(dtype=float)[rat_mask]
        net_edge = train_df["team_net_edge"].to_numpy(dtype=float)[rat_mask]
        egd = np.clip(train_df["entry_gd"].to_numpy(dtype=float)[rat_mask], -3.0, 3.0)
        r_c = c_sched[rat_mask]
        _solve_huber(
            ["rating_sub_offset", "rating_net_beta", "rating_egd_beta", "rating_cons_beta"],
            {
                "rating_sub_offset": s_sub,
                "rating_net_beta": net_edge * w_m,
                "rating_egd_beta": egd * s_sub,
                "rating_cons_beta": r_c,
            },
            base_off=r0 + (base_r - r0) * w_m,
            y=r_y,
            weights=np.ones(len(r_y), dtype=float),
            scale=r_var,
            delta=0.45,
            clip_lo=4.5,
            clip_hi=9.2,
        )

    # Outfield heads (2, 3, 4, 5)
    if int(outfield_mask.sum()) >= 30:
        of_df = train_df[outfield_mask]
        of_c = c_sched[outfield_mask]
        of_p90 = p90[outfield_mask]
        w_l2 = of_df["w_lead2_plus"].to_numpy(dtype=float)
        w_l1_l = of_df["w_lead1_late"].to_numpy(dtype=float)
        w_t1 = of_df["w_trail1"].to_numpy(dtype=float)
        w_t2 = of_df["w_trail2_plus"].to_numpy(dtype=float)
        w_md = of_df["w_man_down"].to_numpy(dtype=float)
        w_mu = of_df["w_man_up"].to_numpy(dtype=float)
        s_sub_of = (~of_df["is_starter"].astype(bool)).to_numpy(dtype=float)
        poss_act = of_df["poss_actual"].to_numpy(dtype=float)

        # Head 2: Attacking output Poisson Deviance (npxg + xa + chances_created)
        y_npxg = of_df["actual_npxg"].to_numpy(dtype=float)
        y_xa = of_df["actual_xa"].to_numpy(dtype=float)
        y_ch = of_df["actual_chances"].to_numpy(dtype=float)
        b_npxg = np.maximum(of_df["base_npxg_p90"].to_numpy(dtype=float), 0.015) * of_p90
        b_xa = np.maximum(of_df["base_xa_p90"].to_numpy(dtype=float), 0.015) * of_p90
        b_ch = np.maximum(of_df["base_chances_p90"].to_numpy(dtype=float), 0.05) * of_p90
        null_npxg = max(float(np.mean(_poisson_deviance_per_row(y_npxg, b_npxg))), 1e-4)
        null_xa = max(float(np.mean(_poisson_deviance_per_row(y_xa, b_xa))), 1e-4)
        null_ch = max(float(np.mean(_poisson_deviance_per_row(y_ch, b_ch))), 1e-4)

        _solve_poisson(
            [
                "att_lead2_beta", "att_lead1_late_beta", "att_trail1_beta", "att_trail2_beta",
                "att_man_down_beta", "att_man_up_beta", "att_cons_beta", "att_sub_beta",
            ],
            {
                "att_lead2_beta": w_l2,
                "att_lead1_late_beta": w_l1_l,
                "att_trail1_beta": w_t1,
                "att_trail2_beta": w_t2,
                "att_man_down_beta": w_md,
                "att_man_up_beta": w_mu,
                "att_cons_beta": of_c,
                "att_sub_beta": s_sub_of * (1.0 - w_l2),
            },
            outputs=[
                (y_npxg, b_npxg, 1.0 / 3.0, null_npxg),
                (y_xa, b_xa, 1.0 / 3.0, null_xa),
                (y_ch, b_ch, 1.0 / 3.0, null_ch),
            ],
        )

        # Head 3: Progression Poisson Deviance (strictly on matches with LBP coverage)
        prog_mask = of_df["has_line_breaking_passes"].fillna(True).astype(bool).to_numpy()
        if int(prog_mask.sum()) >= 30:
            y_pr = of_df["actual_prog"].to_numpy(dtype=float)[prog_mask]
            b_pr = np.maximum(of_df["base_prog_p90"].to_numpy(dtype=float)[prog_mask], 0.20) * of_p90[prog_mask]
            null_pr = max(float(np.mean(_poisson_deviance_per_row(y_pr, b_pr))), 1e-4)
            _solve_poisson(
                [
                    "prog_lead2_beta", "prog_cons_beta", "prog_trail1_beta",
                    "prog_man_down_beta", "prog_man_up_beta", "prog_poss_beta",
                ],
                {
                    "prog_lead2_beta": w_l2[prog_mask],
                    "prog_cons_beta": of_c[prog_mask],
                    "prog_trail1_beta": w_t1[prog_mask],
                    "prog_man_down_beta": w_md[prog_mask],
                    "prog_man_up_beta": w_mu[prog_mask],
                    "prog_poss_beta": (poss_act[prog_mask] - 50.0) / 50.0,
                },
                outputs=[(y_pr, b_pr, 1.0, null_pr)],
            )

        # Head 4: Defensive & Aerial Volume Poisson Deviance
        y_def = of_df["actual_def"].to_numpy(dtype=float)
        b_def = np.maximum(of_df["base_def_p90"].to_numpy(dtype=float), 0.20) * of_p90
        y_aer = of_df["actual_aerial"].to_numpy(dtype=float)
        b_aer = np.maximum(of_df["base_aerial_p90"].to_numpy(dtype=float), 0.10) * of_p90
        null_def = max(float(np.mean(_poisson_deviance_per_row(y_def, b_def))), 1e-4)
        null_aer = max(float(np.mean(_poisson_deviance_per_row(y_aer, b_aer))), 1e-4)
        non_st = (of_df["tactical_role"].astype(str) != "ST").to_numpy(dtype=float)
        oop = (50.0 - poss_act) / 50.0
        _solve_poisson(
            ["def_lead2_beta", "def_lead1_late_beta", "def_man_down_beta", "def_man_up_beta", "def_poss_beta"],
            {
                "def_lead2_beta": w_l2,
                "def_lead1_late_beta": w_l1_l,
                "def_man_down_beta": w_md * non_st,
                "def_man_up_beta": w_mu,
                "def_poss_beta": oop,
            },
            outputs=[(y_def, b_def, 0.70, null_def), (y_aer, b_aer, 0.30, null_aer)],
        )

        # Head 5: Effort Tactical Baseline E_tact[o_t] (minute-weighted Huber, ZERO ATL/ACWR!)
        of_mins = mins_arr[outfield_mask]
        eff_mask = of_mins >= 20.0
        if int(eff_mask.sum()) >= 30:
            e_y = of_df["effort_obs_z"].to_numpy(dtype=float)[eff_mask]
            e_w = np.clip(of_mins[eff_mask] / 90.0, 0.25, 1.0)
            e_var = max(float(np.var(e_y)), 0.20)
            base_e = of_df["base_effort_z"].to_numpy(dtype=float)[eff_mask]
            z_dens = of_df["z_duels_density_lpo"].to_numpy(dtype=float)[eff_mask]
            _solve_huber(
                [
                    "eff_lead2_beta", "eff_trail1_beta", "eff_trail2_beta", "eff_man_down_beta",
                    "eff_man_up_beta", "eff_cons_beta", "eff_sub_burst_beta", "eff_tempo_beta", "eff_poss_beta",
                ],
                {
                    "eff_lead2_beta": w_l2[eff_mask],
                    "eff_trail1_beta": w_t1[eff_mask],
                    "eff_trail2_beta": w_t2[eff_mask],
                    "eff_man_down_beta": w_md[eff_mask],
                    "eff_man_up_beta": w_mu[eff_mask],
                    "eff_cons_beta": of_c[eff_mask],
                    "eff_sub_burst_beta": s_sub_of[eff_mask] * (1.0 - 0.75 * w_l2[eff_mask]),
                    "eff_tempo_beta": z_dens,
                    "eff_poss_beta": oop[eff_mask],
                },
                base_off=base_e,
                y=e_y,
                weights=e_w,
                scale=e_var,
                delta=0.80,
                clip_lo=-2.5,
                clip_hi=2.5,
            )

    return fitted


def evaluate_player_context_rows(df: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    """
    Evaluate multi-task composite objective per player-appearance row (strictly objective FotMob observations).
    Returns DataFrame with `composite_loss`, `rating_loss`, `att_dev`, `prog_dev`, `def_dev`, `effort_loss`,
    `matchday_block`, and slice flags (`is_sub_under30_lead2`, `is_starter_60plus`).
    """
    if df.empty:
        return pd.DataFrame()

    _, c_sched = compute_c_sched_vector(df, params)
    p90 = np.maximum(df["minutes_played"].to_numpy(dtype=float), 1.0) / 90.0

    # Rating head loss (only where actual_rating > 0.1)
    r_pred = _predict_rating_head(df, params, c_sched)
    r_y = df["actual_rating"].to_numpy(dtype=float)
    r_valid = r_y > 0.1
    r_err = np.where(r_valid, _huber(r_pred - r_y, delta=0.45), 0.0)
    r_mae = np.where(r_valid, np.abs(r_pred - r_y), np.nan)

    # Poisson deviances (outfield only)
    m_att = _predict_att_multiplier(df, params, c_sched)
    m_prog = _predict_prog_multiplier(df, params, c_sched)
    m_def = _predict_def_multiplier(df, params)

    b_npxg = np.maximum(df["base_npxg_p90"].to_numpy(dtype=float), 0.015) * p90
    b_xa = np.maximum(df["base_xa_p90"].to_numpy(dtype=float), 0.015) * p90
    b_ch = np.maximum(df["base_chances_p90"].to_numpy(dtype=float), 0.05) * p90
    b_pr = np.maximum(df["base_prog_p90"].to_numpy(dtype=float), 0.20) * p90
    b_df = np.maximum(df["base_def_p90"].to_numpy(dtype=float), 0.20) * p90
    b_ae = np.maximum(df["base_aerial_p90"].to_numpy(dtype=float), 0.10) * p90

    d_att = (
        _poisson_deviance_per_row(df["actual_npxg"].to_numpy(dtype=float), b_npxg * m_att)
        + _poisson_deviance_per_row(df["actual_xa"].to_numpy(dtype=float), b_xa * m_att)
        + 0.25 * _poisson_deviance_per_row(df["actual_chances"].to_numpy(dtype=float), b_ch * m_att)
    ) / 2.25
    d_prog = np.where(
        df["has_line_breaking_passes"].fillna(True).astype(bool).to_numpy(),
        _poisson_deviance_per_row(df["actual_prog"].to_numpy(dtype=float), b_pr * m_prog) / 4.0,
        0.0,
    )
    d_def = (
        0.70 * _poisson_deviance_per_row(df["actual_def"].to_numpy(dtype=float), b_df * m_def) / 3.5
        + 0.30 * _poisson_deviance_per_row(df["actual_aerial"].to_numpy(dtype=float), b_ae * m_def) / 1.5
    )

    # Effort head loss (outfield >= 20m)
    e_pred = predict_tactical_effort_vector(df, params, c_sched, use_causal_prematch_tempo=False)
    e_y = df["effort_obs_z"].to_numpy(dtype=float)
    e_valid = (~df["is_gk"].astype(bool)).to_numpy() & (df["minutes_played"].to_numpy(dtype=float) >= 20.0)
    e_err = np.where(e_valid, _huber(e_pred - e_y, delta=0.80), 0.0)

    is_of = (~df["is_gk"].astype(bool)).to_numpy(dtype=float)
    comp_loss = (
        0.40 * r_err
        + 0.22 * is_of * d_att
        + 0.12 * is_of * d_prog
        + 0.12 * is_of * d_def
        + 0.14 * e_err
    )

    mins = df["minutes_played"].to_numpy(dtype=float)
    is_sub = (~df["is_starter"].astype(bool)).to_numpy()
    egd = df["entry_gd"].to_numpy(dtype=float)

    return pd.DataFrame(
        {
            "match_id": df["match_id"].to_numpy(dtype=int),
            "player_id": df["player_id"].to_numpy(dtype=int),
            "matchday_block": df["matchday_block"].astype(str).to_numpy(),
            "composite_loss": comp_loss,
            "rating_loss": r_err,
            "rating_mae": r_mae,
            "rating_pred": r_pred,
            "rating_actual": r_y,
            "att_dev": d_att * is_of,
            "prog_dev": d_prog * is_of,
            "def_dev": d_def * is_of,
            "effort_loss": e_err,
            "is_sub_under30_lead2": is_sub & (mins < 30.0) & (egd >= 2.0),
            "is_starter_60plus": (~is_sub) & (mins >= 60.0),
            "is_sub_any": is_sub,
        }
    )


def summarize_player_context_eval(eval_df: pd.DataFrame) -> Dict[str, Any]:
    if eval_df is None or eval_df.empty:
        return {"rows": 0}
    valid_r = eval_df["rating_mae"].dropna()
    sub_l2 = eval_df[eval_df["is_sub_under30_lead2"] & eval_df["rating_mae"].notna()]
    return {
        "rows": int(len(eval_df)),
        "mean_composite_loss": round(float(eval_df["composite_loss"].mean()), 5),
        "rating_mae": round(float(valid_r.mean()), 4) if len(valid_r) > 0 else None,
        "sub_under30_lead2_rating_mae": round(float(sub_l2["rating_mae"].mean()), 4) if len(sub_l2) > 0 else None,
        "sub_under30_lead2_n": int(len(sub_l2)),
        "mean_att_dev": round(float(eval_df["att_dev"].mean()), 5),
        "mean_prog_dev": round(float(eval_df["prog_dev"].mean()), 5),
        "mean_def_dev": round(float(eval_df["def_dev"].mean()), 5),
        "mean_effort_loss": round(float(eval_df["effort_loss"].mean()), 5),
    }


def _fit_stage_d_on_train(
    train_df: pd.DataFrame,
    space: ParamSpace,
    champ_vals: Mapping[str, Any],
    *,
    n_trials: int,
    seed: int,
    study_name: str,
    storage_url: Optional[str],
    prior_strength: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Inner-fold / full-data Stage D Optuna TPE (nonlinear hyperparams) + L-BFGS-B (linear slopes)."""
    u_time_raw, _ = compute_c_sched_vector(train_df, champ_vals)
    congested_share = float(np.mean(u_time_raw > 0.10)) if len(u_time_raw) > 0 else 0.0
    lock_cons = congested_share < 0.15

    inner_folds = build_purged_expanding_folds(
        train_df["kickoff_utc"],
        n_folds=3,
        min_train_fraction=0.45,
        min_train_rows=max(40, len(train_df) // 3),
        embargo_days=2,
    )

    smap = space.spec_map()
    outer_specs: List[ParamSpec] = [
        smap[n] for n in OUTER_NONLINEAR_NAMES
        if n in smap and smap[n].tunable and not (lock_cons and n.startswith("sched_"))
    ]

    if not outer_specs or not inner_folds:
        fitted = _fit_inner_monotone_slopes(
            train_df, champ_vals, space, prior_strength=prior_strength, lock_conservation_slopes=lock_cons
        )
        return fitted, {
            "congested_share": round(congested_share, 4),
            "conservation_locked_to_prior": lock_cons,
            "n_trials_completed": 1,
        }

    def _obj(outer_p: Dict[str, Any], trial) -> float:
        losses: List[float] = []
        for fld in inner_folds:
            tr_sub = train_df.loc[list(fld.train_indices)]
            va_sub = train_df.loc[list(fld.val_indices)]
            if len(tr_sub) < 30 or len(va_sub) < 10:
                continue
            cand_p = _fit_inner_monotone_slopes(
                tr_sub,
                {**champ_vals, **outer_p},
                space,
                prior_strength=prior_strength,
                lock_conservation_slopes=lock_cons,
            )
            ev = evaluate_player_context_rows(va_sub, cand_p)
            losses.append(float(ev["composite_loss"].mean()))
        if not losses:
            return 1e6
        reg_pen = prior_anchor_penalty(outer_p, outer_specs, prior_strength * 0.15)
        return float(np.mean(losses)) + reg_pen

    best_outer, meta = run_optuna_study(
        study_name=study_name,
        specs=outer_specs,
        champion_values=champ_vals,
        objective_fn=_obj,
        n_trials=max(4, int(n_trials)),
        seed=seed,
        storage_url=storage_url,
        enable_slsqp_polish=False,
    )
    final_params = _fit_inner_monotone_slopes(
        train_df,
        {**champ_vals, **best_outer},
        space,
        prior_strength=prior_strength,
        lock_conservation_slopes=lock_cons,
    )
    k_est = estimate_causal_k_radar_in_fold(train_df)
    final_params["radar_shrink_k_mins"] = round(float(np.median(list(k_est.values()))), 2)
    meta["congested_share"] = round(congested_share, 4)
    meta["conservation_locked_to_prior"] = lock_cons
    meta["causal_k_radar_by_axis"] = k_est
    return final_params, meta


def run_stage_d_player_context_calibration(
    ctx_df: pd.DataFrame,
    space: ParamSpace,
    champ_params: Mapping[str, Any],
    *,
    n_outer_folds: int = 4,
    n_trials: int = 16,
    embargo_days: int = 3,
    prior_strength: float = 0.08,
    bootstrap_samples: int = 500,
    min_improvement: float = 0.002,
    seed: int = 42,
    study_prefix: str = "v60_stageD",
    storage_url: Optional[str] = None,
    enable_nested_cv: bool = True,
) -> Dict[str, Any]:
    """
    Stage D Nested Purged Expanding Walk-Forward Calibration for `engine_player_context`:
      - Outer folds strictly purged by `embargo_days`
      - Champion vs Candidate evaluated strictly on Nested Outer-OOS predictions
      - Matchday-blocked paired bootstrap + key-slice non-degradation (`sub <30m & entry_gd >= +2`, `starter >= 60m`)
    """
    if ctx_df is None or ctx_df.empty or len(ctx_df) < 120:
        return {
            "available": False,
            "domain_gate_passed": False,
            "reason": f"insufficient_rows ({0 if ctx_df is None else len(ctx_df)} < 120)",
            "candidate_params": dict(champ_params),
        }

    folds = build_purged_expanding_folds(
        ctx_df["kickoff_utc"],
        n_folds=min(int(n_outer_folds), 5),
        min_train_fraction=0.35,
        min_train_rows=max(80, len(ctx_df) // 3),
        embargo_days=int(embargo_days),
    )
    if not folds:
        return {
            "available": False,
            "domain_gate_passed": False,
            "reason": "no_valid_purged_folds",
            "candidate_params": dict(champ_params),
        }

    # Deployable candidate fit on full panel
    full_cand, full_meta = _fit_stage_d_on_train(
        ctx_df,
        space,
        champ_params,
        n_trials=n_trials,
        seed=seed,
        study_name=f"{study_prefix}_full",
        storage_url=storage_url,
        prior_strength=prior_strength,
    )

    base_frames: List[pd.DataFrame] = []
    cand_frames: List[pd.DataFrame] = []
    fold_diags: List[Dict[str, Any]] = []

    if enable_nested_cv:
        inner_trials = max(4, min(int(n_trials) // 2, 10))
        for fld in folds:
            tr_df = ctx_df.loc[list(fld.train_indices)]
            va_df = ctx_df.loc[list(fld.val_indices)]
            if len(tr_df) < 60 or len(va_df) < 20:
                continue
            fold_cand, f_meta = _fit_stage_d_on_train(
                tr_df,
                space,
                champ_params,
                n_trials=inner_trials,
                seed=seed + 31 * (fld.fold_index + 1),
                study_name=f"{study_prefix}_f{fld.fold_index}",
                storage_url=None,  # Keep nested inner studies fast in-memory
                prior_strength=prior_strength,
            )
            ev_b = evaluate_player_context_rows(va_df, champ_params)
            ev_c = evaluate_player_context_rows(va_df, fold_cand)
            base_frames.append(ev_b)
            cand_frames.append(ev_c)
            fold_diags.append(
                {
                    "fold": fld.fold_index,
                    "n_train": int(len(tr_df)),
                    "n_val": int(len(va_df)),
                    "base_loss": round(float(ev_b["composite_loss"].mean()), 5),
                    "cand_loss": round(float(ev_c["composite_loss"].mean()), 5),
                    "congested_share": f_meta.get("congested_share"),
                }
            )

    if base_frames and cand_frames:
        eval_base = pd.concat(base_frames, ignore_index=True)
        eval_cand = pd.concat(cand_frames, ignore_index=True)
        protocol = "strict_nested_purged_walk_forward"
    else:
        val_idx = sorted({idx for fld in folds for idx in fld.val_indices})
        va_all = ctx_df.loc[val_idx]
        eval_base = evaluate_player_context_rows(va_all, champ_params)
        eval_cand = evaluate_player_context_rows(va_all, full_cand)
        protocol = "expanding_purged_oof_fallback"

    boot = paired_block_bootstrap_test(
        base_losses=eval_base["composite_loss"].to_numpy(dtype=float),
        cand_losses=eval_cand["composite_loss"].to_numpy(dtype=float),
        block_ids=eval_base["matchday_block"].tolist(),
        n_bootstrap=int(bootstrap_samples),
        min_improvement=float(min_improvement),
        seed=seed + 401,
    )

    merged = eval_base[["is_sub_under30_lead2", "is_starter_60plus", "is_sub_any", "composite_loss"]].rename(
        columns={"composite_loss": "base_loss"}
    ).copy()
    merged["cand_loss"] = eval_cand["composite_loss"].to_numpy(dtype=float)
    slices = evaluate_slice_non_degradation(
        merged,
        base_loss_col="base_loss",
        cand_loss_col="cand_loss",
        slice_specs={
            "sub_under30_lead2": merged["is_sub_under30_lead2"],
            "starter_60plus": merged["is_starter_60plus"],
            "sub_any": merged["is_sub_any"],
        },
        max_degradation=0.015,
        min_slice_n=8,
    )

    base_sum = summarize_player_context_eval(eval_base)
    cand_sum = summarize_player_context_eval(eval_cand)
    gate_passed = bool(boot.get("statistically_significant", False) and slices.get("passed", False))

    return {
        "available": True,
        "evaluation_protocol": protocol,
        "champion": base_sum,
        "candidate": cand_sum,
        "bootstrap_composite": boot,
        "slice_non_degradation": slices,
        "nested_fold_diagnostics": fold_diags,
        "stage_meta": full_meta,
        "domain_gate_passed": gate_passed,
        "candidate_params": full_cand,
    }
