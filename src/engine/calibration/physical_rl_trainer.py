from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.common.logging_setup import get_logger
from src.contracts.param_protocol import ParamSpace
from src.engine.calibration.cv_splitter import build_purged_expanding_folds, purge_mdp_transitions
from src.engine.calibration.optimizer import prior_anchor_penalty, run_optuna_study
from src.engine.calibration.player_context_trainer import (
    compute_c_sched_vector,
    compute_prematch_c_sched_vector,
    predict_tactical_effort_vector,
)
from src.engine.calibration.significance import paired_block_bootstrap_test

logger = get_logger("engine.calibration.physical_rl_trainer")

from src.engine.ml_readiness.rl_policy import (
    ACTION_NOMINAL_MINS,
    ACTION_TO_IDX,
    RL_ACTIONS,
    _FATIGUE_FEATURE_INDICES,
    _HAZARD_PRIOR_WEIGHTS,
    _PHI_DIM,
    _hazard_features,
    banister_step,
    build_rl_state_features,
    evaluate_banister_mdp_q_base,
    evaluate_banister_mdp_q_base_batch,
    evaluate_pevi_q_base_matrix,
    evaluate_pevi_q_base_single,
    predict_hazard_prob,
    predict_hazard_prob_batch,
    simulate_counterfactual_freshness,
)


def _get_causal_effort_mu(df: pd.DataFrame, *, use_next: bool = False) -> np.ndarray:
    col = "next_effort_mu_pre" if use_next else "effort_mu_pre"
    if col in df.columns:
        return np.nan_to_num(df[col].to_numpy(dtype=float), nan=0.0)
    return np.zeros(len(df), dtype=float)


def compute_vorp_rewards(
    df: pd.DataFrame,
    ctx_params: Mapping[str, Any],
    rl_params: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute fixed-governance Value-Over-Replacement (VORP) rewards using neutral r_rep = 0.85 (tunable=False):
      r_t = (m_t / 90) * ((1 - r_rep) + 0.14 * y_duel_motor + 0.10 * delta_effort)
            - c_col * I[delta_effort <= -1.35 and m_t >= 30]
            - c_inj * I[new_injury_onset]
    Strictly separates pure locomotor delta_effort from orthogonal y_duel_motor!
    """
    _, c_sched = compute_c_sched_vector(df, ctx_params)
    e_tact = predict_tactical_effort_vector(df, ctx_params, c_sched, use_causal_prematch_tempo=False)
    mins = df["minutes_played"].to_numpy(dtype=float)
    is_opt = (df["effort_channel"].astype(str) == "OPTICAL_DIRECT").to_numpy()
    sigma = np.where(is_opt, 0.72, 0.98) * np.sqrt(90.0 / np.clip(mins, 15.0, 90.0))
    eff_obs = df["effort_obs_z"].to_numpy(dtype=float)
    delta_effort = np.where(mins >= 15.0, np.clip((eff_obs - e_tact) / sigma, -3.5, 3.5), 0.0)

    r_rep = float(rl_params.get("vorp_replacement_baseline", 0.85))
    c_col = float(rl_params.get("rl_reward_collapse_pen", 0.35))
    c_inj = float(rl_params.get("rl_reward_injury_pen", 1.20))

    y_dm = np.clip(df["y_duel_motor"].to_numpy(dtype=float), -2.5, 2.5)
    new_inj = df["new_injury_onset"].fillna(False).to_numpy(dtype=float)
    collapse = ((delta_effort <= -1.35) & (mins >= 30.0)).astype(float)

    r_t = (mins / 90.0) * ((1.0 - r_rep) + 0.14 * y_dm + 0.10 * delta_effort) - c_col * collapse - c_inj * new_inj
    return r_t.astype(float), delta_effort.astype(float), c_sched.astype(float)


# ---------------------------------------------------------------------------
# Paradigm 1 (Primary): Model-Based Offline RL — Banister-MDP Stochastic DP
# ---------------------------------------------------------------------------

def _fit_hazard_from_xy(X: np.ndarray, y: np.ndarray, l2_reg: float = 8.0) -> Dict[str, Any]:
    n = len(y)
    n_inj = int(np.sum(y > 0.5))
    if n < 40 or n_inj < 5:
        return {
            "weights": _HAZARD_PRIOR_WEIGHTS.tolist(),
            "n_obs": int(n),
            "n_inj": n_inj,
            "mode": "physiological_prior_fallback",
        }
    eff_l2 = float(l2_reg) * (50.0 / max(float(n_inj), 8.0))
    reg_coeff = eff_l2 / max(float(n), 50.0)
    bounds = [(-6.0, -1.5), (0.0, 2.5), (0.0, 2.5), (0.0, 2.0), (0.0, 1.8), (0.0, 2.2)]
    inv_n = 1.0 / float(n)

    def _obj_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.mean(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0))))
        diff_w = w - _HAZARD_PRIOR_WEIGHTS
        pen = reg_coeff * float(np.sum(diff_w ** 2))
        grad = (X.T @ (p - y)) * inv_n + 2.0 * reg_coeff * diff_w
        return nll + pen, grad

    res = minimize(_obj_grad, _HAZARD_PRIOR_WEIGHTS.copy(), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 80})
    w_fit = res.x if (res.success or np.isfinite(res.fun)) else _HAZARD_PRIOR_WEIGHTS.copy()
    blend = min(float(n_inj) / 50.0, 1.0)
    w_final = blend * w_fit + (1.0 - blend) * _HAZARD_PRIOR_WEIGHTS
    return {
        "weights": [round(float(v), 5) for v in w_final],
        "n_obs": int(n),
        "n_inj": n_inj,
        "prior_blend_weight": round(1.0 - blend, 3),
        "mode": "map_monotone_logistic" if n_inj >= 50 else "map_prior_blended",
    }


def fit_monotone_injury_hazard(
    df: pd.DataFrame,
    *,
    l2_reg: float = 8.0,
) -> Dict[str, Any]:
    """
    Fit MAP-regularized 5-feature monotone logistic injury hazard p_inj(s_k, a_k).
    All 5 physiological risk slopes are constrained >= 0. Smoothly blends toward
    physiological prior when N_inj < 50.
    """
    y = df["new_injury_onset"].fillna(False).to_numpy(dtype=float)
    X = _hazard_features(
        df["atl_eq"].to_numpy(dtype=float),
        df["acwr"].to_numpy(dtype=float),
        df["rest_hours"].to_numpy(dtype=float),
        df["age"].to_numpy(dtype=float),
        df["minutes_played"].to_numpy(dtype=float),
    )
    return _fit_hazard_from_xy(X, y, l2_reg=l2_reg)


# ---------------------------------------------------------------------------
# Paradigm 2 (Challenger): Joint-Incremental Linear PEVI-FQI (Exact Convex + Contraction)
# ---------------------------------------------------------------------------

def _build_incremental_design(phi_s: np.ndarray, a_idx: np.ndarray) -> np.ndarray:
    n = len(phi_s)
    Z = np.zeros((n, 4 * _PHI_DIM), dtype=float)
    for blk in range(4):
        mb = a_idx >= blk
        Z[mb, blk * _PHI_DIM : (blk + 1) * _PHI_DIM] = phi_s[mb]
    return Z


def _fit_pevi_from_arrays(
    phi_s: np.ndarray,
    phi_next: np.ndarray,
    r_t: np.ndarray,
    a_idx: np.ndarray,
    done: np.ndarray,
    dd: np.ndarray,
    rl_params: Mapping[str, Any],
    *,
    Z_pre: Optional[np.ndarray] = None,
    xtx_by_a: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    n = len(phi_s)
    gamma = float(rl_params.get("fqi_gamma", 0.72))
    c_inj = float(rl_params.get("rl_reward_injury_pen", 1.20))
    ridge_l2 = max(float(rl_params.get("pevi_ridge_l2", 12.0)), 1.0)
    beta_pess = max(float(rl_params.get("pevi_beta_pess", 0.25)), 0.0)
    n_iters = max(int(rl_params.get("fqi_iters", 12)), 4)

    q_min = -c_inj / max(1.0 - gamma, 0.1)
    q_max = 0.60 / max(1.0 - gamma, 0.1)
    gamma_eff = np.power(gamma, dd / 5.0)

    sigma_inv: Dict[str, np.ndarray] = {}
    pess_next = np.zeros((n, 4), dtype=float)
    eye_phi = np.eye(_PHI_DIM)
    for k, act in enumerate(RL_ACTIONS):
        if xtx_by_a is not None:
            xtx = xtx_by_a[k]
        else:
            X_k = phi_s[a_idx == k]
            xtx = X_k.T @ X_k
        s_inv = np.linalg.inv(xtx + ridge_l2 * eye_phi)
        sigma_inv[act] = s_inv
        quad = np.einsum("ij,jk,ik->i", phi_next, s_inv, phi_next)
        pess_next[:, k] = beta_pess * np.sqrt(np.maximum(quad, 0.0))

    Z = Z_pre if Z_pre is not None else _build_incremental_design(phi_s, a_idx)
    reg_mat = math.sqrt(ridge_l2) * np.eye(4 * _PHI_DIM)
    A_aug = np.vstack([Z, reg_mat])

    lb = np.full(4 * _PHI_DIM, -5.0, dtype=float)
    ub = np.full(4 * _PHI_DIM, 5.0, dtype=float)
    for blk in (1, 2, 3):
        for j in _FATIGUE_FEATURE_INDICES:
            ub[blk * _PHI_DIM + j] = 0.0

    theta_by_a = np.zeros((4, _PHI_DIM), dtype=float)
    zeros_reg = np.zeros(4 * _PHI_DIM, dtype=float)
    for _ in range(n_iters):
        q_next_all = np.clip(phi_next @ theta_by_a.T - pess_next, q_min, q_max)
        v_next = np.max(q_next_all, axis=1)
        y_target = np.clip(r_t + gamma_eff * (1.0 - done) * v_next, q_min, q_max)
        y_aug = np.concatenate([y_target, zeros_reg])
        sol = lsq_linear(A_aug, y_aug, bounds=(lb, ub), method="trf", lsmr_tol="auto", max_iter=120)
        theta_by_a = np.cumsum(sol.x.reshape(4, _PHI_DIM), axis=0)

    return {
        "theta_by_action": {act: [round(float(v), 6) for v in theta_by_a[k]] for k, act in enumerate(RL_ACTIONS)},
        "sigma_inv_by_action": {act: np.round(sigma_inv[act], 6).tolist() for act in RL_ACTIONS},
        "beta_pess": round(beta_pess, 4),
        "q_bounds": [round(q_min, 4), round(q_max, 4)],
        "monotone_fatigue_verified": bool(
            all(
                theta_by_a[k + 1, j] <= theta_by_a[k, j] + 1e-6
                for k in range(3)
                for j in _FATIGUE_FEATURE_INDICES
            )
        ),
    }


def fit_joint_incremental_pevi_fqi(
    train_df: pd.DataFrame,
    ctx_params: Mapping[str, Any],
    rl_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Joint-Incremental Linear PEVI-FQI (R2-P1-3 contraction-clipped):
      - Uses strictly ex-ante `< ko_t` state features (`c_sched_pre` and `effort_mu_pre`) identically at t and t+1.
      - Enforces exact cross-action fatigue monotonicity d1_j, d2_j, d3_j <= 0 via global convex `lsq_linear`.
      - Clips EVERY Bellman backup to [Q_min, Q_max] = [-c_inj/(1-gamma), +0.60/(1-gamma)].
    """
    r_t, _, _ = compute_vorp_rewards(train_df, ctx_params, rl_params)
    _, c_sched_pre = compute_prematch_c_sched_vector(train_df, ctx_params)
    mu_cur = _get_causal_effort_mu(train_df, use_next=False)
    mu_nxt = _get_causal_effort_mu(train_df, use_next=True)
    phi_s = build_rl_state_features(
        train_df["atl_eq"].to_numpy(dtype=float),
        train_df["acwr"].to_numpy(dtype=float),
        train_df["rest_hours"].to_numpy(dtype=float),
        train_df["age"].to_numpy(dtype=float),
        c_sched_pre,
        mu_cur,
        train_df["freshness_pre"].to_numpy(dtype=float),
    )
    phi_next = build_rl_state_features(
        train_df["next_atl_eq"].to_numpy(dtype=float),
        train_df["next_acwr"].to_numpy(dtype=float),
        train_df["next_rest_hours"].to_numpy(dtype=float),
        train_df["age"].to_numpy(dtype=float),
        np.clip(c_sched_pre * 0.5, 0.0, 1.0),
        mu_nxt,
        train_df["next_freshness_pre"].to_numpy(dtype=float),
    )
    a_idx = np.array([ACTION_TO_IDX.get(str(a), 3) for a in train_df["action"]], dtype=int)
    done = train_df["done_t"].fillna(0).to_numpy(dtype=float)
    dd = np.clip(train_df["delta_days"].fillna(5.0).to_numpy(dtype=float), 1.0, 21.0)
    return _fit_pevi_from_arrays(phi_s, phi_next, r_t, a_idx, done, dd, rl_params)


# ---------------------------------------------------------------------------
# Confounder-Adjusted Behavior Policy & FQE-Bootstrapped 1-Step SN-DR OPE (R2-P0-2)
# ---------------------------------------------------------------------------

_ROLES_OH = ("CB", "WB_FB", "CM_DM", "AM_W", "ST")


def _behavior_features(df: pd.DataFrame, c_sched_pre: np.ndarray) -> np.ndarray:
    role_arr = df["tactical_role"].astype(str).to_numpy()
    oh = [((role_arr == r).astype(float)) for r in _ROLES_OH]
    return np.column_stack(
        [
            df["atl_eq"].to_numpy(dtype=float) / 100.0,
            np.clip(df["acwr"].to_numpy(dtype=float) - 1.0, -0.5, 1.5),
            np.clip((96.0 - df["rest_hours"].to_numpy(dtype=float)) / 48.0, -1.0, 1.5),
            df["league_start_share"].to_numpy(dtype=float),
            df["eb_rating"].to_numpy(dtype=float) - 6.85,
            df["is_home"].astype(float).to_numpy(),
            df["opp_strength_pct"].to_numpy(dtype=float),
            c_sched_pre,
            *oh,
        ]
    )


def fit_behavior_policy(train_df: pd.DataFrame, c_sched_pre: np.ndarray) -> Any:
    """Fit strictly ex-ante confounder-adjusted multinomial logistic behavior policy pi_b(a | s_t, z_t)."""
    X = _behavior_features(train_df, c_sched_pre)
    y = np.array([ACTION_TO_IDX.get(str(a), 3) for a in train_df["action"]], dtype=int)
    uniq = np.unique(y)
    if len(uniq) < 2:
        return {"constant_probs": [0.25, 0.25, 0.25, 0.25]}
    clf = LogisticRegression(C=0.5, max_iter=300, random_state=42)
    clf.fit(X, y)
    return clf


def predict_behavior_probs(clf: Any, df: pd.DataFrame, c_sched_pre: np.ndarray) -> np.ndarray:
    n = len(df)
    if isinstance(clf, dict):
        return np.tile(np.asarray(clf["constant_probs"], dtype=float), (n, 1))
    X = _behavior_features(df, c_sched_pre)
    raw = clf.predict_proba(X)
    probs = np.full((n, 4), 0.05, dtype=float)
    for col_i, cls_k in enumerate(clf.classes_):
        probs[:, int(cls_k)] = raw[:, col_i]
    probs = np.clip(probs, 0.05, 0.95)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _fit_fqe_from_arrays(
    phi_s: np.ndarray,
    phi_next: np.ndarray,
    r_t: np.ndarray,
    a_idx: np.ndarray,
    done: np.ndarray,
    dd: np.ndarray,
    pi_next: np.ndarray,
    rl_params: Mapping[str, Any],
    *,
    n_iters: int = 10,
) -> Dict[str, Any]:
    gamma = float(rl_params.get("fqi_gamma", 0.72))
    c_inj = float(rl_params.get("rl_reward_injury_pen", 1.20))
    q_min = -c_inj / max(1.0 - gamma, 0.1)
    q_max = 0.60 / max(1.0 - gamma, 0.1)
    l2 = max(float(rl_params.get("pevi_ridge_l2", 12.0)), 4.0)
    gamma_eff = np.power(gamma, dd / 5.0)
    eye_phi = l2 * np.eye(_PHI_DIM)

    cholesky_or_inv: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    for k in range(4):
        mk = a_idx == k
        if int(np.sum(mk)) < 4:
            cholesky_or_inv.append(None)
        else:
            Xk = phi_s[mk]
            inv_xtx = np.linalg.inv(Xk.T @ Xk + eye_phi) @ Xk.T
            cholesky_or_inv.append((mk, inv_xtx))

    theta = np.zeros((4, _PHI_DIM), dtype=float)
    for _ in range(n_iters):
        v_next = np.clip(np.einsum("ij,ij->i", phi_next, theta[pi_next]), q_min, q_max)
        y_tgt = np.clip(r_t + gamma_eff * (1.0 - done) * v_next, q_min, q_max)
        for k in range(4):
            entry = cholesky_or_inv[k]
            if entry is None:
                continue
            mk, proj = entry
            theta[k] = proj @ y_tgt[mk]
    return {"theta": theta, "q_bounds": (q_min, q_max)}


def fit_fqe_value_function(
    train_df: pd.DataFrame,
    pi_actions_next_fn,
    ctx_params: Mapping[str, Any],
    rl_params: Mapping[str, Any],
    *,
    n_iters: int = 10,
) -> Dict[str, Any]:
    """
    Fit linear Fitted Q-Evaluation (FQE) strictly on training fold using causal ex-ante state features
    to produce Q_FQE^pi(s, a) and V_FQE^pi(s') for FQE-Bootstrapped 1-Step SN-DR OPE (R2-P0-2).
    """
    r_t, _, _ = compute_vorp_rewards(train_df, ctx_params, rl_params)
    _, c_sched_pre = compute_prematch_c_sched_vector(train_df, ctx_params)
    mu_cur = _get_causal_effort_mu(train_df, use_next=False)
    mu_nxt = _get_causal_effort_mu(train_df, use_next=True)
    phi_s = build_rl_state_features(
        train_df["atl_eq"].to_numpy(dtype=float),
        train_df["acwr"].to_numpy(dtype=float),
        train_df["rest_hours"].to_numpy(dtype=float),
        train_df["age"].to_numpy(dtype=float),
        c_sched_pre,
        mu_cur,
        train_df["freshness_pre"].to_numpy(dtype=float),
    )
    phi_next = build_rl_state_features(
        train_df["next_atl_eq"].to_numpy(dtype=float),
        train_df["next_acwr"].to_numpy(dtype=float),
        train_df["next_rest_hours"].to_numpy(dtype=float),
        train_df["age"].to_numpy(dtype=float),
        np.clip(c_sched_pre * 0.5, 0.0, 1.0),
        mu_nxt,
        train_df["next_freshness_pre"].to_numpy(dtype=float),
    )
    a_idx = np.array([ACTION_TO_IDX.get(str(a), 3) for a in train_df["action"]], dtype=int)
    done = train_df["done_t"].fillna(0).to_numpy(dtype=float)
    dd = np.clip(train_df["delta_days"].fillna(5.0).to_numpy(dtype=float), 1.0, 21.0)
    pi_next = pi_actions_next_fn(train_df, phi_next)
    return _fit_fqe_from_arrays(phi_s, phi_next, r_t, a_idx, done, dd, pi_next, rl_params, n_iters=n_iters)


def _eval_fqe_sndr_from_arrays(
    phi_s: np.ndarray,
    phi_next: np.ndarray,
    r_t: np.ndarray,
    a_obs: np.ndarray,
    done: np.ndarray,
    dd: np.ndarray,
    pi_actions_val: np.ndarray,
    pi_actions_next_val: np.ndarray,
    fqe_model: Mapping[str, Any],
    pi_b_probs: np.ndarray,
    rl_params: Mapping[str, Any],
) -> Dict[str, Any]:
    n = len(phi_s)
    if n == 0:
        return {"v_sndr": 0.0, "ess": 0.0, "matched_n": 0, "action_dist": {}}
    gamma = float(rl_params.get("fqi_gamma", 0.72))
    theta = fqe_model["theta"]
    q_min, q_max = fqe_model["q_bounds"]
    gamma_eff = np.power(gamma, dd / 5.0)

    q_pi = np.clip(np.einsum("ij,ij->i", phi_s, theta[pi_actions_val]), q_min, q_max)
    q_obs = np.clip(np.einsum("ij,ij->i", phi_s, theta[a_obs]), q_min, q_max)
    v_next = np.clip(np.einsum("ij,ij->i", phi_next, theta[pi_actions_next_val]), q_min, q_max)

    p_b = np.clip(pi_b_probs[np.arange(n), a_obs], 0.05, 0.95)
    match = (a_obs == pi_actions_val).astype(float)
    w = match / p_b
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w ** 2))
    ess = (w_sum ** 2 / w_sq_sum) if w_sq_sum > 1e-12 else 0.0

    td_resid = r_t + gamma_eff * (1.0 - done) * v_next - q_obs
    v_dm = float(np.mean(q_pi))
    corr = float(np.sum(w * td_resid) / w_sum) if w_sum > 1e-12 else 0.0
    v_sndr = v_dm + corr

    w_norm = (w / w_sum * float(n)) if w_sum > 1e-12 else np.zeros(n, dtype=float)
    dr_row_vals = q_pi + w_norm * td_resid

    dist = {RL_ACTIONS[k]: round(float(np.mean(pi_actions_val == k)), 4) for k in range(4)}
    max_share = max(dist.values()) if dist else 1.0
    return {
        "v_sndr": round(float(v_sndr), 5),
        "v_dm": round(float(v_dm), 5),
        "ess": round(float(ess), 2),
        "matched_n": int(np.sum(match > 0.5)),
        "action_dist": dist,
        "non_collapsed": bool(max_share < 0.96),
        "dr_row_vals": dr_row_vals,
    }


def evaluate_fqe_sndr_ope(
    val_df: pd.DataFrame,
    pi_actions_val: np.ndarray,
    pi_actions_next_val: np.ndarray,
    fqe_model: Mapping[str, Any],
    pi_b_probs: np.ndarray,
    ctx_params: Mapping[str, Any],
    rl_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Exact FQE-Bootstrapped 1-Step Self-Normalized Doubly Robust OPE (R2-P0-2):
      V_SN-DR(pi) = mean(Q_FQE(s_t, pi(s_t)))
                    + sum_t w_t * (r_t + gamma_eff*(1-done_t)*V_FQE(s_{t+1}) - Q_FQE(s_t, a_t)) / sum_t w_t
    """
    n = len(val_df)
    if n == 0:
        return {"v_sndr": 0.0, "ess": 0.0, "matched_n": 0, "action_dist": {}}

    r_t, _, _ = compute_vorp_rewards(val_df, ctx_params, rl_params)
    _, c_sched_pre = compute_prematch_c_sched_vector(val_df, ctx_params)
    mu_cur = _get_causal_effort_mu(val_df, use_next=False)
    mu_nxt = _get_causal_effort_mu(val_df, use_next=True)
    phi_s = build_rl_state_features(
        val_df["atl_eq"].to_numpy(dtype=float),
        val_df["acwr"].to_numpy(dtype=float),
        val_df["rest_hours"].to_numpy(dtype=float),
        val_df["age"].to_numpy(dtype=float),
        c_sched_pre,
        mu_cur,
        val_df["freshness_pre"].to_numpy(dtype=float),
    )
    phi_next = build_rl_state_features(
        val_df["next_atl_eq"].to_numpy(dtype=float),
        val_df["next_acwr"].to_numpy(dtype=float),
        val_df["next_rest_hours"].to_numpy(dtype=float),
        val_df["age"].to_numpy(dtype=float),
        np.clip(c_sched_pre * 0.5, 0.0, 1.0),
        mu_nxt,
        val_df["next_freshness_pre"].to_numpy(dtype=float),
    )
    a_obs = np.array([ACTION_TO_IDX.get(str(a), 3) for a in val_df["action"]], dtype=int)
    done = val_df["done_t"].fillna(0).to_numpy(dtype=float)
    dd = np.clip(val_df["delta_days"].fillna(5.0).to_numpy(dtype=float), 1.0, 21.0)
    return _eval_fqe_sndr_from_arrays(
        phi_s, phi_next, r_t, a_obs, done, dd, pi_actions_val, pi_actions_next_val, fqe_model, pi_b_probs, rl_params
    )


def _extract_mbdp_state_arrays(df: pd.DataFrame, *, use_next_state: bool = False) -> Tuple[np.ndarray, ...]:
    atl_col = "next_atl_eq" if use_next_state else "atl_eq"
    ctl_col = "next_ctl_eq" if use_next_state else "ctl_eq"
    acwr_col = "next_acwr" if use_next_state else "acwr"
    rest_col = "next_rest_hours" if use_next_state else "rest_hours"
    u1_col = "next_u_curr" if use_next_state else "u_curr"
    u2_col = "next_u_next" if use_next_state else "u_next"
    hn_col = "next_hours_to_next" if use_next_state else "hours_to_next"
    return (
        df[atl_col].to_numpy(dtype=float),
        df[ctl_col].to_numpy(dtype=float),
        df[acwr_col].to_numpy(dtype=float),
        df[rest_col].to_numpy(dtype=float),
        df["age"].to_numpy(dtype=float),
        _get_causal_effort_mu(df, use_next=use_next_state),
        df[hn_col].to_numpy(dtype=float),
        df[u1_col].to_numpy(dtype=float),
        df[u2_col].to_numpy(dtype=float),
    )


def _policy_actions_mbdp_from_arrays(
    state_arrays: Tuple[np.ndarray, ...],
    hazard_weights: Sequence[float],
    rl_params: Mapping[str, Any],
) -> np.ndarray:
    q_mat = evaluate_banister_mdp_q_base_batch(*state_arrays, hazard_weights=hazard_weights, rl_params=rl_params)
    return np.argmax(q_mat, axis=1).astype(int)


def _policy_actions_mbdp(
    df: pd.DataFrame,
    hazard_weights: Sequence[float],
    rl_params: Mapping[str, Any],
    *,
    use_next_state: bool = False,
) -> np.ndarray:
    return _policy_actions_mbdp_from_arrays(_extract_mbdp_state_arrays(df, use_next_state=use_next_state), hazard_weights, rl_params)


def _support_diagnostics(clean_df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    high_atl = clean_df[clean_df["atl_eq"] >= 90.0]
    raw_inj = int(raw_df["new_injury_onset"].sum()) if (raw_df is not None and not raw_df.empty) else int(clean_df["new_injury_onset"].sum())
    return {
        "total_rows": int(len(clean_df)),
        "raw_total_rows": int(len(raw_df)) if raw_df is not None else int(len(clean_df)),
        "all_action_counts": {a: int((clean_df["action"] == a).sum()) for a in RL_ACTIONS},
        "high_atl_90_plus_rows": int(len(high_atl)),
        "high_atl_action_counts": {a: int((high_atl["action"] == a).sum()) for a in RL_ACTIONS},
        "raw_new_injury_onsets": raw_inj,
        "new_injury_onsets": int(clean_df["new_injury_onset"].sum()),
        "terminal_injury_rows_done1": int((clean_df["done_t"] == 1).sum()),
    }


def _evaluate_reward_free_predictive_metrics(
    val_df: pd.DataFrame,
    hazard_weights: Sequence[float],
    ctx_params: Mapping[str, Any],
    rl_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Reward-free co-primary validation metrics (completely independent of c_col/c_inj utility weights!):
      1) Strictly causal pre-match effort prediction MAE (zero post-match scoreline or tempo leakage!)
      2) New injury / physical collapse AUROC (overall, played >=30m exposure-controlled, and injury-only)
    """
    _, c_sched_pre = compute_prematch_c_sched_vector(val_df, ctx_params)
    pred_eff_tact = predict_tactical_effort_vector(val_df, ctx_params, c_sched_pre, use_causal_prematch_tempo=True)
    atl = val_df["atl_eq"].to_numpy(dtype=float)
    acwr = val_df["acwr"].to_numpy(dtype=float)
    rest = val_df["rest_hours"].to_numpy(dtype=float)
    age = val_df["age"].to_numpy(dtype=float)
    mins = val_df["minutes_played"].to_numpy(dtype=float)

    w_phys = float(rl_params.get("rl_phys_exp_weight", 0.22))
    pred_eff = pred_eff_tact - w_phys * (0.008 * np.maximum(atl - 60.0, 0.0) + 0.45 * np.maximum(acwr - 1.20, 0.0))

    played_m = mins >= 20.0
    if int(np.sum(played_m)) >= 10:
        eff_obs = val_df["effort_obs_z"].to_numpy(dtype=float)
        eff_mae = float(np.mean(np.abs(pred_eff[played_m] - eff_obs[played_m])))
        null_mae = float(np.mean(np.abs(val_df["base_effort_z"].to_numpy(dtype=float)[played_m] - eff_obs[played_m])))
    else:
        eff_mae, null_mae = 1.0, 1.0

    _, delta_eff, _ = compute_vorp_rewards(val_df, ctx_params, rl_params)
    y_inj = val_df["new_injury_onset"].fillna(False).to_numpy(dtype=bool)
    y_event = (y_inj | ((delta_eff <= -1.35) & (mins >= 30.0))).astype(int)
    p_risk = predict_hazard_prob_batch(hazard_weights, atl, acwr, rest, age, mins)

    def _safe_auc(yt: np.ndarray, yp: np.ndarray) -> Optional[float]:
        if len(yt) >= 10 and len(np.unique(yt)) == 2:
            try:
                return round(float(roc_auc_score(yt, yp)), 4)
            except Exception:
                return None
        return None

    m30 = mins >= 30.0
    return {
        "effort_oos_mae": round(eff_mae, 4),
        "effort_baseline_mae": round(null_mae, 4),
        "effort_mae_gain": round(null_mae - eff_mae, 4),
        "collapse_or_injury_auroc": _safe_auc(y_event, p_risk),
        "played_30m_collapse_or_injury_auroc": _safe_auc(y_event[m30], p_risk[m30]),
        "new_injury_only_auroc": _safe_auc(y_inj.astype(int), p_risk),
        "event_count": int(np.sum(y_event)),
    }


def _build_rl_fold_bundle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    fold_index: int,
    ctx_params: Mapping[str, Any],
    champ_rl_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal trial-invariant RL arrays for one (tr_df, va_df) purged split."""
    r_tr, _, _ = compute_vorp_rewards(tr_df, ctx_params, champ_rl_params)
    r_va, delta_va, _ = compute_vorp_rewards(va_df, ctx_params, champ_rl_params)

    # Strictly ex-ante (< ko_t) schedule conservation and effort_mu_pre for pi_b, phi(s_t), phi(s_{t+1}), effort MAE!
    _, c_tr_pre = compute_prematch_c_sched_vector(tr_df, ctx_params)
    _, c_va_pre = compute_prematch_c_sched_vector(va_df, ctx_params)
    mu_tr = _get_causal_effort_mu(tr_df, use_next=False)
    mu_tr_next = _get_causal_effort_mu(tr_df, use_next=True)
    mu_va = _get_causal_effort_mu(va_df, use_next=False)
    mu_va_next = _get_causal_effort_mu(va_df, use_next=True)

    pi_b = fit_behavior_policy(tr_df, c_tr_pre)
    pi_b_probs_va = predict_behavior_probs(pi_b, va_df, c_va_pre)

    phi_tr = build_rl_state_features(
        tr_df["atl_eq"].to_numpy(dtype=float), tr_df["acwr"].to_numpy(dtype=float),
        tr_df["rest_hours"].to_numpy(dtype=float), tr_df["age"].to_numpy(dtype=float),
        c_tr_pre, mu_tr, tr_df["freshness_pre"].to_numpy(dtype=float),
    )
    phi_tr_next = build_rl_state_features(
        tr_df["next_atl_eq"].to_numpy(dtype=float), tr_df["next_acwr"].to_numpy(dtype=float),
        tr_df["next_rest_hours"].to_numpy(dtype=float), tr_df["age"].to_numpy(dtype=float),
        np.clip(c_tr_pre * 0.5, 0.0, 1.0), mu_tr_next, tr_df["next_freshness_pre"].to_numpy(dtype=float),
    )
    a_tr = np.array([ACTION_TO_IDX.get(str(a), 3) for a in tr_df["action"]], dtype=int)
    done_tr = tr_df["done_t"].fillna(0).to_numpy(dtype=float)
    dd_tr = np.clip(tr_df["delta_days"].fillna(5.0).to_numpy(dtype=float), 1.0, 21.0)
    Z_tr = _build_incremental_design(phi_tr, a_tr)
    xtx_tr = [(phi_tr[a_tr == k].T @ phi_tr[a_tr == k]) for k in range(4)]

    phi_va = build_rl_state_features(
        va_df["atl_eq"].to_numpy(dtype=float), va_df["acwr"].to_numpy(dtype=float),
        va_df["rest_hours"].to_numpy(dtype=float), va_df["age"].to_numpy(dtype=float),
        c_va_pre, mu_va, va_df["freshness_pre"].to_numpy(dtype=float),
    )
    phi_va_next = build_rl_state_features(
        va_df["next_atl_eq"].to_numpy(dtype=float), va_df["next_acwr"].to_numpy(dtype=float),
        va_df["next_rest_hours"].to_numpy(dtype=float), va_df["age"].to_numpy(dtype=float),
        np.clip(c_va_pre * 0.5, 0.0, 1.0), mu_va_next, va_df["next_freshness_pre"].to_numpy(dtype=float),
    )
    a_va = np.array([ACTION_TO_IDX.get(str(a), 3) for a in va_df["action"]], dtype=int)
    done_va = va_df["done_t"].fillna(0).to_numpy(dtype=float)
    dd_va = np.clip(va_df["delta_days"].fillna(5.0).to_numpy(dtype=float), 1.0, 21.0)

    haz_X_tr = _hazard_features(
        tr_df["atl_eq"].to_numpy(dtype=float), tr_df["acwr"].to_numpy(dtype=float),
        tr_df["rest_hours"].to_numpy(dtype=float), tr_df["age"].to_numpy(dtype=float),
        tr_df["minutes_played"].to_numpy(dtype=float),
    )
    haz_y_tr = tr_df["new_injury_onset"].fillna(False).to_numpy(dtype=float)

    pred_eff_tact_va = predict_tactical_effort_vector(va_df, ctx_params, c_va_pre, use_causal_prematch_tempo=True)
    atl_va = va_df["atl_eq"].to_numpy(dtype=float)
    acwr_va = va_df["acwr"].to_numpy(dtype=float)
    rest_va = va_df["rest_hours"].to_numpy(dtype=float)
    age_va = va_df["age"].to_numpy(dtype=float)
    mins_va = va_df["minutes_played"].to_numpy(dtype=float)
    eff_obs_va = va_df["effort_obs_z"].to_numpy(dtype=float)
    played_m_va = mins_va >= 20.0
    null_mae_va = (
        float(np.mean(np.abs(va_df["base_effort_z"].to_numpy(dtype=float)[played_m_va] - eff_obs_va[played_m_va])))
        if int(np.sum(played_m_va)) >= 10
        else 1.0
    )
    y_inj_va = va_df["new_injury_onset"].fillna(False).to_numpy(dtype=bool)
    y_event_va = (y_inj_va | ((delta_va <= -1.35) & (mins_va >= 30.0))).astype(int)

    return {
        "fold_index": int(fold_index),
        "n_tr": int(len(tr_df)),
        "n_va": int(len(va_df)),
        "pi_b_probs_va": pi_b_probs_va,
        "r_tr": r_tr, "phi_tr": phi_tr, "phi_tr_next": phi_tr_next,
        "a_tr": a_tr, "done_tr": done_tr, "dd_tr": dd_tr,
        "Z_tr": Z_tr, "xtx_tr": xtx_tr,
        "haz_X_tr": haz_X_tr, "haz_y_tr": haz_y_tr,
        "tr_mb_next": _extract_mbdp_state_arrays(tr_df, use_next_state=True),
        "r_va": r_va, "phi_va": phi_va, "phi_va_next": phi_va_next,
        "a_va": a_va, "done_va": done_va, "dd_va": dd_va,
        "va_mb_cur": _extract_mbdp_state_arrays(va_df, use_next_state=False),
        "va_mb_next": _extract_mbdp_state_arrays(va_df, use_next_state=True),
        "block_ids_va": va_df["matchday_block"].astype(str).tolist(),
        "pred_eff_tact_va": pred_eff_tact_va,
        "atl_va": atl_va, "acwr_va": acwr_va, "rest_va": rest_va,
        "age_va": age_va, "mins_va": mins_va,
        "eff_obs_va": eff_obs_va, "played_m_va": played_m_va,
        "null_mae_va": null_mae_va, "y_event_va": y_event_va, "y_inj_va": y_inj_va.astype(int),
        "always_full_tr": np.full(len(tr_df), ACTION_TO_IDX["A3_STARTER_FULL"], dtype=int),
        "always_full_va": np.full(len(va_df), ACTION_TO_IDX["A3_STARTER_FULL"], dtype=int),
    }


def _eval_single_fold_bundle(fb: Mapping[str, Any], cand_rl: Mapping[str, Any]) -> Dict[str, Any]:
    """Fit models strictly on `fb` training arrays and evaluate once on `fb` validation arrays."""
    w_phys = float(cand_rl.get("rl_phys_exp_weight", 0.22))
    haz = _fit_hazard_from_xy(fb["haz_X_tr"], fb["haz_y_tr"], l2_reg=float(cand_rl.get("hazard_l2_reg", 8.0)))
    pevi = _fit_pevi_from_arrays(
        fb["phi_tr"], fb["phi_tr_next"], fb["r_tr"], fb["a_tr"], fb["done_tr"], fb["dd_tr"],
        cand_rl, Z_pre=fb["Z_tr"], xtx_by_a=fb["xtx_tr"],
    )

    # Evaluate MB-DP policy
    mb_tr_next = _policy_actions_mbdp_from_arrays(fb["tr_mb_next"], haz["weights"], cand_rl)
    mb_va_act = _policy_actions_mbdp_from_arrays(fb["va_mb_cur"], haz["weights"], cand_rl)
    mb_va_next = _policy_actions_mbdp_from_arrays(fb["va_mb_next"], haz["weights"], cand_rl)
    fqe_mb = _fit_fqe_from_arrays(
        fb["phi_tr"], fb["phi_tr_next"], fb["r_tr"], fb["a_tr"], fb["done_tr"], fb["dd_tr"], mb_tr_next, cand_rl
    )
    ope_mb = _eval_fqe_sndr_from_arrays(
        fb["phi_va"], fb["phi_va_next"], fb["r_va"], fb["a_va"], fb["done_va"], fb["dd_va"],
        mb_va_act, mb_va_next, fqe_mb, fb["pi_b_probs_va"], cand_rl,
    )

    # Evaluate PEVI-FQI policy (identical causal effort_mu distribution across phi_va & phi_va_next!)
    pevi_tr_next = np.argmax(evaluate_pevi_q_base_matrix(fb["phi_tr_next"], pevi), axis=1).astype(int)
    pevi_va_act = np.argmax(evaluate_pevi_q_base_matrix(fb["phi_va"], pevi), axis=1).astype(int)
    pevi_va_next = np.argmax(evaluate_pevi_q_base_matrix(fb["phi_va_next"], pevi), axis=1).astype(int)
    fqe_pevi = _fit_fqe_from_arrays(
        fb["phi_tr"], fb["phi_tr_next"], fb["r_tr"], fb["a_tr"], fb["done_tr"], fb["dd_tr"], pevi_tr_next, cand_rl
    )
    ope_pevi = _eval_fqe_sndr_from_arrays(
        fb["phi_va"], fb["phi_va_next"], fb["r_va"], fb["a_va"], fb["done_va"], fb["dd_va"],
        pevi_va_act, pevi_va_next, fqe_pevi, fb["pi_b_probs_va"], cand_rl,
    )

    # Baseline always-A3 comparator
    fqe_full = _fit_fqe_from_arrays(
        fb["phi_tr"], fb["phi_tr_next"], fb["r_tr"], fb["a_tr"], fb["done_tr"], fb["dd_tr"],
        fb["always_full_tr"], cand_rl,
    )
    ope_full = _eval_fqe_sndr_from_arrays(
        fb["phi_va"], fb["phi_va_next"], fb["r_va"], fb["a_va"], fb["done_va"], fb["dd_va"],
        fb["always_full_va"], fb["always_full_va"], fqe_full, fb["pi_b_probs_va"], cand_rl,
    )

    # Strictly causal pre-match reward-free metrics
    pred_eff = fb["pred_eff_tact_va"] - w_phys * (
        0.008 * np.maximum(fb["atl_va"] - 60.0, 0.0) + 0.45 * np.maximum(fb["acwr_va"] - 1.20, 0.0)
    )
    pm_mask = fb["played_m_va"]
    eff_mae = float(np.mean(np.abs(pred_eff[pm_mask] - fb["eff_obs_va"][pm_mask]))) if int(np.sum(pm_mask)) >= 10 else 1.0
    p_risk = predict_hazard_prob_batch(
        haz["weights"], fb["atl_va"], fb["acwr_va"], fb["rest_va"], fb["age_va"], fb["mins_va"]
    )

    def _safe_auc(yt: np.ndarray, yp: np.ndarray) -> Optional[float]:
        if len(yt) >= 10 and len(np.unique(yt)) == 2:
            try:
                return round(float(roc_auc_score(yt, yp)), 4)
            except Exception:
                return None
        return None

    m30 = fb["mins_va"] >= 30.0
    auroc = _safe_auc(fb["y_event_va"], p_risk)
    auroc_m30 = _safe_auc(fb["y_event_va"][m30], p_risk[m30])
    auroc_inj = _safe_auc(fb["y_inj_va"], p_risk)
    best_v = max(float(ope_mb["v_sndr"]), float(ope_pevi["v_sndr"]))
    return {
        "ope_mb": ope_mb,
        "ope_pevi": ope_pevi,
        "ope_full": ope_full,
        "eff_mae": eff_mae,
        "null_mae": float(fb["null_mae_va"]),
        "auroc": auroc,
        "auroc_m30": auroc_m30,
        "auroc_inj": auroc_inj,
        "loss": -best_v + 0.50 * eff_mae,
    }


def _build_inner_purged_bundle(
    tr_df: pd.DataFrame,
    ctx_params: Mapping[str, Any],
    champ_rl_params: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Build a strictly causal temporal inner split (70/30 purged) strictly inside `tr_df`."""
    if len(tr_df) < 80:
        return None
    kos = pd.to_datetime(tr_df["kickoff_utc"]).sort_values().reset_index(drop=True)
    cut_ts = pd.Timestamp(kos.iloc[int(0.70 * (len(kos) - 1))])
    in_tr = purge_mdp_transitions(tr_df, cut_ts)
    in_va = tr_df[pd.to_datetime(tr_df["kickoff_utc"]) >= cut_ts].copy()
    if len(in_tr) < 40 or len(in_va) < 15:
        return None
    return _build_rl_fold_bundle(in_tr, in_va, fold_index=0, ctx_params=ctx_params, champ_rl_params=champ_rl_params)


def run_stage_e_physical_rl_calibration(
    mdp_df: pd.DataFrame,
    rl_space: ParamSpace,
    champ_rl_params: Mapping[str, Any],
    ctx_params: Mapping[str, Any],
    *,
    n_outer_folds: int = 4,
    n_trials: int = 16,
    bootstrap_samples: int = 500,
    min_improvement: float = 0.002,
    seed: int = 42,
    study_prefix: str = "v60_stageE",
    storage_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Stage E Dual-Paradigm Offline RL Calibration & True 2-Level Nested Purged Walk-Forward Validation:
      - Outer folds: for each outer fold k, Optuna tunes ONLY on an inner purged split strictly inside tr_df^(k)
        and evaluates ONCE on the untouched outer validation fold va_df^(k) (zero outer selection bias!).
      - Purges EVERY training split with `purge_mdp_transitions(df, cut_utc)` (R2-P0-1: retains season-ending
        terminal injuries `done_t = 1` while purging censored/leaky healthy rows).
      - Uses strictly ex-ante `< ko_t` state & behavior features (`c_sched_pre`, `effort_mu_pre`) with identical
        distribution at t and t+1.
      - Evaluates via FQE-Bootstrapped 1-Step SN-DR (ESS >= 40, non-collapse) + reward-free causal effort MAE
        and overall / played>=30m / injury-only AUROC.
    """
    if mdp_df is None or mdp_df.empty or len(mdp_df) < 120:
        return {
            "available": False,
            "domain_gate_passed": False,
            "policy_mode": "CONSERVATIVE_RULE_FALLBACK",
            "reason": f"insufficient_mdp_rows ({0 if mdp_df is None else len(mdp_df)} < 120)",
            "candidate_params": dict(champ_rl_params),
            "fitted_artifact": {},
        }

    # Filter out unobserved midweek gap rows and final right-censored healthy rows for clean validation folds
    horizon_cut = pd.Timestamp(mdp_df["kickoff_utc"].max()) + pd.Timedelta(seconds=1)
    clean_full = purge_mdp_transitions(mdp_df, horizon_cut)
    support_diag = _support_diagnostics(clean_full, raw_df=mdp_df)

    if len(clean_full) < 80:
        haz_fb = fit_monotone_injury_hazard(mdp_df, l2_reg=float(champ_rl_params.get("hazard_l2_reg", 8.0)))
        return {
            "available": False,
            "domain_gate_passed": False,
            "policy_mode": "CONSERVATIVE_RULE_FALLBACK",
            "reason": f"insufficient_purged_transitions ({len(clean_full)} < 80)",
            "support_diagnostics": support_diag,
            "candidate_params": dict(champ_rl_params),
            "fitted_artifact": {
                "policy_mode": "CONSERVATIVE_RULE_FALLBACK",
                "hazard_model": haz_fb,
                "pevi_model": None,
                "rl_params": dict(champ_rl_params),
            },
        }

    folds = build_purged_expanding_folds(
        clean_full["kickoff_utc"],
        n_folds=min(int(n_outer_folds), 4),
        min_train_fraction=0.40,
        min_train_rows=max(60, len(clean_full) // 3),
        embargo_days=0,  # Transition-level purging is enforced strictly by purge_mdp_transitions(val_start_utc)!
    )

    tunable_specs = list(rl_space.tunable_specs())
    inner_trials = max(4, min(int(n_trials), 8))

    # True 2-Level Nested Purged Walk-Forward CV: inner Optuna per outer fold -> single untouched outer evaluation!
    mb_dr_vals: List[np.ndarray] = []
    pevi_dr_vals: List[np.ndarray] = []
    beh_dr_vals: List[np.ndarray] = []
    block_ids: List[str] = []
    mb_ess_list: List[float] = []
    pevi_ess_list: List[float] = []
    mb_non_col: List[bool] = []
    pevi_non_col: List[bool] = []
    eff_maes: List[float] = []
    base_maes: List[float] = []
    aurocs: List[float] = []
    aurocs_m30: List[float] = []
    aurocs_inj: List[float] = []
    fold_rows: List[Dict[str, Any]] = []

    for fld in folds:
        tr_df = purge_mdp_transitions(mdp_df, fld.val_start_utc)
        va_df = clean_full.loc[list(fld.val_indices)].copy()
        if len(tr_df) < 50 or len(va_df) < 20:
            continue

        outer_fb = _build_rl_fold_bundle(tr_df, va_df, fld.fold_index, ctx_params, champ_rl_params)
        inner_fb = _build_inner_purged_bundle(tr_df, ctx_params, champ_rl_params)

        if inner_fb is not None and tunable_specs:
            def _inner_obj(params: Dict[str, Any], trial, _ifb=inner_fb) -> float:
                cand = {**champ_rl_params, **params}
                ev = _eval_single_fold_bundle(_ifb, cand)
                return float(ev["loss"]) + prior_anchor_penalty(params, tunable_specs, 0.04)

            fold_tuned, _ = run_optuna_study(
                study_name=f"{study_prefix}_rl_f{fld.fold_index}",
                specs=tunable_specs,
                champion_values=champ_rl_params,
                objective_fn=_inner_obj,
                n_trials=inner_trials,
                seed=seed + 31 * (fld.fold_index + 1),
                storage_url=None,  # Keep inner nested CV ephemeral & fast
                enable_slsqp_polish=False,
            )
            fold_rl = {**champ_rl_params, **fold_tuned}
        else:
            fold_rl = dict(champ_rl_params)

        ev_out = _eval_single_fold_bundle(outer_fb, fold_rl)
        ope_mb = ev_out["ope_mb"]
        ope_pevi = ev_out["ope_pevi"]
        ope_full = ev_out["ope_full"]

        mb_dr_vals.append(ope_mb["dr_row_vals"])
        pevi_dr_vals.append(ope_pevi["dr_row_vals"])
        beh_dr_vals.append(ope_full["dr_row_vals"])
        block_ids.extend(outer_fb["block_ids_va"])
        mb_ess_list.append(ope_mb["ess"])
        pevi_ess_list.append(ope_pevi["ess"])
        mb_non_col.append(ope_mb["non_collapsed"])
        pevi_non_col.append(ope_pevi["non_collapsed"])
        eff_maes.append(ev_out["eff_mae"])
        base_maes.append(ev_out["null_mae"])
        if ev_out["auroc"] is not None:
            aurocs.append(ev_out["auroc"])
        if ev_out["auroc_m30"] is not None:
            aurocs_m30.append(ev_out["auroc_m30"])
        if ev_out["auroc_inj"] is not None:
            aurocs_inj.append(ev_out["auroc_inj"])

        fold_rows.append(
            {
                "fold": outer_fb["fold_index"],
                "n_train_purged": outer_fb["n_tr"],
                "n_val": outer_fb["n_va"],
                "mbdp_v_sndr": ope_mb["v_sndr"],
                "mbdp_ess": ope_mb["ess"],
                "pevi_v_sndr": ope_pevi["v_sndr"],
                "pevi_ess": ope_pevi["ess"],
                "always_full_v_sndr": ope_full["v_sndr"],
                "effort_oos_mae": round(ev_out["eff_mae"], 4),
                "auroc": ev_out["auroc"],
                "played_30m_auroc": ev_out["auroc_m30"],
                "injury_only_auroc": ev_out["auroc_inj"],
            }
        )

    # Final deployable hyperparameter selection on an inner purged split of clean_full (logged to Optuna SQLite)
    final_inner_fb = _build_inner_purged_bundle(clean_full, ctx_params, champ_rl_params)
    if final_inner_fb is not None and tunable_specs:
        def _final_obj(params: Dict[str, Any], trial) -> float:
            cand = {**champ_rl_params, **params}
            ev = _eval_single_fold_bundle(final_inner_fb, cand)
            return float(ev["loss"]) + prior_anchor_penalty(params, tunable_specs, 0.04)

        best_tuned, study_meta = run_optuna_study(
            study_name=f"{study_prefix}_rl",
            specs=tunable_specs,
            champion_values=champ_rl_params,
            objective_fn=_final_obj,
            n_trials=max(4, min(int(n_trials), 16)),
            seed=seed,
            storage_url=storage_url,
            enable_slsqp_polish=False,
        )
        cand_rl = {**champ_rl_params, **best_tuned}
    else:
        cand_rl = dict(champ_rl_params)
        study_meta = {"n_trials": 0, "nested_cv": True}

    if not mb_dr_vals:
        cv_eval: Dict[str, Any] = {"valid": False}
    else:
        mb_all = np.concatenate(mb_dr_vals)
        pevi_all = np.concatenate(pevi_dr_vals)
        full_all = np.concatenate(beh_dr_vals)
        cv_eval = {
            "valid": True,
            "mb_dr_vals": mb_all,
            "pevi_dr_vals": pevi_all,
            "full_dr_vals": full_all,
            "block_ids": block_ids,
            "mb_v_sndr": round(float(np.mean(mb_all)), 5),
            "pevi_v_sndr": round(float(np.mean(pevi_all)), 5),
            "always_full_v_sndr": round(float(np.mean(full_all)), 5),
            "mb_ess_total": round(float(np.sum(mb_ess_list)), 2),
            "pevi_ess_total": round(float(np.sum(pevi_ess_list)), 2),
            "mb_non_collapsed": bool(all(mb_non_col)),
            "pevi_non_collapsed": bool(all(pevi_non_col)),
            "effort_oos_mae": round(float(np.mean(eff_maes)), 4),
            "effort_baseline_mae": round(float(np.mean(base_maes)), 4),
            "collapse_or_injury_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
            "played_30m_collapse_or_injury_auroc": round(float(np.mean(aurocs_m30)), 4) if aurocs_m30 else None,
            "new_injury_only_auroc": round(float(np.mean(aurocs_inj)), 4) if aurocs_inj else None,
            "fold_diagnostics": fold_rows,
        }

    # Fit deployable full-lake models (Banister-MDP hazard + PEVI-FQI) for L4 ModelCacheStore
    full_haz = fit_monotone_injury_hazard(clean_full, l2_reg=float(cand_rl.get("hazard_l2_reg", 8.0)))
    full_pevi = fit_joint_incremental_pevi_fqi(clean_full, ctx_params, cand_rl)

    # Paired block bootstrap on untouched outer-fold DR value gain over always-A3 comparator
    mb_boot = (
        paired_block_bootstrap_test(
            base_losses=-cv_eval["full_dr_vals"],
            cand_losses=-cv_eval["mb_dr_vals"],
            block_ids=cv_eval["block_ids"],
            n_bootstrap=int(bootstrap_samples),
            min_improvement=float(min_improvement),
            seed=seed + 501,
        )
        if cv_eval.get("valid")
        else {"available": False, "statistically_significant": False}
    )
    pevi_boot = (
        paired_block_bootstrap_test(
            base_losses=-cv_eval["full_dr_vals"],
            cand_losses=-cv_eval["pevi_dr_vals"],
            block_ids=cv_eval["block_ids"],
            n_bootstrap=int(bootstrap_samples),
            min_improvement=float(min_improvement),
            seed=seed + 502,
        )
        if cv_eval.get("valid")
        else {"available": False, "statistically_significant": False}
    )

    if mb_boot.get("mean_delta") is not None:
        mb_boot["mean_value_gain"] = round(-float(mb_boot["mean_delta"]), 5)
    if pevi_boot.get("mean_delta") is not None:
        pevi_boot["mean_value_gain"] = round(-float(pevi_boot["mean_delta"]), 5)

    # Determine active RL policy mode strictly via ESS >= 40 + non-collapse + predictive + OPE gates
    mb_pass = bool(
        cv_eval.get("valid")
        and cv_eval.get("mb_ess_total", 0.0) >= 40.0
        and cv_eval.get("mb_non_collapsed", False)
        and mb_boot.get("statistically_significant", False)
        and cv_eval.get("effort_oos_mae", 9.0) <= cv_eval.get("effort_baseline_mae", 0.0) + 0.02
    )
    pevi_pass = bool(
        cv_eval.get("valid")
        and cv_eval.get("pevi_ess_total", 0.0) >= 40.0
        and cv_eval.get("pevi_non_collapsed", False)
        and pevi_boot.get("statistically_significant", False)
        and bool(full_pevi.get("monotone_fatigue_verified", False))
        and cv_eval.get("effort_oos_mae", 9.0) <= cv_eval.get("effort_baseline_mae", 0.0) + 0.02
    )

    if mb_pass and (not pevi_pass or cv_eval["mb_v_sndr"] >= cv_eval["pevi_v_sndr"]):
        policy_mode = "OFFLINE_RL_MBDP_ACTIVE"
        gate_passed = True
    elif pevi_pass:
        policy_mode = "OFFLINE_RL_PEVI_ACTIVE"
        gate_passed = True
    else:
        policy_mode = "CONSERVATIVE_RULE_FALLBACK"
        gate_passed = False

    fitted_artifact = {
        "policy_mode": policy_mode,
        "hazard_model": full_haz,
        "pevi_model": full_pevi,
        "rl_params": cand_rl,
        "support_diagnostics": support_diag,
        "ope_summary": {
            "mb_v_sndr": cv_eval.get("mb_v_sndr"),
            "pevi_v_sndr": cv_eval.get("pevi_v_sndr"),
            "always_full_v_sndr": cv_eval.get("always_full_v_sndr"),
            "mb_ess_total": cv_eval.get("mb_ess_total"),
            "pevi_ess_total": cv_eval.get("pevi_ess_total"),
            "effort_oos_mae": cv_eval.get("effort_oos_mae"),
            "effort_baseline_mae": cv_eval.get("effort_baseline_mae"),
            "collapse_or_injury_auroc": cv_eval.get("collapse_or_injury_auroc"),
            "played_30m_collapse_or_injury_auroc": cv_eval.get("played_30m_collapse_or_injury_auroc"),
            "new_injury_only_auroc": cv_eval.get("new_injury_only_auroc"),
        },
    }

    return {
        "available": True,
        "policy_mode": policy_mode,
        "domain_gate_passed": gate_passed,
        "evaluation_protocol": "strict_purged_mdp_true_2level_nested_walk_forward_fqe_sndr",
        "support_diagnostics": support_diag,
        "ope_summary": fitted_artifact["ope_summary"],
        "bootstrap_mbdp_vs_full": mb_boot,
        "bootstrap_pevi_vs_full": pevi_boot,
        "nested_fold_diagnostics": cv_eval.get("fold_diagnostics", []),
        "stage_meta": study_meta,
        "candidate_params": cand_rl,
        "fitted_artifact": fitted_artifact,
    }
