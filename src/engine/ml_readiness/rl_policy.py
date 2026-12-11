from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np


RL_ACTIONS: Tuple[str, ...] = (
    "A0_REST",
    "A1_BENCH_SUB",
    "A2_STARTER_TACTICAL_CAP",
    "A3_STARTER_FULL",
)
ACTION_TO_IDX: Dict[str, int] = {a: i for i, a in enumerate(RL_ACTIONS)}
ACTION_NOMINAL_MINS: Dict[str, float] = {
    "A0_REST": 0.0,
    "A1_BENCH_SUB": 25.0,
    "A2_STARTER_TACTICAL_CAP": 62.0,
    "A3_STARTER_FULL": 90.0,
}

# State basis phi(s): [1, atl/100, acwr_excess, short_rest_pen, age_x_atl, c_sched, neg_effort_mu, fresh_deficit]
# Fatigue-risk indices (1, 2, 3, 4, 6, 7) MUST satisfy delta_1, delta_2, delta_3 <= 0 across actions A0 -> A3!
_PHI_DIM = 8
_FATIGUE_FEATURE_INDICES: Tuple[int, ...] = (1, 2, 3, 4, 6, 7)
_HAZARD_PRIOR_WEIGHTS = np.array([-3.65, 0.55, 0.75, 0.45, 0.35, 0.75], dtype=float)


def build_rl_state_features(
    atl_eq: np.ndarray,
    acwr: np.ndarray,
    rest_hours: np.ndarray,
    age: np.ndarray,
    c_sched: np.ndarray,
    effort_mu: np.ndarray,
    freshness: np.ndarray,
) -> np.ndarray:
    """Build compact 8-dimensional physiological state basis phi(s) for PEVI-FQI & FQE."""
    n = len(atl_eq)
    atl_n = np.clip(atl_eq / 100.0, 0.0, 2.5)
    acwr_ex = np.clip(acwr - 1.15, 0.0, 1.5)
    short_rest = np.clip((96.0 - rest_hours) / 48.0, 0.0, 1.5)
    age_atl = np.clip((age - 26.0) / 10.0, 0.0, 1.8) * atl_n
    cs = np.clip(c_sched, 0.0, 1.0)
    neg_mu = np.clip(-effort_mu, 0.0, 2.5)
    f_def = np.clip((75.0 - freshness) / 50.0, 0.0, 1.5)
    return np.column_stack([np.ones(n, dtype=float), atl_n, acwr_ex, short_rest, age_atl, cs, neg_mu, f_def])


def _hazard_features(
    atl_eq: np.ndarray,
    acwr: np.ndarray,
    rest_hours: np.ndarray,
    age: np.ndarray,
    action_mins: np.ndarray,
) -> np.ndarray:
    atl_n = np.clip(atl_eq / 100.0, 0.0, 2.5)
    acwr_ex = np.clip(acwr - 1.15, 0.0, 1.5)
    short_r = np.clip((96.0 - rest_hours) / 48.0, 0.0, 1.5)
    age_atl = np.clip((age - 26.0) / 10.0, 0.0, 1.8) * atl_n
    m_frac = np.clip(action_mins / 90.0, 0.0, 1.35)
    return np.column_stack([np.ones(len(atl_n)), atl_n, acwr_ex, short_r, age_atl, m_frac])


def predict_hazard_prob(
    hazard_weights: Sequence[float],
    atl_eq: float,
    acwr: float,
    rest_hours: float,
    age: float,
    action_mins: float,
) -> float:
    w = np.asarray(hazard_weights, dtype=float)
    x = _hazard_features(
        np.array([atl_eq]), np.array([acwr]), np.array([rest_hours]), np.array([age]), np.array([action_mins])
    )[0]
    z = float(np.clip(np.dot(x, w), -18.0, 18.0))
    return float(1.0 / (1.0 + math.exp(-z)))


def predict_hazard_prob_batch(
    hazard_weights: Sequence[float],
    atl_eq: np.ndarray,
    acwr: np.ndarray,
    rest_hours: np.ndarray,
    age: np.ndarray,
    action_mins: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy injury hazard probability matching `predict_hazard_prob` exactly."""
    w = np.asarray(hazard_weights, dtype=float)
    X = _hazard_features(atl_eq, acwr, rest_hours, age, action_mins)
    z = np.clip(X @ w, -18.0, 18.0)
    return 1.0 / (1.0 + np.exp(-z))


def banister_step(
    atl_eq: float,
    ctl_eq: float,
    action_mins: float,
    delta_days: float,
    effort_mu: float = 0.0,
    role_metabolic: float = 1.0,
) -> Tuple[float, float, float, float, float]:
    """Exact analytical Banister physiological state transition (zero transition noise)."""
    eq_load = max(float(action_mins), 0.0) * max(float(role_metabolic), 0.3)
    d = max(float(delta_days), 1.0)
    n_atl = (float(atl_eq) + eq_load) * math.exp(-d / 7.0)
    n_ctl = max((float(ctl_eq) + eq_load / 4.0) * math.exp(-d / 28.0), 10.0)
    n_acwr = float(np.clip(n_atl / max(n_ctl, 10.0), 0.2, 2.8))
    n_mu = float(effort_mu) * math.exp(-d / 10.0) * (0.65 if action_mins <= 5.0 else 0.92)
    n_fresh = float(np.clip(100.0 - 0.35 * n_atl - 14.0 * max(n_acwr - 1.25, 0.0) + 6.0 * min(n_mu, 0.0), 5.0, 100.0))
    return n_atl, n_ctl, n_acwr, n_fresh, n_mu


def simulate_counterfactual_freshness(
    atl_eq: float,
    ctl_eq: float,
    hours_to_next: float,
    effort_mu: float = 0.0,
    role_metabolic: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """
    Pass-0 counterfactual next-match freshness projection table for 0m / 30m / 60m / 90m played today
    followed by `hours_to_next` recovery hours.
    """
    d_days = max(float(hours_to_next or 120.0) / 24.0, 1.5)
    out: Dict[str, Dict[str, float]] = {}
    for m_label, m_val in (("0m", 0.0), ("30m", 30.0), ("60m", 60.0), ("90m", 90.0)):
        n_atl, n_ctl, n_acwr, n_fresh, n_mu = banister_step(
            atl_eq, ctl_eq, m_val, d_days, effort_mu=effort_mu, role_metabolic=role_metabolic
        )
        out[m_label] = {
            "minutes_today": m_val,
            "next_atl_eq": round(n_atl, 1),
            "next_acwr": round(n_acwr, 2),
            "next_freshness": round(n_fresh, 1),
            "next_effort_mu": round(n_mu, 2),
        }
    return out


def evaluate_banister_mdp_q_base(
    atl_eq: float,
    ctl_eq: float,
    acwr: float,
    rest_hours: float,
    age: float,
    effort_mu: float,
    hours_to_next: float,
    u_curr: float,
    u_next: float,
    hazard_weights: Sequence[float],
    rl_params: Mapping[str, Any],
    *,
    role_metabolic: float = 1.0,
) -> Dict[str, float]:
    """
    Model-Based Offline RL — Banister-MDP 2-step finite-horizon Backward Value Iteration.
    Strictly runs in Pass 0 using neutral fixed `vorp_replacement_baseline = 0.85` (zero Engine 3.5 dep!).
    """
    gamma = float(rl_params.get("fqi_gamma", 0.72))
    r_rep = float(rl_params.get("vorp_replacement_baseline", 0.85))
    c_col = float(rl_params.get("rl_reward_collapse_pen", 0.35))
    c_inj = float(rl_params.get("rl_reward_injury_pen", 1.20))

    d1 = max(float(hours_to_next or 120.0) / 24.0, 1.5)
    g1 = gamma ** (d1 / 5.0)
    u1_w = 0.75 + 0.50 * float(np.clip(u_curr, 0.0, 1.0))
    u2_w = 0.75 + 0.50 * float(np.clip(u_next, 0.0, 1.0))

    def _imm_reward(s_atl: float, s_acwr: float, s_rest: float, s_mu: float, a_mins: float, u_w: float) -> Tuple[float, float]:
        p_inj = predict_hazard_prob(hazard_weights, s_atl, s_acwr, s_rest, age, a_mins)
        p_inj_0 = predict_hazard_prob(hazard_weights, s_atl, s_acwr, s_rest, age, 0.0)
        delta_p_inj = max(p_inj - p_inj_0, 0.0)
        m_frac = max(float(a_mins), 0.0) / 90.0
        load_pen = 0.0055 * max(s_atl - 55.0, 0.0) + 0.35 * max(s_acwr - 1.20, 0.0) + 0.16 * max((96.0 - s_rest) / 48.0, 0.0)
        exp_motor = -load_pen + 0.35 * min(s_mu, 0.0)
        z_col = (
            -4.2
            + 0.028 * max(s_atl - 75.0, 0.0)
            + 1.65 * max(s_acwr - 1.22, 0.0)
            + 1.35 * max(-s_mu - 0.45, 0.0)
            + 0.45 * max((84.0 - s_rest) / 48.0, 0.0)
            + 0.35 * max((age - 29.0) / 8.0, 0.0)
            + 0.95 * m_frac
        )
        p_col = m_frac * (1.0 / (1.0 + math.exp(-float(np.clip(z_col, -12.0, 12.0))))) if m_frac > 0.0 else 0.0
        val_play = m_frac * u_w * ((1.0 - r_rep) + 0.18 * exp_motor)
        r_exp = val_play - c_col * p_col - c_inj * delta_p_inj
        return float(r_exp), float(p_inj)

    q_out: Dict[str, float] = {}
    for act in RL_ACTIONS:
        m1 = ACTION_NOMINAL_MINS[act]
        r1, p_inj1 = _imm_reward(atl_eq, acwr, rest_hours, effort_mu, m1, u1_w)
        n_atl, n_ctl, n_acwr, _, n_mu = banister_step(
            atl_eq, ctl_eq, m1, d1, effort_mu=effort_mu, role_metabolic=role_metabolic
        )
        v_next = max(_imm_reward(n_atl, n_acwr, d1 * 24.0, n_mu, ACTION_NOMINAL_MINS[a2], u2_w)[0] for a2 in RL_ACTIONS)
        q_val = r1 + g1 * (1.0 - p_inj1) * v_next
        q_out[act] = round(float(q_val), 5)
    return q_out


def evaluate_banister_mdp_q_base_batch(
    atl_eq: np.ndarray,
    ctl_eq: np.ndarray,
    acwr: np.ndarray,
    rest_hours: np.ndarray,
    age: np.ndarray,
    effort_mu: np.ndarray,
    hours_to_next: np.ndarray,
    u_curr: np.ndarray,
    u_next: np.ndarray,
    hazard_weights: Sequence[float],
    rl_params: Mapping[str, Any],
    *,
    role_metabolic: float = 1.0,
) -> np.ndarray:
    """Vectorized NumPy Banister-MDP 2-step backward DP returning shape (N, 4) Q-values."""
    n = len(atl_eq)
    if n == 0:
        return np.zeros((0, 4), dtype=float)
    gamma = float(rl_params.get("fqi_gamma", 0.72))
    r_rep = float(rl_params.get("vorp_replacement_baseline", 0.85))
    c_col = float(rl_params.get("rl_reward_collapse_pen", 0.35))
    c_inj = float(rl_params.get("rl_reward_injury_pen", 1.20))

    h_clean = np.where(np.isfinite(hours_to_next) & (hours_to_next > 0.0), hours_to_next, 120.0)
    d1 = np.maximum(h_clean / 24.0, 1.5)
    g1 = np.power(gamma, d1 / 5.0)
    u1_w = 0.75 + 0.50 * np.clip(u_curr, 0.0, 1.0)
    u2_w = 0.75 + 0.50 * np.clip(u_next, 0.0, 1.0)
    exp_d7 = np.exp(-d1 / 7.0)
    exp_d28 = np.exp(-d1 / 28.0)
    exp_d10 = np.exp(-d1 / 10.0)
    rm_eff = max(float(role_metabolic), 0.3)

    zeros_n = np.zeros(n, dtype=float)

    def _imm_batch(
        s_atl: np.ndarray, s_acwr: np.ndarray, s_rest: np.ndarray, s_mu: np.ndarray, a_mins: float, u_w: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        m_arr = np.full(n, float(a_mins), dtype=float)
        p_inj = predict_hazard_prob_batch(hazard_weights, s_atl, s_acwr, s_rest, age, m_arr)
        p_inj_0 = predict_hazard_prob_batch(hazard_weights, s_atl, s_acwr, s_rest, age, zeros_n)
        delta_p_inj = np.maximum(p_inj - p_inj_0, 0.0)
        m_frac = max(float(a_mins), 0.0) / 90.0
        load_pen = (
            0.0055 * np.maximum(s_atl - 55.0, 0.0)
            + 0.35 * np.maximum(s_acwr - 1.20, 0.0)
            + 0.16 * np.maximum((96.0 - s_rest) / 48.0, 0.0)
        )
        exp_motor = -load_pen + 0.35 * np.minimum(s_mu, 0.0)
        if m_frac > 0.0:
            z_col = (
                -4.2
                + 0.028 * np.maximum(s_atl - 75.0, 0.0)
                + 1.65 * np.maximum(s_acwr - 1.22, 0.0)
                + 1.35 * np.maximum(-s_mu - 0.45, 0.0)
                + 0.45 * np.maximum((84.0 - s_rest) / 48.0, 0.0)
                + 0.35 * np.maximum((age - 29.0) / 8.0, 0.0)
                + 0.95 * m_frac
            )
            p_col = m_frac * (1.0 / (1.0 + np.exp(-np.clip(z_col, -12.0, 12.0))))
        else:
            p_col = np.zeros(n, dtype=float)
        val_play = m_frac * u_w * ((1.0 - r_rep) + 0.18 * exp_motor)
        return val_play - c_col * p_col - c_inj * delta_p_inj, p_inj

    q_mat = np.zeros((n, 4), dtype=float)
    rest_next = d1 * 24.0
    for k, act in enumerate(RL_ACTIONS):
        m1 = ACTION_NOMINAL_MINS[act]
        r1, p_inj1 = _imm_batch(atl_eq, acwr, rest_hours, effort_mu, m1, u1_w)
        eq_load = max(m1, 0.0) * rm_eff
        n_atl = (atl_eq + eq_load) * exp_d7
        n_ctl = np.maximum((ctl_eq + eq_load / 4.0) * exp_d28, 10.0)
        n_acwr = np.clip(n_atl / np.maximum(n_ctl, 10.0), 0.2, 2.8)
        n_mu = effort_mu * exp_d10 * (0.65 if m1 <= 5.0 else 0.92)
        v_next = np.full(n, -1e9, dtype=float)
        for a2 in RL_ACTIONS:
            r2, _ = _imm_batch(n_atl, n_acwr, rest_next, n_mu, ACTION_NOMINAL_MINS[a2], u2_w)
            v_next = np.maximum(v_next, r2)
        q_mat[:, k] = np.round(r1 + g1 * (1.0 - p_inj1) * v_next, 5)
    return q_mat


def evaluate_pevi_q_base_matrix(
    phi_s: np.ndarray,
    pevi_model: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate clipped pessimistic Q^PEVI(s, a) matrix of shape (N, 4)."""
    q_min, q_max = pevi_model.get("q_bounds", [-4.3, 2.2])
    beta_pess = float(pevi_model.get("beta_pess", 0.25))
    n = len(phi_s)
    out = np.zeros((n, 4), dtype=float)
    for k, act in enumerate(RL_ACTIONS):
        th = np.asarray(pevi_model["theta_by_action"][act], dtype=float)
        s_inv = np.asarray(pevi_model["sigma_inv_by_action"][act], dtype=float)
        quad = np.einsum("ij,jk,ik->i", phi_s, s_inv, phi_s)
        out[:, k] = np.clip(phi_s @ th - beta_pess * np.sqrt(np.maximum(quad, 0.0)), q_min, q_max)
    return out


def evaluate_pevi_q_base_single(
    atl_eq: float,
    acwr: float,
    rest_hours: float,
    age: float,
    c_sched: float,
    effort_mu: float,
    freshness: float,
    pevi_model: Mapping[str, Any],
) -> Dict[str, float]:
    phi = build_rl_state_features(
        np.array([atl_eq]), np.array([acwr]), np.array([rest_hours]),
        np.array([age]), np.array([c_sched]), np.array([effort_mu]), np.array([freshness]),
    )
    qm = evaluate_pevi_q_base_matrix(phi, pevi_model)[0]
    return {act: round(float(qm[k]), 5) for k, act in enumerate(RL_ACTIONS)}
