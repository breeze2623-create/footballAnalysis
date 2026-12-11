from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.common.math_utils import clamp


TEMPO_BUCKETS_15M: tuple[str, ...] = ("01-15", "16-30", "31-45+", "46-60", "61-75", "76-90+")

# Unified symmetric GK shot-stopping shrinkage weight (Anti-Double-Counting Invariant #1)
GK_SHOT_STOPPING_SHRINK = 0.25
GK_MAX_DELTA = 0.25


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float = -0.06) -> float:
    """Mild Dixon-Coles low-score dependence correction for 0-0, 1-0, 0-1, 1-1."""
    if x == 0 and y == 0:
        return max(0.05, 1.0 - lam_x * lam_y * rho)
    if x == 0 and y == 1:
        return max(0.05, 1.0 + lam_x * rho)
    if x == 1 and y == 0:
        return max(0.05, 1.0 + lam_y * rho)
    if x == 1 and y == 1:
        return max(0.05, 1.0 - rho)
    return 1.0


def compute_poisson_scoreline_matrix(
    expected_npxg_for: float,
    expected_npxg_against: float,
    expected_finishing_edge: float = 0.0,
    expected_gk_prevented: Optional[float] = None,
    our_gk_goals_prevented_p90: Optional[float] = None,
    our_gk_ml_delta: float = 0.0,
    opp_gk_goals_prevented_p90: Optional[float] = None,
    penalty_rate_for: float = 0.11,
    penalty_rate_against: float = 0.11,
    rho: float = -0.06,
    max_goals: int = 7,
    sim_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pure numeric Dixon-Coles bivariate Poisson scoreline & market probability kernel.

    Anti-Double-Counting Invariant #1 (Unified Single GK Adjustment):
      - When `our_gk_goals_prevented_p90` is explicitly supplied, it REPLACES the legacy
        `-0.35 * expected_gk_prevented` term on `lam_ag` using unified shrinkage (`0.25`, clamped
        to `[-0.25, +0.25]`), and `opp_gk_goals_prevented_p90` applies symmetrically on `lam_for`.
      - When only legacy `expected_gk_prevented` is passed (backward compatibility), falls back
        cleanly to the V3.1 formula without stacking both terms.
    """
    sp = sim_params or {}
    eff_rho = float(sp.get("dixon_coles_rho", rho))
    eff_fin_shrink = float(sp.get("finishing_shrink", 0.35))
    eff_gk_shrink = float(sp.get("gk_shot_stopping_shrink", GK_SHOT_STOPPING_SHRINK))
    eff_pen_for = float(sp.get("penalty_rate_for", penalty_rate_for))
    eff_pen_ag = float(sp.get("penalty_rate_against", penalty_rate_against))
    eff_temp = max(float(sp.get("prob_temperature", 1.0)), 0.5)

    fin_adj = clamp(eff_fin_shrink * float(expected_finishing_edge), -0.35, 0.35)

    # Symmetric GK shot-stopping adjustment (SINGLE site — never double-counted)
    if our_gk_goals_prevented_p90 is not None:
        our_gk_effective = float(our_gk_goals_prevented_p90) + float(our_gk_ml_delta)
        our_gk_adj = clamp(eff_gk_shrink * our_gk_effective, -GK_MAX_DELTA, GK_MAX_DELTA)
        gk_mode = "unified_symmetric_starting_gk"
    elif expected_gk_prevented is not None:
        our_gk_adj = clamp(0.35 * float(expected_gk_prevented), -0.35, 0.35)
        gk_mode = "legacy_expected_gk_prevented"
    else:
        our_gk_adj = 0.0
        gk_mode = "none"

    opp_gk_adj = (
        clamp(eff_gk_shrink * float(opp_gk_goals_prevented_p90), -GK_MAX_DELTA, GK_MAX_DELTA)
        if opp_gk_goals_prevented_p90 is not None
        else 0.0
    )

    lam_for = clamp(
        float(expected_npxg_for) + eff_pen_for + fin_adj - opp_gk_adj,
        0.20,
        4.50,
    )
    lam_ag = clamp(
        float(expected_npxg_against) + eff_pen_ag - our_gk_adj,
        0.20,
        4.50,
    )

    grid: List[List[float]] = []
    total_p = 0.0
    for i in range(max_goals + 1):
        row_p: List[float] = []
        pi = poisson_pmf(i, lam_for)
        for j in range(max_goals + 1):
            p = pi * poisson_pmf(j, lam_ag) * dixon_coles_tau(i, j, lam_for, lam_ag, rho=eff_rho)
            row_p.append(p)
            total_p += p
        grid.append(row_p)

    norm = max(total_p, 1e-12)
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            grid[i][j] /= norm

    # Optional calibrated temperature scaling (exact identity when prob_temperature == 1.0)
    if abs(eff_temp - 1.0) > 1e-6:
        inv_t = 1.0 / eff_temp
        t_sum = 0.0
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                grid[i][j] = max(grid[i][j], 1e-12) ** inv_t
                t_sum += grid[i][j]
        t_norm = max(t_sum, 1e-12)
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                grid[i][j] /= t_norm

    win_p = draw_p = loss_p = 0.0
    over25_p = btts_p = cs_for_p = cs_ag_p = 0.0
    all_scores: List[Dict[str, Any]] = []

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = grid[i][j]
            if i > j:
                win_p += p
                out = "W"
            elif i == j:
                draw_p += p
                out = "D"
            else:
                loss_p += p
                out = "L"
            if (i + j) >= 3:
                over25_p += p
            if i >= 1 and j >= 1:
                btts_p += p
            if j == 0:
                cs_for_p += p
            if i == 0:
                cs_ag_p += p
            all_scores.append(
                {
                    "score": f"{i}-{j}",
                    "goals_for": i,
                    "goals_against": j,
                    "prob": round(p, 4),
                    "prob_pct": round(p * 100.0, 1),
                    "outcome": out,
                }
            )

    all_scores.sort(
        key=lambda x: (-x["prob"], abs(x["goals_for"] - x["goals_against"]), x["goals_for"] + x["goals_against"])
    )
    for rank_idx, sc in enumerate(all_scores, 1):
        sc["rank"] = rank_idx
    top_scorelines = all_scores[:6]

    matrix_5x5: List[List[float]] = [[0.0 for _ in range(5)] for _ in range(5)]
    for i in range(max_goals + 1):
        bi = min(i, 4)
        for j in range(max_goals + 1):
            bj = min(j, 4)
            matrix_5x5[bi][bj] += grid[i][j]
    matrix_5x5 = [[round(v, 4) for v in row] for row in matrix_5x5]

    w_pct = round(win_p * 100.0, 1)
    d_pct = round(draw_p * 100.0, 1)
    l_pct = round(100.0 - w_pct - d_pct, 1)

    return {
        "model": f"Deterministic Bivariate Poisson + Dixon-Coles (rho={eff_rho:.2f})",
        "lambda_goals_for": round(lam_for, 3),
        "lambda_goals_against": round(lam_ag, 3),
        "expected_total_goals": round(lam_for + lam_ag, 2),
        "gk_adjustment_audit": {
            "mode": gk_mode,
            "our_gk_lambda_delta": round(-our_gk_adj, 4),
            "opp_gk_lambda_delta": round(-opp_gk_adj, 4),
            "finishing_lambda_delta": round(fin_adj, 4),
        },
        "outcome_probs": {
            "win": round(win_p, 4),
            "draw": round(draw_p, 4),
            "loss": round(loss_p, 4),
            "win_pct": w_pct,
            "draw_pct": d_pct,
            "loss_pct": l_pct,
        },
        "markets": {
            "over_2_5_pct": round(over25_p * 100.0, 1),
            "under_2_5_pct": round((1.0 - over25_p) * 100.0, 1),
            "btts_pct": round(btts_p * 100.0, 1),
            "clean_sheet_for_pct": round(cs_for_p * 100.0, 1),
            "clean_sheet_against_pct": round(cs_ag_p * 100.0, 1),
        },
        "top_scorelines": top_scorelines,
        "matrix_5x5": matrix_5x5,
        "matrix_labels": ["0", "1", "2", "3", "4+"],
        "_all_scorelines_lookup": {
            s["score"]: {"rank": s["rank"], "prob_pct": s["prob_pct"], "outcome": s["outcome"]}
            for s in all_scores
        },
    }


def _normalize_tempo_weights(raw_weights: Optional[Sequence[float]]) -> np.ndarray:
    """Normalize 6-bucket 15-minute tempo weights cleanly with smooth uniform prior shrinkage."""
    uniform = np.full(6, 1.0 / 6.0, dtype=float)
    if not raw_weights or len(raw_weights) != 6:
        return uniform
    arr = np.array([max(float(v), 0.0) for v in raw_weights], dtype=float)
    total = float(arr.sum())
    if total <= 1e-9:
        return uniform
    empirical = arr / total
    # Blend 65% empirical / 35% uniform so small-sample empty buckets never lock probability to 0
    blended = 0.65 * empirical + 0.35 * uniform
    return blended / blended.sum()


def compute_mc_timeline_15m(
    lam_for: float,
    lam_ag: float,
    our_tempo_weights: Optional[Sequence[float]] = None,
    opp_tempo_weights: Optional[Sequence[float]] = None,
    n_sims: int = 8000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Deterministic 6-segment (15-minute bucket) Monte Carlo match timeline simulation.
    Restores and generalizes the PR #4 15-minute tempo timeline engine cleanly inside `src/engine/simulation/`.
    """
    w_for = _normalize_tempo_weights(our_tempo_weights)
    w_ag = _normalize_tempo_weights(opp_tempo_weights)

    lam_f_seg = np.maximum(float(lam_for) * w_for, 1e-4)
    lam_a_seg = np.maximum(float(lam_ag) * w_ag, 1e-4)

    rng = np.random.default_rng(int(seed))
    gf = rng.poisson(lam_f_seg, size=(int(n_sims), 6))
    ga = rng.poisson(lam_a_seg, size=(int(n_sims), 6))

    cum_f = np.cumsum(gf, axis=1)
    cum_a = np.cumsum(ga, axis=1)

    ht_diff = cum_f[:, 2] - cum_a[:, 2]
    m60_diff = cum_f[:, 3] - cum_a[:, 3]
    ft_diff = cum_f[:, 5] - cum_a[:, 5]

    # First goal timing & side
    any_goal = (gf + ga) > 0
    has_goal = any_goal.any(axis=1)
    first_bucket_idx = np.argmax(any_goal, axis=1)
    first_goal_by_30 = float(((first_bucket_idx <= 1) & has_goal).mean())
    first_goal_after_60 = float(((first_bucket_idx >= 4) & has_goal).mean())
    goalless_prob = float((~has_goal).mean())

    # Conditional 2nd-half / post-60m state transitions
    trail_at_ht = ht_diff < 0
    comeback_from_ht_trail = (
        float((ft_diff[trail_at_ht] >= 0).mean()) if trail_at_ht.sum() >= 20 else 0.0
    )
    lead_at_60 = m60_diff > 0
    hold_lead_from_60 = (
        float((ft_diff[lead_at_60] > 0).mean()) if lead_at_60.sum() >= 20 else 0.0
    )
    draw_at_60 = m60_diff == 0
    late_decider_from_60_draw = (
        float((ft_diff[draw_at_60] != 0).mean()) if draw_at_60.sum() >= 20 else 0.0
    )
    late_goal_76_90 = float(((gf[:, 5] + ga[:, 5]) > 0).mean())

    segment_profile: List[Dict[str, Any]] = []
    zeros_sim = np.zeros(int(n_sims), dtype=int)
    for idx, bucket in enumerate(TEMPO_BUCKETS_15M):
        gd_start = zeros_sim if idx == 0 else (cum_f[:, idx - 1] - cum_a[:, idx - 1])
        gd_end = cum_f[:, idx] - cum_a[:, idx]
        p_l2 = 0.5 * (float((gd_start >= 2).mean()) + float((gd_end >= 2).mean()))
        p_l1 = 0.5 * (float((gd_start == 1).mean()) + float((gd_end == 1).mean()))
        p_dr = 0.5 * (float((gd_start == 0).mean()) + float((gd_end == 0).mean()))
        p_t1 = 0.5 * (float((gd_start == -1).mean()) + float((gd_end == -1).mean()))
        p_t2 = 0.5 * (float((gd_start <= -2).mean()) + float((gd_end <= -2).mean()))
        segment_profile.append(
            {
                "bucket": bucket,
                "expected_goals_for": round(float(lam_f_seg[idx]), 3),
                "expected_goals_against": round(float(lam_a_seg[idx]), 3),
                "net_expected_goals": round(float(lam_f_seg[idx] - lam_a_seg[idx]), 3),
                "our_share_pct": round(float(w_for[idx] * 100.0), 1),
                "opp_share_pct": round(float(w_ag[idx] * 100.0), 1),
                "goal_prob_pct": round(float(((gf[:, idx] + ga[:, idx]) > 0).mean() * 100.0), 1),
                "p_lead2_plus": round(p_l2, 4),
                "p_lead1": round(p_l1, 4),
                "p_draw": round(p_dr, 4),
                "p_trail1": round(p_t1, 4),
                "p_trail2_plus": round(p_t2, 4),
                "entry_gd_mean": round(float(gd_start.mean()), 4),
            }
        )

    peak_our_idx = int(np.argmax(lam_f_seg))
    peak_opp_idx = int(np.argmax(lam_a_seg))

    return {
        "n_sims": int(n_sims),
        "seed": int(seed),
        "segments_15m": segment_profile,
        "bins": segment_profile,
        "peak_our_window": TEMPO_BUCKETS_15M[peak_our_idx],
        "peak_opp_window": TEMPO_BUCKETS_15M[peak_opp_idx],
        "halftime_state_pct": {
            "lead": round(float((ht_diff > 0).mean() * 100.0), 1),
            "draw": round(float((ht_diff == 0).mean() * 100.0), 1),
            "trail": round(float((ht_diff < 0).mean() * 100.0), 1),
        },
        "minute_60_state_pct": {
            "lead": round(float((m60_diff > 0).mean() * 100.0), 1),
            "draw": round(float((m60_diff == 0).mean() * 100.0), 1),
            "trail": round(float((m60_diff < 0).mean() * 100.0), 1),
        },
        "key_transition_probs_pct": {
            "first_goal_by_30m": round(first_goal_by_30 * 100.0, 1),
            "first_goal_after_60m": round(first_goal_after_60 * 100.0, 1),
            "goalless_ft": round(goalless_prob * 100.0, 1),
            "late_goal_76_90m": round(late_goal_76_90 * 100.0, 1),
            "comeback_or_draw_if_trailing_ht": round(comeback_from_ht_trail * 100.0, 1),
            "hold_win_if_leading_60m": round(hold_lead_from_60 * 100.0, 1),
            "late_decider_if_level_60m": round(late_decider_from_60_draw * 100.0, 1),
        },
    }
