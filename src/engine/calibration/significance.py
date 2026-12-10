from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def rps_3way(p_win: float, p_draw: float, p_loss: float, actual_outcome: str) -> float:
    """Ranked Probability Score (lower is better) for ordered 3-way football outcomes (W > D > L)."""
    o_w = 1.0 if actual_outcome == "W" else 0.0
    o_d = 1.0 if actual_outcome == "D" else 0.0
    cdf_p1 = float(p_win)
    cdf_p2 = float(p_win) + float(p_draw)
    cdf_o1 = o_w
    cdf_o2 = o_w + o_d
    return 0.5 * ((cdf_p1 - cdf_o1) ** 2 + (cdf_p2 - cdf_o2) ** 2)


def multiclass_logloss(p_win: float, p_draw: float, p_loss: float, actual_outcome: str) -> float:
    p_map = {"W": float(p_win), "D": float(p_draw), "L": float(p_loss)}
    p_true = max(min(p_map.get(actual_outcome, 1.0 / 3.0), 1.0), 1e-6)
    return -math.log(p_true)


def brier_3way(p_win: float, p_draw: float, p_loss: float, actual_outcome: str) -> float:
    o_w = 1.0 if actual_outcome == "W" else 0.0
    o_d = 1.0 if actual_outcome == "D" else 0.0
    o_l = 1.0 if actual_outcome == "L" else 0.0
    return ((float(p_win) - o_w) ** 2 + (float(p_draw) - o_d) ** 2 + (float(p_loss) - o_l) ** 2) / 3.0


def expected_calibration_error(probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 8) -> float:
    """Compute Expected Calibration Error (ECE) on binary predicted probabilities."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, max(int(n_bins), 2) + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == len(bins) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return round(float(ece), 5)


def paired_block_bootstrap_test(
    base_losses: Sequence[float],
    cand_losses: Sequence[float],
    block_ids: Sequence[Any],
    n_bootstrap: int = 800,
    min_improvement: float = 0.002,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired block-bootstrap significance test on loss differences `delta = cand_loss - base_loss`.
    Negative delta means candidate improved (lower loss) over champion.
    Resamples by matchday block so same-round correlations are respected.
    """
    b_arr = np.asarray(base_losses, dtype=float)
    c_arr = np.asarray(cand_losses, dtype=float)
    n = len(b_arr)
    if n < 5 or len(c_arr) != n:
        return {
            "available": False,
            "n_samples": int(n),
            "mean_base": round(float(b_arr.mean()), 5) if n else None,
            "mean_cand": round(float(c_arr.mean()), 5) if n else None,
            "mean_delta": 0.0,
            "ci90_low": 0.0,
            "ci90_high": 0.0,
            "prob_improved": 0.0,
            "meets_effect_size": False,
            "statistically_significant": False,
        }

    diffs = c_arr - b_arr
    obs_delta = float(diffs.mean())

    # Group row indices by block (e.g. matchday date)
    block_map: Dict[Any, List[int]] = {}
    for idx, blk in enumerate(block_ids):
        block_map.setdefault(blk, []).append(idx)
    blocks = [np.asarray(idxs, dtype=int) for idxs in block_map.values()]
    n_blocks = len(blocks)

    rng = np.random.default_rng(int(seed))
    boot_deltas = np.empty(max(int(n_bootstrap), 50), dtype=float)
    for b_i in range(len(boot_deltas)):
        sampled_blocks = rng.integers(0, n_blocks, size=n_blocks)
        sample_idx = np.concatenate([blocks[k] for k in sampled_blocks])
        boot_deltas[b_i] = float(diffs[sample_idx].mean())

    ci90_lo = float(np.quantile(boot_deltas, 0.05))
    ci90_hi = float(np.quantile(boot_deltas, 0.95))
    prob_improved = float((boot_deltas < 0.0).mean())
    meets_effect = obs_delta <= -float(min_improvement)
    # Strict one-sided 95% confidence criterion: observed effect >= threshold AND 95th percentile upper bound <= 0.0
    stat_sig = bool(meets_effect and ci90_hi <= 0.0 and prob_improved >= 0.90)

    return {
        "available": True,
        "n_samples": int(n),
        "n_blocks": int(n_blocks),
        "mean_base": round(float(b_arr.mean()), 5),
        "mean_cand": round(float(c_arr.mean()), 5),
        "mean_delta": round(obs_delta, 5),
        "ci90_low": round(ci90_lo, 5),
        "ci90_high": round(ci90_hi, 5),
        "prob_improved": round(prob_improved, 4),
        "min_improvement_threshold": float(min_improvement),
        "meets_effect_size": meets_effect,
        "statistically_significant": stat_sig,
    }


def evaluate_slice_non_degradation(
    eval_df: pd.DataFrame,
    base_loss_col: str,
    cand_loss_col: str,
    slice_specs: Dict[str, pd.Series],
    max_degradation: float = 0.015,
    min_slice_n: int = 8,
) -> Dict[str, Any]:
    """
    Verify that candidate parameters do NOT materially degrade any critical football slice
    (e.g., home/away, strong/weak opponents, short-rest vs normal-rest).
    """
    slices_report: Dict[str, Dict[str, Any]] = {}
    failed_slices: List[str] = []
    for name, mask in slice_specs.items():
        sub = eval_df[mask]
        n = int(len(sub))
        if n < int(min_slice_n):
            slices_report[name] = {"n": n, "status": "SKIPPED_SMALL_N"}
            continue
        b_m = float(sub[base_loss_col].mean())
        c_m = float(sub[cand_loss_col].mean())
        delta = c_m - b_m
        passed = delta <= float(max_degradation)
        if not passed:
            failed_slices.append(name)
        slices_report[name] = {
            "n": n,
            "base_loss": round(b_m, 5),
            "cand_loss": round(c_m, 5),
            "delta": round(delta, 5),
            "passed": passed,
        }
    return {
        "passed": len(failed_slices) == 0,
        "max_degradation_allowed": float(max_degradation),
        "failed_slices": failed_slices,
        "slices": slices_report,
    }
