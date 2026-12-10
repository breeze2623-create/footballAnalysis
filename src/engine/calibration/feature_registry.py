from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.common.math_utils import clamp
from src.engine.calibration.cv_splitter import PurgedFold
from src.engine.calibration.optimizer import (
    evaluate_match_probabilities,
    predict_match_panel_expectations,
    summarize_match_eval,
)
from src.engine.calibration.significance import paired_block_bootstrap_test, rps_3way


@dataclass(frozen=True)
class FeatureGroupSpec:
    """Declarative metadata for a causal ML feature group in Engine 4."""

    group_id: str
    tier: int  # 1 = Hard Causal, 2 = EB-Shrunk Structural Residual, 3 = Ablation-Gated Conditional
    columns: Tuple[str, ...]
    description: str
    strictly_causal_prior_only: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "tier": int(self.tier),
            "columns": list(self.columns),
            "description": self.description,
            "strictly_causal_prior_only": bool(self.strictly_causal_prior_only),
        }


FEATURE_GROUPS: Tuple[FeatureGroupSpec, ...] = (
    # Tier 1: Hard Causal Constraints
    FeatureGroupSpec(
        group_id="baseline_eb",
        tier=1,
        columns=("home_prior_npxg_for", "home_prior_npxg_ag", "away_prior_npxg_for", "away_prior_npxg_ag"),
        description="Empirical-Bayes shrunk prior NPxG attack/defense baselines",
    ),
    FeatureGroupSpec(
        group_id="schedule_fatigue",
        tier=1,
        columns=("home_rest_hours", "away_rest_hours", "rest_diff_hours", "home_prev_et_num", "home_prev_red_mins", "home_prev_low_poss_num"),
        description="Prior rest gap, extra time, red card, and possession-chasing fatigue signals",
    ),
    FeatureGroupSpec(
        group_id="availability_personnel_gap",
        tier=1,
        columns=("home_unavail_count", "away_unavail_count", "unavail_diff"),
        description="Strictly causal prior unavailability and recent injury-sub-out gap",
    ),
    FeatureGroupSpec(
        group_id="home_away_venue_splits",
        tier=1,
        columns=("home_venue_npxg_for_delta", "home_venue_npxg_ag_delta", "away_venue_npxg_for_delta", "away_venue_npxg_ag_delta"),
        description="EB-shrunk team-specific home vs away NPxG split differentials",
    ),
    # Tier 2: EB-Shrunk Structural Residuals
    FeatureGroupSpec(
        group_id="tactical_1d_residual",
        tier=2,
        columns=("tact_fam_raw_att", "tact_fam_raw_def"),
        description="1D formation-family tactical residual adaptation",
    ),
    FeatureGroupSpec(
        group_id="half_momentum_quality",
        tier=2,
        columns=(
            "home_prior_big_chances_pm",
            "away_prior_big_chances_pm",
            "home_prior_big_chances_against_pm",
            "away_prior_big_chances_against_pm",
            "home_prior_box_shot_share",
            "away_prior_box_shot_share",
            "home_prior_h2_xg_shift",
            "away_prior_h2_xg_shift",
            "home_prior_h2_xg_against_shift",
            "away_prior_h2_xg_against_shift",
            "home_prior_late_momentum",
            "away_prior_late_momentum",
        ),
        description="Causal prior offensive/defensive big chances, box-shot share, H2 xG shifts, and 75-90m momentum",
    ),
    FeatureGroupSpec(
        group_id="referee_penalty_strictness",
        tier=2,
        columns=("ref_avg_penalties", "ref_avg_yellows"),
        description="Strictly causal expanding EB-shrunk referee penalty and card strictness (< kickoff)",
    ),
    FeatureGroupSpec(
        group_id="squad_market_value_gap",
        tier=2,
        columns=("prior_starter_mv_log_ratio",),
        description="Strictly causal prior average starting-XI market value log ratio",
    ),
    FeatureGroupSpec(
        group_id="gk_and_finishing_quality",
        tier=2,
        columns=("home_finishing_edge", "away_finishing_edge", "home_gk_team_prev", "away_gk_team_prev"),
        description="Causal finishing quality (xGOT - xG) and goalkeeper goals prevented",
    ),
    # Tier 3: Ablation-Gated Conditional Signals
    FeatureGroupSpec(
        group_id="weather_climate",
        tier=3,
        columns=("match_temperature", "match_precipitation", "match_wind_speed"),
        description="Pre-match stadium temperature, precipitation, and wind speed",
    ),
)

# Undated scrape-time diagnostics — NEVER permitted inside historical causal ML feature matrices
NON_CAUSAL_DIAGNOSTIC_COLUMNS: Tuple[str, ...] = (
    "home_squad_churn_ratio",
    "away_squad_churn_ratio",
)

# Strictly benchmark-only columns — NEVER permitted inside ML feature matrices
MARKET_BENCHMARK_COLUMNS: Tuple[str, ...] = (
    "odds_implied_p_home",
    "odds_implied_p_draw",
    "odds_implied_p_away",
)


def get_feature_groups_by_tier(max_tier: int = 3) -> List[FeatureGroupSpec]:
    return [g for g in FEATURE_GROUPS if g.tier <= int(max_tier)]


def get_feature_columns_for_tiers(tiers: Sequence[int]) -> List[str]:
    tset = set(int(t) for t in tiers)
    blocked = set(MARKET_BENCHMARK_COLUMNS) | set(NON_CAUSAL_DIAGNOSTIC_COLUMNS)
    cols: List[str] = []
    for g in FEATURE_GROUPS:
        if g.tier in tset:
            for c in g.columns:
                if c not in blocked and c not in cols:
                    cols.append(c)
    return cols


def _prepare_numeric_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    blocked = set(MARKET_BENCHMARK_COLUMNS) | set(NON_CAUSAL_DIAGNOSTIC_COLUMNS)
    avail_cols = [c for c in cols if c in df.columns and c not in blocked]
    if not avail_cols:
        return np.zeros((len(df), 1), dtype=float)
    mat = df[avail_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)


def _predict_single_fold_residual_ridge(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    champ_params: Mapping[str, Mapping[str, Any]],
    feature_cols: Sequence[str],
    ridge_alpha: float = 40.0,
    residual_clamp: float = 0.35,
    use_ewma_base: bool = False,
) -> pd.DataFrame:
    e1_p = champ_params["engine1_prior"]
    sc_p = champ_params["engine2_schedule_mod"]
    ta_p = champ_params["engine3_tactical"]
    si_p = champ_params["engine_simulation"]

    base_f_tr, base_a_tr = predict_match_panel_expectations(tr_df, e1_p, sc_p, ta_p, si_p)
    base_f_va, base_a_va = predict_match_panel_expectations(va_df, e1_p, sc_p, ta_p, si_p)

    if use_ewma_base and "home_ewma_npxg_for" in tr_df.columns:
        k_p = float(e1_p.get("bayesian_k", 5.0))
        pf = float(e1_p.get("league_prior_npxg", 1.32))
        pa = float(e1_p.get("league_prior_npxga", 1.32))
        v_att = float(si_p.get("venue_att_shift", 0.08))
        v_def = float(si_p.get("venue_def_shift", 0.08))
        for sub_df, bf, ba in ((tr_df, base_f_tr, base_a_tr), (va_df, base_f_va, base_a_va)):
            nh = sub_df["n_home_prior"].to_numpy(dtype=float)
            na = sub_df["n_away_prior"].to_numpy(dtype=float)
            hw = nh / (nh + k_p)
            aw = na / (na + k_p)
            he_f = hw * sub_df["home_ewma_npxg_for"].to_numpy(dtype=float) + (1.0 - hw) * pf
            he_a = hw * sub_df["home_ewma_npxg_ag"].to_numpy(dtype=float) + (1.0 - hw) * pa
            ae_f = aw * sub_df["away_ewma_npxg_for"].to_numpy(dtype=float) + (1.0 - aw) * pf
            ae_a = aw * sub_df["away_ewma_npxg_ag"].to_numpy(dtype=float) + (1.0 - aw) * pa
            ew_f = np.maximum(0.15, he_f + (ae_a - pa) + v_att)
            ew_a = np.maximum(0.15, he_a + (ae_f - pf) - v_def)
            bf[:] = 0.55 * bf + 0.45 * ew_f
            ba[:] = 0.55 * ba + 0.45 * ew_a

    if feature_cols:
        x_tr = _prepare_numeric_matrix(tr_df, feature_cols)
        x_va = _prepare_numeric_matrix(va_df, feature_cols)
        mu = x_tr.mean(axis=0)
        sd = np.where(x_tr.std(axis=0) > 1e-6, x_tr.std(axis=0), 1.0)
        x_tr_z = np.clip((x_tr - mu) / sd, -4.0, 4.0)
        x_va_z = np.clip((x_va - mu) / sd, -4.0, 4.0)

        y_res_f = tr_df["actual_npxg_for"].to_numpy(dtype=float) - base_f_tr
        y_res_a = tr_df["actual_npxg_against"].to_numpy(dtype=float) - base_a_tr

        reg_f = Ridge(alpha=float(ridge_alpha), random_state=42).fit(x_tr_z, y_res_f)
        reg_a = Ridge(alpha=float(ridge_alpha), random_state=42).fit(x_tr_z, y_res_a)

        pred_f = np.maximum(0.15, base_f_va + np.clip(reg_f.predict(x_va_z), -residual_clamp, residual_clamp))
        pred_a = np.maximum(0.15, base_a_va + np.clip(reg_a.predict(x_va_z), -residual_clamp, residual_clamp))
    else:
        pred_f, pred_a = base_f_va, base_a_va

    return evaluate_match_probabilities(va_df, pred_f, pred_a, si_p)


def _evaluate_residual_ridge_on_folds(
    match_df: pd.DataFrame,
    folds: Sequence[PurgedFold],
    champ_params: Mapping[str, Mapping[str, Any]],
    feature_cols: Sequence[str],
    ridge_alpha: float = 40.0,
    residual_clamp: float = 0.35,
    use_ewma_base: bool = False,
) -> pd.DataFrame:
    """
    Strictly out-of-sample purged walk-forward evaluation:
    Fits L2 Ridge on (actual_npxg - base_expected) using ONLY fold.train_indices,
    and predicts strictly out-of-sample on fold.val_indices.
    """
    eval_frames: List[pd.DataFrame] = []
    for fld in folds:
        tr_df = match_df.loc[list(fld.train_indices)].reset_index(drop=True)
        va_df = match_df.loc[list(fld.val_indices)].reset_index(drop=True)
        if tr_df.empty or va_df.empty:
            continue
        ev = _predict_single_fold_residual_ridge(
            tr_df, va_df, champ_params, feature_cols,
            ridge_alpha=ridge_alpha, residual_clamp=residual_clamp, use_ewma_base=use_ewma_base,
        )
        eval_frames.append(ev)

    return pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()


def _select_groups_strictly_inside_train_fold(
    tr_df: pd.DataFrame,
    champ_params: Mapping[str, Mapping[str, Any]],
    allowed_tiers: Sequence[int] = (1, 2, 3),
    embargo_days: int = 3,
    ridge_alpha: float = 45.0,
) -> Tuple[List[str], List[str]]:
    """
    Zero-peeking inner-fold feature-group selection:
    Splits `tr_df` chronologically into an inner train/val pair (with embargo) and selects
    Tier 2/3 groups strictly on `tr_df` WITHOUT ever touching the outer validation fold.
    """
    allowed = set(int(t) for t in allowed_tiers)
    t1_groups = [g.group_id for g in FEATURE_GROUPS if g.tier == 1 and 1 in allowed]
    t1_cols = [c for c in get_feature_columns_for_tiers((1,)) if c in tr_df.columns] if 1 in allowed else []

    if len(tr_df) < 18 or (2 not in allowed and 3 not in allowed):
        return t1_groups, t1_cols

    from src.engine.calibration.cv_splitter import build_purged_expanding_folds

    inner_folds = build_purged_expanding_folds(
        tr_df["kickoff_utc"],
        n_folds=2,
        min_train_fraction=0.50,
        min_train_rows=max(10, len(tr_df) // 2),
        embargo_days=embargo_days,
    )
    if not inner_folds:
        # Fallback to Tier 1 + populated Tier 2 when train fold is too short for inner split
        fallback_groups = [g.group_id for g in FEATURE_GROUPS if g.tier in (allowed & {1, 2})]
        fallback_cols = [c for c in get_feature_columns_for_tiers(sorted(allowed & {1, 2})) if c in tr_df.columns]
        return fallback_groups, fallback_cols

    ev_base = _evaluate_residual_ridge_on_folds(tr_df, inner_folds, champ_params, t1_cols, ridge_alpha=ridge_alpha)
    if ev_base.empty:
        return t1_groups, t1_cols
    sm_base = summarize_match_eval(ev_base)
    base_mae = float(sm_base.get("npxg_mae") or 9.99)
    base_rps = float(sm_base.get("mean_rps") or 9.99)

    selected_groups = list(t1_groups)
    selected_cols = list(t1_cols)
    for grp in FEATURE_GROUPS:
        if grp.tier == 1 or grp.tier not in allowed:
            continue
        present = [c for c in grp.columns if c in tr_df.columns]
        non_zero = [c for c in present if float(pd.to_numeric(tr_df[c], errors="coerce").fillna(0.0).abs().sum()) > 1e-6]
        if not non_zero:
            continue
        ev_g = _evaluate_residual_ridge_on_folds(tr_df, inner_folds, champ_params, t1_cols + non_zero, ridge_alpha=ridge_alpha)
        if ev_g.empty:
            continue
        sm_g = summarize_match_eval(ev_g)
        d_mae = float(sm_g.get("npxg_mae") or base_mae) - base_mae
        d_rps = float(sm_g.get("mean_rps") or base_rps) - base_rps
        keep = ((d_mae <= 0.002) and (d_rps <= 0.001)) if grp.tier == 2 else ((d_mae < -0.001) or (d_rps < -0.0005))
        if keep:
            selected_groups.append(grp.group_id)
            for c in non_zero:
                if c not in selected_cols:
                    selected_cols.append(c)
    return selected_groups, selected_cols


def run_feature_tier_ablation(
    match_df: pd.DataFrame,
    folds: Sequence[PurgedFold],
    champ_params: Mapping[str, Mapping[str, Any]],
    feature_tiers: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    """
    Causal Outer-OOS Feature Tier Ablation Audit (Tier 1 vs Tier 1+2 vs Tier 1+2+3 + per-group delta).
    Diagnostic audit reporting empirical contribution of each causal feature group.
    """
    if match_df.empty or not folds:
        return {"available": False, "reason": "no_folds"}

    allowed_tiers = tuple(sorted(set(int(t) for t in feature_tiers)))
    tier_configs: List[Tuple[str, Tuple[int, ...]]] = []
    if 1 in allowed_tiers:
        tier_configs.append(("tier_1_hard_causal", (1,)))
    if 2 in allowed_tiers:
        tier_configs.append(("tier_1_2_structural", tuple(t for t in (1, 2) if t in allowed_tiers)))
    if 3 in allowed_tiers:
        tier_configs.append(("tier_1_2_3_full", allowed_tiers))
    if not tier_configs:
        tier_configs = [("tier_1_hard_causal", (1,))]

    tier_results: Dict[str, Dict[str, Any]] = {}
    for label, tiers in tier_configs:
        cols = [c for c in get_feature_columns_for_tiers(tiers) if c in match_df.columns]
        ev = _evaluate_residual_ridge_on_folds(match_df, folds, champ_params, cols, ridge_alpha=45.0)
        sm = summarize_match_eval(ev)
        tier_results[label] = {
            "tiers": list(tiers),
            "active_feature_count": len(cols),
            "mean_rps": sm.get("mean_rps"),
            "mean_logloss": sm.get("mean_logloss"),
            "npxg_mae": sm.get("npxg_mae"),
            "n_oof_matches": sm.get("n", 0),
        }

    ref_key = tier_configs[0][0]
    base_mae = float(tier_results[ref_key].get("npxg_mae") or 9.99)
    base_rps = float(tier_results[ref_key].get("mean_rps") or 9.99)
    for label, _ in tier_configs[1:]:
        cur_mae = float(tier_results[label].get("npxg_mae") or 9.99)
        cur_rps = float(tier_results[label].get("mean_rps") or 9.99)
        tier_results[label]["delta_npxg_mae_vs_tier1"] = round(cur_mae - base_mae, 5)
        tier_results[label]["delta_rps_vs_tier1"] = round(cur_rps - base_rps, 5)

    t1_cols = [c for c in get_feature_columns_for_tiers((1,)) if c in match_df.columns]
    group_audits: List[Dict[str, Any]] = []
    retained_groups: List[str] = [g.group_id for g in FEATURE_GROUPS if g.tier == 1 and 1 in allowed_tiers]
    pruned_groups: List[str] = []

    for grp in FEATURE_GROUPS:
        if grp.tier not in allowed_tiers:
            continue
        if grp.tier == 1:
            group_audits.append(
                {
                    "group_id": grp.group_id,
                    "tier": 1,
                    "present_cols": [c for c in grp.columns if c in match_df.columns],
                    "verdict": "RETAIN_CORE_TIER1",
                    "delta_npxg_mae": 0.0,
                    "delta_rps": 0.0,
                }
            )
            continue
        present = [c for c in grp.columns if c in match_df.columns]
        non_zero = [c for c in present if float(pd.to_numeric(match_df[c], errors="coerce").fillna(0.0).abs().sum()) > 1e-6]
        if not non_zero:
            pruned_groups.append(grp.group_id)
            group_audits.append(
                {
                    "group_id": grp.group_id,
                    "tier": grp.tier,
                    "present_cols": present,
                    "verdict": "UNPOPULATED_SKIP",
                    "delta_npxg_mae": 0.0,
                    "delta_rps": 0.0,
                }
            )
            continue

        ev_g = _evaluate_residual_ridge_on_folds(match_df, folds, champ_params, t1_cols + non_zero, ridge_alpha=45.0)
        sm_g = summarize_match_eval(ev_g)
        d_mae = round(float(sm_g.get("npxg_mae") or base_mae) - base_mae, 5)
        d_rps = round(float(sm_g.get("mean_rps") or base_rps) - base_rps, 5)
        if grp.tier == 2:
            keep = (d_mae <= 0.002) and (d_rps <= 0.001)
        else:
            keep = (d_mae < -0.001) or (d_rps < -0.0005)
        if keep:
            retained_groups.append(grp.group_id)
        else:
            pruned_groups.append(grp.group_id)
        group_audits.append(
            {
                "group_id": grp.group_id,
                "tier": grp.tier,
                "present_cols": non_zero,
                "verdict": "RETAIN" if keep else "PRUNE",
                "delta_npxg_mae": d_mae,
                "delta_rps": d_rps,
            }
        )

    best_tier_key = min(
        tier_results.keys(),
        key=lambda k: (float(tier_results[k].get("mean_rps") or 9.9), float(tier_results[k].get("npxg_mae") or 9.9)),
    )
    return {
        "available": True,
        "feature_registry_count": len(FEATURE_GROUPS),
        "allowed_tiers": list(allowed_tiers),
        "tier_comparison": tier_results,
        "best_tier_config": best_tier_key,
        "group_audits": group_audits,
        "retained_groups": retained_groups,
        "pruned_groups": pruned_groups,
    }


def run_model_strategy_comparison(
    match_df: pd.DataFrame,
    folds: Sequence[PurgedFold],
    champ_params: Mapping[str, Mapping[str, Any]],
    retained_groups: Optional[Sequence[str]] = None,
    feature_tiers: Sequence[int] = (1, 2, 3),
    embargo_days: int = 3,
    bootstrap_samples: int = 800,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Strictly Out-of-Sample Nested Model Strategy Comparison across 3 structural hypotheses:
      - S0_v32_static_venue: Static global venue offset + pure EB baseline (V3.2 production baseline)
      - S1_v5_dynamic_splits_rich_residual: Nested inner-fold-selected Tier 1/2/3 Ridge residual correction
      - S2_v5_ewma_recency_weighted: EWMA recency-weighted causal NPxG baseline + nested Ridge residual correction

    Zero outer-OOS feature-selection leakage: Tier 2/3 feature pruning is performed STRICTLY inside
    each outer fold's `train_indices` via an inner purged split before scoring untouched `val_indices`.
    """
    if match_df.empty or not folds:
        return {"available": False, "reason": "no_folds"}

    s0_frames: List[pd.DataFrame] = []
    s1_frames: List[pd.DataFrame] = []
    s2_frames: List[pd.DataFrame] = []
    fold_selected_groups: List[Dict[str, Any]] = []

    for f_idx, fld in enumerate(folds):
        tr_df = match_df.loc[list(fld.train_indices)].reset_index(drop=True)
        va_df = match_df.loc[list(fld.val_indices)].reset_index(drop=True)
        if tr_df.empty or va_df.empty:
            continue

        # Select feature groups strictly inside tr_df (NEVER peeking at va_df or outer ablation!)
        sel_groups, sel_cols = _select_groups_strictly_inside_train_fold(
            tr_df,
            champ_params,
            allowed_tiers=feature_tiers,
            embargo_days=embargo_days,
            ridge_alpha=45.0,
        )
        fold_selected_groups.append({"fold_idx": f_idx, "selected_groups": sel_groups, "n_cols": len(sel_cols)})

        s0_frames.append(_predict_single_fold_residual_ridge(tr_df, va_df, champ_params, [], use_ewma_base=False))
        s1_frames.append(_predict_single_fold_residual_ridge(tr_df, va_df, champ_params, sel_cols, ridge_alpha=50.0, use_ewma_base=False))
        s2_frames.append(_predict_single_fold_residual_ridge(tr_df, va_df, champ_params, sel_cols, ridge_alpha=50.0, use_ewma_base=True))

    ev_s0 = pd.concat(s0_frames, ignore_index=True) if s0_frames else pd.DataFrame()
    ev_s1 = pd.concat(s1_frames, ignore_index=True) if s1_frames else pd.DataFrame()
    ev_s2 = pd.concat(s2_frames, ignore_index=True) if s2_frames else pd.DataFrame()

    strategies = {
        "S0_v32_static_venue": summarize_match_eval(ev_s0),
        "S1_v5_dynamic_splits_rich_residual": summarize_match_eval(ev_s1),
        "S2_v5_ewma_recency_weighted": summarize_match_eval(ev_s2),
    }

    best_name = min(
        strategies.keys(),
        key=lambda k: (float(strategies[k].get("mean_rps") or 9.9), float(strategies[k].get("npxg_mae") or 9.9)),
    )
    best_ev = {"S0_v32_static_venue": ev_s0, "S1_v5_dynamic_splits_rich_residual": ev_s1, "S2_v5_ewma_recency_weighted": ev_s2}[best_name]

    boot_vs_s0: Dict[str, Any] = {"available": False, "statistically_significant": False}
    if best_name != "S0_v32_static_venue" and len(ev_s0) == len(best_ev) and not ev_s0.empty:
        boot_vs_s0 = paired_block_bootstrap_test(
            base_losses=ev_s0["rps"].to_numpy(dtype=float),
            cand_losses=best_ev["rps"].to_numpy(dtype=float),
            block_ids=ev_s0["matchday_block"].tolist(),
            n_bootstrap=bootstrap_samples,
            min_improvement=0.002,
            seed=seed + 303,
        )

    return {
        "available": True,
        "selection_protocol": "strict_nested_inner_fold_selection",
        "fold_selected_groups": fold_selected_groups,
        "strategies": strategies,
        "best_oos_strategy": best_name,
        "recommended_strategy": best_name if boot_vs_s0.get("statistically_significant") else "S0_v32_static_venue",
        "bootstrap_best_vs_s0": boot_vs_s0,
    }


def evaluate_market_odds_benchmark(
    eval_df: pd.DataFrame,
    match_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compare model out-of-sample 3-way probabilities against vig-removed pre-match market odds
    strictly as an independent external benchmark (NEVER used as a training feature).
    """
    if eval_df.empty or match_df.empty or "odds_implied_p_home" not in match_df.columns:
        return {"available": False, "matched_odds_matches": 0, "reason": "no_historical_pre_odds"}

    odds_sub = match_df[
        (match_df["odds_implied_p_home"].fillna(0.0) > 0.01)
        & (match_df["odds_implied_p_draw"].fillna(0.0) > 0.01)
        & (match_df["odds_implied_p_away"].fillna(0.0) > 0.01)
    ][["match_id", "odds_implied_p_home", "odds_implied_p_draw", "odds_implied_p_away"]]
    if odds_sub.empty:
        return {"available": False, "matched_odds_matches": 0, "reason": "no_populated_historical_pre_odds"}

    merged = eval_df.merge(odds_sub, on="match_id", how="inner")
    if merged.empty:
        return {"available": False, "matched_odds_matches": 0, "reason": "no_overlap_with_oof_folds"}

    mkt_rps = [
        rps_3way(float(r["odds_implied_p_home"]), float(r["odds_implied_p_draw"]), float(r["odds_implied_p_away"]), str(r["actual_outcome"]))
        for _, r in merged.iterrows()
    ]
    model_rps = merged["rps"].to_numpy(dtype=float)
    return {
        "available": True,
        "matched_odds_matches": int(len(merged)),
        "model_mean_rps": round(float(np.mean(model_rps)), 5),
        "market_mean_rps": round(float(np.mean(mkt_rps)), 5),
        "rps_gap_vs_market": round(float(np.mean(model_rps) - np.mean(mkt_rps)), 5),
    }
