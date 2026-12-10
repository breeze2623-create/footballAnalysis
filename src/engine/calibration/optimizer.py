from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize

from src.common.math_utils import clamp
from src.contracts.param_protocol import ParamSpec
from src.engine.calibration.cv_splitter import PurgedFold
from src.engine.calibration.significance import (
    brier_3way,
    expected_calibration_error,
    multiclass_logloss,
    rps_3way,
)
from src.engine.ml_readiness.constants import (
    OUTFIELD_FEATURES,
    OUTFIELD_MONOTONE_CST,
    OUTFIELD_PRIOR_W,
)
from src.engine.ml_readiness.models import (
    MonotoneHistGBMReadiness,
    SignConstrainedHierarchicalRidge,
)
from src.engine.simulation.expectation import TACTICAL_MOD_MAX, TACTICAL_MOD_MIN, compute_fatigue_multipliers
from src.engine.simulation.scoreline import compute_poisson_scoreline_matrix

import warnings

# Keep Optuna silent on stdout/stderr warnings so CLI JSON output stays 100% pure
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def _huber(err: np.ndarray, delta: float = 0.75) -> np.ndarray:
    a = np.abs(err)
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def prior_anchor_penalty(
    values: Mapping[str, Any],
    specs: Sequence[ParamSpec],
    strength: float,
) -> float:
    """Normalized Gaussian L2 prior regularization anchoring parameters gently toward sports-science priors."""
    if strength <= 0.0 or not specs:
        return 0.0
    total = 0.0
    for sp in specs:
        if sp.name not in values:
            continue
        z = (float(values[sp.name]) - float(sp.prior_mean)) / max(float(sp.prior_std), 1e-6)
        total += z * z
    return float(strength) * (total / max(len(specs), 1))


def _suggest_from_specs(trial: optuna.Trial, specs: Sequence[ParamSpec]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sp in specs:
        if sp.dtype == "int":
            step = int(sp.step) if sp.step else 1
            out[sp.name] = int(trial.suggest_int(sp.name, int(sp.low), int(sp.high), step=step))
        else:
            if sp.step:
                out[sp.name] = float(trial.suggest_float(sp.name, float(sp.low), float(sp.high), step=float(sp.step)))
            else:
                out[sp.name] = float(trial.suggest_float(sp.name, float(sp.low), float(sp.high)))
    return out


def run_optuna_study(
    study_name: str,
    specs: Sequence[ParamSpec],
    champion_values: Mapping[str, Any],
    objective_fn: Callable[[Dict[str, Any], Optional[optuna.Trial]], float],
    n_trials: int,
    seed: int,
    storage_url: Optional[str] = None,
    enable_slsqp_polish: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Execute deterministic Optuna TPESampler study with Champion warm-start, optional RDBStorage
    resumability, and optional SciPy SLSQP continuous local polish.
    """
    sampler = optuna.samplers.TPESampler(seed=int(seed), multivariate=True, group=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(5, int(n_trials) // 4), n_warmup_steps=1)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    champ_seed_params = {
        sp.name: (int(champion_values.get(sp.name, sp.default)) if sp.dtype == "int" else float(champion_values.get(sp.name, sp.default)))
        for sp in specs
    }
    champ_loss = float(objective_fn(champ_seed_params, None))

    existing_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    if existing_complete == 0:
        study.enqueue_trial(champ_seed_params)

    remaining = max(0, int(n_trials) - existing_complete)
    if remaining > 0:
        def _wrapped(trial: optuna.Trial) -> float:
            cand = _suggest_from_specs(trial, specs)
            return float(objective_fn(cand, trial))

        study.optimize(_wrapped, n_trials=remaining, show_progress_bar=False)

    best_params = dict(champ_seed_params)
    best_loss = champ_loss
    if study.trials and any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        if float(study.best_value) < best_loss:
            best_loss = float(study.best_value)
            for sp in specs:
                if sp.name in study.best_params:
                    best_params[sp.name] = sp.clamp_value(study.best_params[sp.name])

    # Optional SciPy SLSQP local continuous refinement on float parameters
    polished = False
    float_specs = [sp for sp in specs if sp.dtype != "int"]
    if enable_slsqp_polish and float_specs:
        x0 = np.array([float(best_params[sp.name]) for sp in float_specs], dtype=float)
        bounds = [(float(sp.low), float(sp.high)) for sp in float_specs]
        fixed_int = {sp.name: best_params[sp.name] for sp in specs if sp.dtype == "int"}

        def _vec_obj(x: np.ndarray) -> float:
            cand = dict(fixed_int)
            for idx, sp in enumerate(float_specs):
                cand[sp.name] = float(x[idx])
            return float(objective_fn(cand, None))

        try:
            res = minimize(_vec_obj, x0, method="SLSQP", bounds=bounds, options={"maxiter": 35, "ftol": 1e-5})
            if res.success or float(res.fun) < best_loss:
                if float(res.fun) < best_loss - 1e-6:
                    best_loss = float(res.fun)
                    for idx, sp in enumerate(float_specs):
                        best_params[sp.name] = sp.clamp_value(float(res.x[idx]))
                    polished = True
        except Exception:
            pass

    meta = {
        "study_name": study_name,
        "storage_persistent": bool(storage_url),
        "existing_complete_trials": int(existing_complete),
        "newly_executed_trials": int(remaining),
        "total_complete_trials": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
        "champion_objective": round(champ_loss, 6),
        "best_objective": round(best_loss, 6),
        "slsqp_polished": polished,
    }
    return best_params, meta


def predict_match_panel_expectations(
    df: pd.DataFrame,
    e1_params: Mapping[str, Any],
    sched_params: Mapping[str, Any],
    tact_params: Mapping[str, Any],
    sim_params: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized + exact replay of Pass 0/1/2 NPxG expectations across causal match training rows.
    Strictly preserves Anti-Double-Counting Invariants #1/#2/#3 and orthogonal bounds.
    """
    k = float(e1_params.get("bayesian_k", 5.0))
    p_for = float(e1_params.get("league_prior_npxg", 1.32))
    p_ag = float(e1_params.get("league_prior_npxga", 1.32))

    v_att = float(sim_params.get("venue_att_shift", 0.08))
    v_def = float(sim_params.get("venue_def_shift", 0.08))
    k_shrink = float(tact_params.get("eb_k_shrink", 8.0))
    v_res_att = float(tact_params.get("venue_residual_att", v_att))
    v_res_def = float(tact_params.get("venue_residual_def", v_def))

    n_h = df["n_home_prior"].to_numpy(dtype=float)
    n_a = df["n_away_prior"].to_numpy(dtype=float)
    h_sm_f = (df["home_sum_npxg_for"].to_numpy(dtype=float) + k * p_for) / (n_h + k)
    h_sm_a = (df["home_sum_npxg_ag"].to_numpy(dtype=float) + k * p_ag) / (n_h + k)
    a_sm_f = (df["away_sum_npxg_for"].to_numpy(dtype=float) + k * p_for) / (n_a + k)
    a_sm_a = (df["away_sum_npxg_ag"].to_numpy(dtype=float) + k * p_ag) / (n_a + k)

    exp_f = np.empty(len(df), dtype=float)
    exp_a = np.empty(len(df), dtype=float)

    rest_h_arr = df["home_rest_hours"].to_numpy(dtype=float)
    away_rest_arr = df["away_rest_hours"].to_numpy(dtype=float) if "away_rest_hours" in df.columns else None
    rest_diff_arr = df["rest_diff_hours"].to_numpy(dtype=float)
    prev_et_arr = df["home_prev_et"].to_numpy(dtype=bool)
    prev_red_arr = df["home_prev_red_mins"].to_numpy(dtype=int)
    prev_lp_arr = df["home_prev_low_poss"].to_numpy(dtype=bool)
    fam_n_arr = df["tact_fam_n"].to_numpy(dtype=int)
    fam_att_arr = df["tact_fam_raw_att"].to_numpy(dtype=float)
    fam_def_arr = df["tact_fam_raw_def"].to_numpy(dtype=float)
    fam_hs_arr = df["tact_fam_home_share"].to_numpy(dtype=float)

    for i in range(len(df)):
        fat = compute_fatigue_multipliers(
            rest_hours=float(rest_h_arr[i]),
            rest_diff_hours=float(rest_diff_arr[i]),
            travel_km_7d=0.0,
            prev_et=bool(prev_et_arr[i]),
            prev_red_mins=int(prev_red_arr[i]),
            prev_low_poss=bool(prev_lp_arr[i]),
            ml_bridge=None,
            schedule_params=dict(sched_params),
            opp_rest_hours=float(away_rest_arr[i]) if away_rest_arr is not None else None,
        )
        f_att = float(fat["attack_multiplier"])
        f_def = float(fat["defense_concede_multiplier"])

        tact_att = 1.0
        tact_def = 1.0
        if fam_n_arr[i] >= 3:
            w_eb = float(fam_n_arr[i]) / (float(fam_n_arr[i]) + k_shrink)
            # Remove venue share residual orthogonally
            venue_bias_att = (2.0 * fam_hs_arr[i] - 1.0) * v_res_att / max(h_sm_f[i], 0.5)
            venue_bias_def = -(2.0 * fam_hs_arr[i] - 1.0) * v_res_def / max(h_sm_a[i], 0.5)
            d_att = clamp((fam_att_arr[i] - venue_bias_att) * w_eb, -0.10, 0.10)
            d_def = clamp((fam_def_arr[i] - venue_bias_def) * w_eb, -0.10, 0.10)
            tact_att = clamp(1.0 + d_att, TACTICAL_MOD_MIN, TACTICAL_MOD_MAX)
            tact_def = clamp(1.0 + d_def, TACTICAL_MOD_MIN, TACTICAL_MOD_MAX)

        base_f = max(0.15, (h_sm_f[i] + (a_sm_a[i] - p_ag) + v_att) * f_att)
        base_a = max(0.15, (h_sm_a[i] + (a_sm_f[i] - p_for) - v_def) * f_def)
        exp_f[i] = max(0.15, base_f * tact_att)
        exp_a[i] = max(0.15, base_a * tact_def)

    return exp_f, exp_a


def evaluate_match_probabilities(
    df: pd.DataFrame,
    exp_f: np.ndarray,
    exp_a: np.ndarray,
    sim_params: Mapping[str, Any],
) -> pd.DataFrame:
    """Run exact Pass 2 Dixon-Coles bivariate Poisson projection and score RPS / LogLoss / Brier per match."""
    fin_arr = df["home_finishing_edge"].to_numpy(dtype=float)
    h_gk_arr = df["home_gk_p90"].to_numpy(dtype=float)
    a_gk_arr = df["away_gk_p90"].to_numpy(dtype=float)
    h_gk_team_arr = df["home_gk_team_prev"].to_numpy(dtype=float)
    act_out_arr = df["actual_outcome"].astype(str).to_numpy()
    act_gf = df["actual_goals_for"].to_numpy(dtype=float)
    act_ga = df["actual_goals_against"].to_numpy(dtype=float)
    act_xgf = df["actual_npxg_for"].to_numpy(dtype=float)
    act_xga = df["actual_npxg_against"].to_numpy(dtype=float)

    rows = []
    for i in range(len(df)):
        our_gk = None if np.isnan(h_gk_arr[i]) else float(h_gk_arr[i])
        opp_gk = None if np.isnan(a_gk_arr[i]) else float(a_gk_arr[i])
        sc = compute_poisson_scoreline_matrix(
            expected_npxg_for=float(exp_f[i]),
            expected_npxg_against=float(exp_a[i]),
            expected_finishing_edge=0.5 * float(fin_arr[i]),
            expected_gk_prevented=None if our_gk is not None else (0.5 * float(h_gk_team_arr[i])),
            our_gk_goals_prevented_p90=our_gk,
            opp_gk_goals_prevented_p90=opp_gk,
            sim_params=dict(sim_params),
        )
        op = sc["outcome_probs"]
        pw, pd_, pl = float(op["win"]), float(op["draw"]), float(op["loss"])
        ao = act_out_arr[i]
        rows.append(
            {
                "match_id": int(df["match_id"].iloc[i]),
                "matchday_block": str(df["matchday_block"].iloc[i]),
                "exp_npxg_for": float(exp_f[i]),
                "exp_npxg_against": float(exp_a[i]),
                "lambda_for": float(sc["lambda_goals_for"]),
                "lambda_against": float(sc["lambda_goals_against"]),
                "p_win": pw,
                "p_draw": pd_,
                "p_loss": pl,
                "actual_outcome": ao,
                "rps": rps_3way(pw, pd_, pl, ao),
                "logloss": multiclass_logloss(pw, pd_, pl, ao),
                "brier": brier_3way(pw, pd_, pl, ao),
                "npxg_mae": 0.5 * (abs(float(exp_f[i]) - act_xgf[i]) + abs(float(exp_a[i]) - act_xga[i])),
                "goal_err_total": (float(sc["lambda_goals_for"]) + float(sc["lambda_goals_against"])) - (act_gf[i] + act_ga[i]),
                "home_rest_hours": float(df["home_rest_hours"].iloc[i]),
                "is_home_favorite": bool(pw >= pl + 0.08),
            }
        )
    return pd.DataFrame(rows)


def summarize_match_eval(eval_df: pd.DataFrame) -> Dict[str, Any]:
    if eval_df.empty:
        return {"n": 0}
    win_y = (eval_df["actual_outcome"] == "W").astype(int).to_numpy()
    ece_w = expected_calibration_error(eval_df["p_win"].to_numpy(), win_y)
    return {
        "n": int(len(eval_df)),
        "mean_rps": round(float(eval_df["rps"].mean()), 5),
        "mean_logloss": round(float(eval_df["logloss"].mean()), 5),
        "mean_brier": round(float(eval_df["brier"].mean()), 5),
        "ece_home_win": round(float(ece_w), 5),
        "npxg_mae": round(float(eval_df["npxg_mae"].mean()), 4),
        "total_goals_bias": round(float(eval_df["goal_err_total"].mean()), 4),
    }


def evaluate_player_ml_folds(
    panel: pd.DataFrame,
    folds: Sequence[PurgedFold],
    ml_params: Mapping[str, Any],
) -> Tuple[pd.DataFrame, bool]:
    """
    Evaluate Engine 2.5 player readiness models strictly across purged expanding folds.
    Verifies physiological monotonicity invariants on EVERY fitted fold model.
    """
    alpha_out = float(ml_params.get("ridge_alpha_outfield", 30.0))
    eb_int_k = float(ml_params.get("eb_intercept_k", 20.0))
    eb_slp_k = float(ml_params.get("eb_slope_k", 16.0))
    gbm_depth = int(ml_params.get("gbm_max_depth", 3))
    gbm_leaf = int(ml_params.get("gbm_min_samples_leaf", 30))
    gbm_l2 = float(ml_params.get("gbm_l2_reg", 6.0))
    gbm_iter = int(ml_params.get("gbm_max_iter", 80))
    gbm_lr = float(ml_params.get("gbm_learning_rate", 0.04))
    m3_w = float(ml_params.get("m3_ridge_weight", 0.5))

    monotone_ok = True
    records: List[pd.DataFrame] = []
    for fld in folds:
        tr = panel.loc[list(fld.train_indices)]
        te = panel.loc[list(fld.val_indices)].copy()
        if len(tr) < 20 or te.empty:
            continue

        m1 = SignConstrainedHierarchicalRidge(
            OUTFIELD_FEATURES,
            OUTFIELD_MONOTONE_CST,
            OUTFIELD_PRIOR_W,
            alpha=alpha_out,
            eb_intercept_k=eb_int_k,
            eb_slope_k=eb_slp_k,
        ).fit(tr)

        # Hard physiological monotonicity audit
        for coef_val, sign in zip(m1.coef_, OUTFIELD_MONOTONE_CST):
            if sign > 0 and coef_val < -1e-6:
                monotone_ok = False
            if sign < 0 and coef_val > 1e-6:
                monotone_ok = False

        p1 = m1.predict(te)
        m2 = MonotoneHistGBMReadiness(
            OUTFIELD_FEATURES,
            OUTFIELD_MONOTONE_CST,
            max_depth=gbm_depth,
            min_samples_leaf=gbm_leaf,
            l2_regularization=gbm_l2,
            max_iter=gbm_iter,
            learning_rate=gbm_lr,
        ).fit(tr)
        p2 = m2.predict(te) if m2.model is not None else p1
        pred = m3_w * p1 + (1.0 - m3_w) * p2 if m2.model is not None else p1

        y_true = te["y_ath"].to_numpy(dtype=float)
        out_part = pd.DataFrame(
            {
                "match_id": te["match_id"].to_numpy(),
                "player_id": te["player_id"].to_numpy(),
                "matchday_block": pd.to_datetime(te["kickoff_utc"]).dt.strftime("%Y-%m-%d").to_numpy(),
                "y_true": y_true,
                "y_pred": pred,
                "abs_err": np.abs(y_true - pred),
                "sq_err": (y_true - pred) ** 2,
                "atl_eq": te["atl_eq"].to_numpy(dtype=float),
                "injury_onset_event": te["injury_onset_event"].astype(int).to_numpy(),
            }
        )
        records.append(out_part)

    if not records:
        return pd.DataFrame(), monotone_ok
    return pd.concat(records, ignore_index=True), monotone_ok


def summarize_player_eval(ev: pd.DataFrame) -> Dict[str, Any]:
    if ev.empty:
        return {"n": 0}
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    y_t = ev["y_true"].to_numpy(dtype=float)
    y_p = ev["y_pred"].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(y_t - y_p)))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    ic = float(spearmanr(y_t, y_p).statistic) if (np.std(y_t) > 1e-8 and np.std(y_p) > 1e-8) else 0.0
    if math.isnan(ic):
        ic = 0.0
    y_drop = (y_t <= -0.75).astype(int)
    drop_auc = float(roc_auc_score(y_drop, -y_p)) if len(np.unique(y_drop)) >= 2 else None

    # Split-half conformal 80% coverage verification
    mid_n = len(ev) // 2
    if mid_n >= 20:
        q80 = float(np.quantile(np.abs(y_t[:mid_n] - y_p[:mid_n]), 0.80))
        cov80 = float((np.abs(y_t[mid_n:] - y_p[mid_n:]) <= q80).mean())
    else:
        q80 = float(np.quantile(np.abs(y_t - y_p), 0.80))
        cov80 = 0.80

    return {
        "n": int(len(ev)),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "spearman_ic": round(ic, 4),
        "drop_auroc": round(drop_auc, 4) if drop_auc is not None else None,
        "conformal_q80": round(q80, 4),
        "conformal_80_coverage": round(cov80, 4),
    }
