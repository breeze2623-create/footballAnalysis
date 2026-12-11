from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging_setup import get_logger
from src.contracts.engine_protocol import unfreeze_payload
from src.contracts.param_protocol import (
    OptimizationRequest,
    OptimizationStage,
    ParamPack,
    compute_param_values_hash,
)
from src.engine.calibration.cv_splitter import build_purged_expanding_folds
from src.engine.calibration.dataset_builder import (
    build_causal_match_training_panel,
    build_causal_player_training_panel,
    build_player_context_raw_panel,
    build_player_mdp_raw_panel,
)
from src.engine.calibration.optimizer import (
    _huber,
    evaluate_match_probabilities,
    evaluate_player_ml_folds,
    predict_match_panel_expectations,
    prior_anchor_penalty,
    run_optuna_study,
    summarize_match_eval,
    summarize_player_eval,
)
from src.engine.calibration.physical_rl_trainer import run_stage_e_physical_rl_calibration
from src.engine.calibration.player_context_trainer import run_stage_d_player_context_calibration
from src.engine.calibration.significance import (
    evaluate_slice_non_degradation,
    expected_calibration_error,
    paired_block_bootstrap_test,
)
from src.engine.params import ParamStore, get_default_param_registry
from src.engine.registry import get_default_engine_registry
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore, TrainingSetCacheStore
from src.storage.repositories import StorageFacade

logger = get_logger("engine.calibration.pipeline")


def _scaled_prior_strength(base_strength: float, n_obs: int, domain_scale: float) -> float:
    """Scale Gaussian MAP prior penalty as O(1/N) so regularization prevents small-N drift without freezing Optuna."""
    return float(base_strength) * float(domain_scale) / max(float(n_obs), 20.0)


def run_engine4_calibration(
    lake_conn,
    cfg: Dict[str, Any],
    request: OptimizationRequest,
    params_dir: Optional[Path] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    training_cache: Optional[TrainingSetCacheStore] = None,
    *,
    feature_tiers: Tuple[int, ...] = (1, 2, 3),
    enable_nested_cv: bool = True,
    enable_market_benchmark: bool = True,
    iteration_mode: str = "full_evolution",
) -> Dict[str, Any]:
    """
    Engine 4 — Hierarchical Optuna Meta-Calibration Kernel (Pure Compute Engine).
    Zero network/crawler/git/app/raw-SQL/UI-prose dependencies.

    Executes strictly causal Nested Purged Expanding-Window Walk-Forward optimization across:
      - Stage A: Engine 1 league priors + Engine 2.5 individual ML readiness hyperparameters (both nested OOS!)
      - Stage B: Engine 2 schedule multipliers + Engine 3 tactical residual shrinkage + Simulation venue shifts
      - Stage C: Simulation Dixon-Coles rho, finishing/GK shrinkage, penalty rates, and temperature calibration

    Applies independent Paired Block-Bootstrap significance tests + slice non-degradation checks
    strictly on Nested Outer-OOS predictions before recommending any ParamPack promotion.
    """
    reg = get_default_param_registry()
    pstore = ParamStore(params_dir=params_dir, registry=reg)
    target_set = set(request.target_engines or reg.engine_ids())
    mode_norm = str(iteration_mode or "full_evolution").strip().lower()
    run_tuning = mode_norm in ("full_evolution", "param_tune")
    run_ablation = mode_norm in ("full_evolution", "feature_ablation", "strategy_compare")
    run_strategy = mode_norm in ("full_evolution", "strategy_compare")

    # Resolve current Champion parameter values for the requested scope
    champ_bundle = pstore.resolve(
        league_slug=request.dataset_scope.league_slug,
        team_key=None,
    )
    champ_params: Dict[str, Dict[str, Any]] = {
        eid: champ_bundle.for_engine(eid) for eid in reg.engine_ids()
    }
    # Align Engine 1 champion prior with cfg when no league pack exists yet
    e1_layers = (champ_bundle.lineage_by_engine.get("engine1_prior") or {}).get("layers") or ()
    has_e1_pack = any(isinstance(l, Mapping) and l.get("scope") not in ("code_default", None) for l in e1_layers)
    if not has_e1_pack:
        for k in ("bayesian_k", "league_prior_npxg", "league_prior_npxga", "sliding_window_minutes"):
            if k in cfg:
                champ_params["engine1_prior"][k] = cfg[k]

    cand_params: Dict[str, Dict[str, Any]] = {eid: dict(vals) for eid, vals in champ_params.items()}

    # 1. Materialize / reuse strictly causal match & player training panels from Master Historical Lake
    match_df, match_meta = build_causal_match_training_panel(
        lake_conn,
        cfg,
        scope=request.dataset_scope,
        training_cache=training_cache,
    )
    player_df, player_meta = build_causal_player_training_panel(
        lake_conn,
        cfg,
        scope=request.dataset_scope,
        feature_cache=feature_cache,
    )

    if match_df.empty or len(match_df) < max(int(request.dataset_scope.min_valid_matches), 12):
        return {
            "available": False,
            "status": "INSUFFICIENT_DATA",
            "reason": f"valid_match_rows={len(match_df)} < min_required={request.dataset_scope.min_valid_matches}",
            "request": request.to_dict(),
            "dataset_meta": {"match_panel": match_meta, "player_panel": player_meta},
            "any_promoted": False,
        }

    db_fp = str(match_meta.get("db_fingerprint") or StorageFacade(lake_conn).fingerprint())
    schema_fp = reg.schema_fingerprint()
    ver_fp = get_default_engine_registry().version_fingerprint()[:6]
    study_prefix = f"v60_{ver_fp}_{request.param_scope.replace(':', '_')}_{db_fp[:10]}_{schema_fp[:6]}_s{request.random_seed}"

    match_folds = build_purged_expanding_folds(
        match_df["kickoff_utc"],
        n_folds=request.n_outer_folds,
        min_train_fraction=0.30,
        min_train_rows=max(10, len(match_df) // 4),
        embargo_days=request.embargo_days,
    )
    val_match_indices = sorted({idx for fld in match_folds for idx in fld.val_indices})
    eval_match_df = match_df.loc[val_match_indices].reset_index(drop=True) if val_match_indices else match_df.copy()
    # Deployable candidate parameters are fit on ALL valid causal match rows (never dropping the first 30%)
    full_match_df = match_df.reset_index(drop=True)

    stage_reports: Dict[str, Any] = {}

    # =========================================================================
    # STAGE A-1: Engine 1 League Priors (deployable fit on full_match_df)
    # =========================================================================
    if run_tuning and "engine1_prior" in target_set and not full_match_df.empty:
        e1_specs = [
            s for s in reg.get("engine1_prior").tunable_specs()
            if s.name in ("bayesian_k", "league_prior_npxg", "league_prior_npxga")
        ]
        e1_prior_str = _scaled_prior_strength(request.prior_anchor_strength, len(full_match_df), domain_scale=0.30)

        def _obj_e1(params: Dict[str, Any], trial) -> float:
            trial_e1 = {**cand_params["engine1_prior"], **params}
            ef, ea = predict_match_panel_expectations(
                full_match_df,
                e1_params=trial_e1,
                sched_params=champ_params["engine2_schedule_mod"],
                tact_params=champ_params["engine3_tactical"],
                sim_params=champ_params["engine_simulation"],
            )
            lf = float(np.mean(_huber(ef - full_match_df["actual_npxg_for"].to_numpy(dtype=float))))
            la = float(np.mean(_huber(ea - full_match_df["actual_npxg_against"].to_numpy(dtype=float))))
            reg_pen = prior_anchor_penalty(params, e1_specs, e1_prior_str)
            return 0.5 * (lf + la) + reg_pen

        best_e1, meta_e1 = run_optuna_study(
            study_name=f"{study_prefix}_stageA1_e1",
            specs=e1_specs,
            champion_values=champ_params["engine1_prior"],
            objective_fn=_obj_e1,
            n_trials=max(4, min(int(request.n_trials_per_stage), max(int(request.n_trials_per_stage) // 2, 12))),
            seed=request.random_seed,
            storage_url=request.study_storage_url,
            enable_slsqp_polish=True,
        )
        cand_params["engine1_prior"].update(best_e1)
        stage_reports["stage_a1_engine1_prior"] = meta_e1

    # =========================================================================
    # STAGE A-2: Engine 2.5 Player ML Readiness (Strict Nested Outer-OOS CV!)
    # =========================================================================
    player_eval_base = pd.DataFrame()
    player_eval_cand = pd.DataFrame()
    player_full_fit_summary: Dict[str, Any] = {}
    player_eval_protocol = "not_run"
    player_fold_diagnostics: List[Dict[str, Any]] = []
    player_monotone_ok = True
    player_bootstrap: Dict[str, Any] = {"available": False, "statistically_significant": False}
    player_slices: Dict[str, Any] = {"passed": True, "slices": {}}

    if run_tuning and "engine2_ml_readiness" in target_set and not player_df.empty and len(player_df) >= 60:
        player_folds = build_purged_expanding_folds(
            player_df["kickoff_utc"],
            n_folds=min(request.n_outer_folds, 5),
            min_train_fraction=0.35,
            min_train_rows=max(25, len(player_df) // 3),
            embargo_days=request.embargo_days,
        )
        if player_folds:
            ml_specs = [
                s for s in reg.get("engine2_ml_readiness").tunable_specs()
                if s.name in (
                    "ridge_alpha_outfield",
                    "eb_intercept_k",
                    "eb_slope_k",
                    "gbm_max_depth",
                    "gbm_min_samples_leaf",
                    "gbm_l2_reg",
                    "gbm_max_iter",
                    "gbm_learning_rate",
                    "m3_ridge_weight",
                )
            ]
            ml_prior_str = _scaled_prior_strength(
                request.prior_anchor_strength, max(len(player_df) // 10, 20), domain_scale=0.50
            )

            # Deployable full-panel Optuna fit on player_folds
            def _obj_ml(params: Dict[str, Any], trial) -> float:
                trial_ml = {**cand_params["engine2_ml_readiness"], **params}
                ev, mono_ok = evaluate_player_ml_folds(player_df, player_folds, trial_ml)
                if ev.empty or not mono_ok:
                    return 9.99
                sm = summarize_player_eval(ev)
                auc_term = -0.15 * float(sm["drop_auroc"] - 0.5) if sm.get("drop_auroc") is not None else 0.0
                reg_pen = prior_anchor_penalty(params, ml_specs, ml_prior_str)
                return float(sm["mae"]) + auc_term + reg_pen

            best_ml, meta_ml = run_optuna_study(
                study_name=f"{study_prefix}_stageA2_e25",
                specs=ml_specs,
                champion_values=champ_params["engine2_ml_readiness"],
                objective_fn=_obj_ml,
                n_trials=max(4, min(int(request.n_trials_per_stage), max(int(request.n_trials_per_stage) // 2, 12))),
                seed=request.random_seed + 11,
                storage_url=request.study_storage_url,
                enable_slsqp_polish=False,
            )
            cand_params["engine2_ml_readiness"].update(best_ml)
            stage_reports["stage_a2_engine2_ml_readiness"] = meta_ml

            # Full-fit diagnostic (monitoring only — NEVER used for promotion when nested CV is enabled!)
            pf_full_cand, pf_full_mono = evaluate_player_ml_folds(
                player_df, player_folds, cand_params["engine2_ml_readiness"]
            )
            player_full_fit_summary = summarize_player_eval(pf_full_cand)

            # Strict Nested Outer-OOS CV for Player Domain:
            # Tune strictly on inner folds built from `p_fld.train_indices`, score untouched `p_fld.val_indices`!
            p_nested_base_frames: List[pd.DataFrame] = []
            p_nested_cand_frames: List[pd.DataFrame] = []
            p_nested_mono_all = True
            inner_p_trials = max(4, min(int(request.n_trials_per_stage) // 3, 10))

            if enable_nested_cv:
                for pf_i, p_fld in enumerate(player_folds):
                    ev_p_base_f, _ = evaluate_player_ml_folds(player_df, [p_fld], champ_params["engine2_ml_readiness"])
                    if ev_p_base_f.empty:
                        continue
                    p_tr_df = player_df.loc[list(p_fld.train_indices)].reset_index(drop=True)
                    inner_p_folds = build_purged_expanding_folds(
                        p_tr_df["kickoff_utc"],
                        n_folds=2,
                        min_train_fraction=0.45,
                        min_train_rows=max(25, len(p_tr_df) // 2),
                        embargo_days=request.embargo_days,
                    )
                    if inner_p_folds:
                        in_prior_str = _scaled_prior_strength(
                            request.prior_anchor_strength, max(len(p_tr_df) // 10, 20), domain_scale=0.50
                        )

                        def _inner_obj_ml(p_vals: Dict[str, Any], _trial, _df=p_tr_df, _iflds=inner_p_folds, _ps=in_prior_str) -> float:
                            t_ml = {**champ_params["engine2_ml_readiness"], **p_vals}
                            ev_i, mono_i = evaluate_player_ml_folds(_df, _iflds, t_ml)
                            if ev_i.empty or not mono_i:
                                return 9.99
                            sm_i = summarize_player_eval(ev_i)
                            auc_t = -0.15 * float(sm_i["drop_auroc"] - 0.5) if sm_i.get("drop_auroc") is not None else 0.0
                            return float(sm_i["mae"]) + auc_t + prior_anchor_penalty(p_vals, ml_specs, _ps)

                        f_best_ml, _ = run_optuna_study(
                            study_name=f"{study_prefix}_nested_p{pf_i}_e25",
                            specs=ml_specs,
                            champion_values=champ_params["engine2_ml_readiness"],
                            objective_fn=_inner_obj_ml,
                            n_trials=inner_p_trials,
                            seed=request.random_seed + 4000 + pf_i,
                            storage_url=None,
                            enable_slsqp_polish=False,
                        )
                        f_ml_params = {**champ_params["engine2_ml_readiness"], **f_best_ml}
                    else:
                        f_ml_params = dict(champ_params["engine2_ml_readiness"])

                    ev_p_cand_f, mono_f = evaluate_player_ml_folds(player_df, [p_fld], f_ml_params)
                    if not mono_f:
                        p_nested_mono_all = False
                    if not ev_p_cand_f.empty and len(ev_p_cand_f) == len(ev_p_base_f):
                        p_nested_base_frames.append(ev_p_base_f)
                        p_nested_cand_frames.append(ev_p_cand_f)
                        player_fold_diagnostics.append(
                            {
                                "fold_idx": pf_i,
                                "train_n": int(len(p_fld.train_indices)),
                                "val_n": int(len(ev_p_base_f)),
                                "base_mae": round(float(ev_p_base_f["abs_err"].mean()), 5),
                                "cand_mae": round(float(ev_p_cand_f["abs_err"].mean()), 5),
                                "monotone_ok": bool(mono_f),
                            }
                        )

            if enable_nested_cv and p_nested_base_frames and p_nested_cand_frames:
                player_eval_base = pd.concat(p_nested_base_frames, ignore_index=True)
                player_eval_cand = pd.concat(p_nested_cand_frames, ignore_index=True)
                player_monotone_ok = bool(p_nested_mono_all and pf_full_mono)
                player_eval_protocol = "strict_nested_purged_walk_forward"
            else:
                player_eval_base, _ = evaluate_player_ml_folds(player_df, player_folds, champ_params["engine2_ml_readiness"])
                player_eval_cand = pf_full_cand
                player_monotone_ok = bool(pf_full_mono)
                player_eval_protocol = "expanding_purged_oof_fallback"

            if not player_eval_base.empty and not player_eval_cand.empty and len(player_eval_base) == len(player_eval_cand):
                player_bootstrap = paired_block_bootstrap_test(
                    base_losses=player_eval_base["abs_err"].to_numpy(dtype=float),
                    cand_losses=player_eval_cand["abs_err"].to_numpy(dtype=float),
                    block_ids=player_eval_base["matchday_block"].tolist(),
                    n_bootstrap=request.bootstrap_samples,
                    min_improvement=request.min_ml_mae_improvement,
                    seed=request.random_seed + 101,
                )
                merged_p = player_eval_base[["atl_eq", "abs_err"]].rename(columns={"abs_err": "base_loss"}).copy()
                merged_p["cand_loss"] = player_eval_cand["abs_err"].to_numpy(dtype=float)
                med_atl = float(merged_p["atl_eq"].median())
                player_slices = evaluate_slice_non_degradation(
                    merged_p,
                    base_loss_col="base_loss",
                    cand_loss_col="cand_loss",
                    slice_specs={
                        "high_load_atl": merged_p["atl_eq"] >= med_atl,
                        "normal_load_atl": merged_p["atl_eq"] < med_atl,
                    },
                    max_degradation=request.max_slice_degradation_mae,
                    min_slice_n=15,
                )

    # =========================================================================
    # STAGE B: Residual Schedule + Tactical + Venue Shift Calibration (full_match_df)
    # =========================================================================
    stage_b_specs = reg.specs_by_stage(OptimizationStage.STAGE_B_RESIDUAL, target_engines=target_set)
    stage_b_active_names = {
        "short_rest_72h_delta",
        "ample_rest_144h_delta",
        "rest_diff_divisor",
        "rest_diff_cap",
        "prev_et_delta",
        "prev_red_delta",
        "prev_low_poss_delta",
        "eb_k_shrink",
        "venue_att_shift",
        "venue_def_shift",
    }
    stage_b_specs = [s for s in stage_b_specs if s.name in stage_b_active_names]
    if run_tuning and stage_b_specs and not full_match_df.empty:
        champ_b_vals = {sp.name: champ_params[sp.engine_id][sp.name] for sp in stage_b_specs}
        b_prior_str = _scaled_prior_strength(request.prior_anchor_strength, len(full_match_df), domain_scale=0.30)

        def _unpack_b(vals: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            sc_p = dict(cand_params["engine2_schedule_mod"])
            ta_p = dict(cand_params["engine3_tactical"])
            si_p = dict(cand_params["engine_simulation"])
            for sp in stage_b_specs:
                if sp.name in vals:
                    if sp.engine_id == "engine2_schedule_mod":
                        sc_p[sp.name] = vals[sp.name]
                    elif sp.engine_id == "engine3_tactical":
                        ta_p[sp.name] = vals[sp.name]
                    elif sp.engine_id == "engine_simulation":
                        si_p[sp.name] = vals[sp.name]
            ta_p["venue_residual_att"] = si_p["venue_att_shift"]
            ta_p["venue_residual_def"] = si_p["venue_def_shift"]
            return sc_p, ta_p, si_p

        def _obj_stage_b(vals: Dict[str, Any], trial) -> float:
            sc_p, ta_p, si_p = _unpack_b(vals)
            ef, ea = predict_match_panel_expectations(
                full_match_df,
                e1_params=cand_params["engine1_prior"],
                sched_params=sc_p,
                tact_params=ta_p,
                sim_params=si_p,
            )
            lf = float(np.mean(_huber(ef - full_match_df["actual_npxg_for"].to_numpy(dtype=float))))
            la = float(np.mean(_huber(ea - full_match_df["actual_npxg_against"].to_numpy(dtype=float))))
            reg_pen = prior_anchor_penalty(vals, stage_b_specs, b_prior_str)
            return 0.5 * (lf + la) + reg_pen

        best_b, meta_b = run_optuna_study(
            study_name=f"{study_prefix}_stageB_resid",
            specs=stage_b_specs,
            champion_values=champ_b_vals,
            objective_fn=_obj_stage_b,
            n_trials=request.n_trials_per_stage,
            seed=request.random_seed + 23,
            storage_url=request.study_storage_url,
            enable_slsqp_polish=True,
        )
        sc_p, ta_p, si_p = _unpack_b(best_b)
        cand_params["engine2_schedule_mod"].update(sc_p)
        cand_params["engine3_tactical"].update(ta_p)
        cand_params["engine_simulation"].update(si_p)
        stage_reports["stage_b_residual_schedule_tactical"] = meta_b

    # =========================================================================
    # STAGE C: Pass 2 Projection & Probability Calibration (full_match_df)
    # =========================================================================
    stage_c_specs = reg.specs_by_stage(OptimizationStage.STAGE_C_PROJECTION, target_engines=target_set)
    exp_f_full_cand, exp_a_full_cand = predict_match_panel_expectations(
        full_match_df,
        e1_params=cand_params["engine1_prior"],
        sched_params=cand_params["engine2_schedule_mod"],
        tact_params=cand_params["engine3_tactical"],
        sim_params=cand_params["engine_simulation"],
    )

    if run_tuning and stage_c_specs and not full_match_df.empty:
        champ_c_vals = {sp.name: champ_params["engine_simulation"][sp.name] for sp in stage_c_specs}
        c_prior_str = _scaled_prior_strength(request.prior_anchor_strength, len(full_match_df), domain_scale=0.20)

        def _obj_stage_c(vals: Dict[str, Any], trial) -> float:
            trial_sim = {**cand_params["engine_simulation"], **vals}
            ev_df = evaluate_match_probabilities(full_match_df, exp_f_full_cand, exp_a_full_cand, trial_sim)
            win_y = (ev_df["actual_outcome"] == "W").astype(int).to_numpy()
            ece = expected_calibration_error(ev_df["p_win"].to_numpy(), win_y)
            rps_m = float(ev_df["rps"].mean())
            ll_m = float(ev_df["logloss"].mean())
            reg_pen = prior_anchor_penalty(vals, stage_c_specs, c_prior_str)
            return rps_m + 0.08 * ll_m + 0.10 * ece + reg_pen

        best_c, meta_c = run_optuna_study(
            study_name=f"{study_prefix}_stageC_proj",
            specs=stage_c_specs,
            champion_values=champ_c_vals,
            objective_fn=_obj_stage_c,
            n_trials=request.n_trials_per_stage,
            seed=request.random_seed + 37,
            storage_url=request.study_storage_url,
            enable_slsqp_polish=True,
        )
        cand_params["engine_simulation"].update(best_c)
        stage_reports["stage_c_projection_scoreline"] = meta_c

    # =========================================================================
    # V5.0 STRICT NESTED PURGED EXPANDING-WINDOW WALK-FORWARD EVALUATION (Match Domain)
    # =========================================================================
    from src.engine.calibration.feature_registry import (
        evaluate_market_odds_benchmark,
        run_feature_tier_ablation,
        run_model_strategy_comparison,
    )

    nested_base_frames: List[pd.DataFrame] = []
    nested_cand_frames: List[pd.DataFrame] = []
    fold_diagnostics: List[Dict[str, Any]] = []
    inner_trials = max(6, min(int(request.n_trials_per_stage) // 2, 16))
    e1_tune_specs = [
        s for s in reg.get("engine1_prior").tunable_specs()
        if s.name in ("bayesian_k", "league_prior_npxg", "league_prior_npxga")
    ] if "engine1_prior" in target_set else []

    if run_tuning and enable_nested_cv:
        for f_i, fld in enumerate(match_folds):
            tr_df = match_df.loc[list(fld.train_indices)].reset_index(drop=True)
            va_df = match_df.loc[list(fld.val_indices)].reset_index(drop=True)
            if tr_df.empty or va_df.empty:
                continue

            bf_va, ba_va = predict_match_panel_expectations(
                va_df,
                e1_params=champ_params["engine1_prior"],
                sched_params=champ_params["engine2_schedule_mod"],
                tact_params=champ_params["engine3_tactical"],
                sim_params=champ_params["engine_simulation"],
            )
            ev_va_base = evaluate_match_probabilities(va_df, bf_va, ba_va, champ_params["engine_simulation"])
            nested_base_frames.append(ev_va_base)

            f_params = {eid: dict(vals) for eid, vals in champ_params.items()}
            f_e1_str = _scaled_prior_strength(request.prior_anchor_strength, len(tr_df), domain_scale=0.30)
            f_b_str = _scaled_prior_strength(request.prior_anchor_strength, len(tr_df), domain_scale=0.30)
            f_c_str = _scaled_prior_strength(request.prior_anchor_strength, len(tr_df), domain_scale=0.20)

            if e1_tune_specs:
                def _f_obj_e1(p_vals: Dict[str, Any], _trial, _tr=tr_df, _fp=f_params, _ps=f_e1_str) -> float:
                    t_e1 = {**_fp["engine1_prior"], **p_vals}
                    ef, ea = predict_match_panel_expectations(
                        _tr, t_e1, _fp["engine2_schedule_mod"], _fp["engine3_tactical"], _fp["engine_simulation"]
                    )
                    lf = float(np.mean(_huber(ef - _tr["actual_npxg_for"].to_numpy(dtype=float))))
                    la = float(np.mean(_huber(ea - _tr["actual_npxg_against"].to_numpy(dtype=float))))
                    return 0.5 * (lf + la) + prior_anchor_penalty(p_vals, e1_tune_specs, _ps)

                f_best_e1, _ = run_optuna_study(
                    study_name=f"{study_prefix}_nested_f{f_i}_e1",
                    specs=e1_tune_specs,
                    champion_values=champ_params["engine1_prior"],
                    objective_fn=_f_obj_e1,
                    n_trials=inner_trials,
                    seed=request.random_seed + 1000 + f_i,
                    storage_url=None,
                    enable_slsqp_polish=True,
                )
                f_params["engine1_prior"].update(f_best_e1)

            if stage_b_specs:
                f_champ_b = {sp.name: champ_params[sp.engine_id][sp.name] for sp in stage_b_specs}

                def _f_unpack_b(vals: Mapping[str, Any], _fp=f_params):
                    sc_p = dict(_fp["engine2_schedule_mod"])
                    ta_p = dict(_fp["engine3_tactical"])
                    si_p = dict(_fp["engine_simulation"])
                    for sp in stage_b_specs:
                        if sp.name in vals:
                            if sp.engine_id == "engine2_schedule_mod":
                                sc_p[sp.name] = vals[sp.name]
                            elif sp.engine_id == "engine3_tactical":
                                ta_p[sp.name] = vals[sp.name]
                            elif sp.engine_id == "engine_simulation":
                                si_p[sp.name] = vals[sp.name]
                    ta_p["venue_residual_att"] = si_p["venue_att_shift"]
                    ta_p["venue_residual_def"] = si_p["venue_def_shift"]
                    return sc_p, ta_p, si_p

                def _f_obj_b(vals: Dict[str, Any], _trial, _tr=tr_df, _fp=f_params, _ps=f_b_str) -> float:
                    sc_p, ta_p, si_p = _f_unpack_b(vals, _fp)
                    ef, ea = predict_match_panel_expectations(_tr, _fp["engine1_prior"], sc_p, ta_p, si_p)
                    lf = float(np.mean(_huber(ef - _tr["actual_npxg_for"].to_numpy(dtype=float))))
                    la = float(np.mean(_huber(ea - _tr["actual_npxg_against"].to_numpy(dtype=float))))
                    return 0.5 * (lf + la) + prior_anchor_penalty(vals, stage_b_specs, _ps)

                f_best_b, _ = run_optuna_study(
                    study_name=f"{study_prefix}_nested_f{f_i}_b",
                    specs=stage_b_specs,
                    champion_values=f_champ_b,
                    objective_fn=_f_obj_b,
                    n_trials=inner_trials,
                    seed=request.random_seed + 2000 + f_i,
                    storage_url=None,
                    enable_slsqp_polish=True,
                )
                sc_p, ta_p, si_p = _f_unpack_b(f_best_b, f_params)
                f_params["engine2_schedule_mod"].update(sc_p)
                f_params["engine3_tactical"].update(ta_p)
                f_params["engine_simulation"].update(si_p)

            if stage_c_specs:
                f_champ_c = {sp.name: champ_params["engine_simulation"][sp.name] for sp in stage_c_specs}
                tr_ef, tr_ea = predict_match_panel_expectations(
                    tr_df,
                    f_params["engine1_prior"],
                    f_params["engine2_schedule_mod"],
                    f_params["engine3_tactical"],
                    f_params["engine_simulation"],
                )

                def _f_obj_c(vals: Dict[str, Any], _trial, _tr=tr_df, _ef=tr_ef, _ea=tr_ea, _fp=f_params, _ps=f_c_str) -> float:
                    t_sim = {**_fp["engine_simulation"], **vals}
                    ev_t = evaluate_match_probabilities(_tr, _ef, _ea, t_sim)
                    win_y = (ev_t["actual_outcome"] == "W").astype(int).to_numpy()
                    ece = expected_calibration_error(ev_t["p_win"].to_numpy(), win_y)
                    return float(ev_t["rps"].mean()) + 0.08 * float(ev_t["logloss"].mean()) + 0.10 * ece + prior_anchor_penalty(
                        vals, stage_c_specs, _ps
                    )

                f_best_c, _ = run_optuna_study(
                    study_name=f"{study_prefix}_nested_f{f_i}_c",
                    specs=stage_c_specs,
                    champion_values=f_champ_c,
                    objective_fn=_f_obj_c,
                    n_trials=inner_trials,
                    seed=request.random_seed + 3000 + f_i,
                    storage_url=None,
                    enable_slsqp_polish=True,
                )
                f_params["engine_simulation"].update(f_best_c)

            cf_va, ca_va = predict_match_panel_expectations(
                va_df,
                e1_params=f_params["engine1_prior"],
                sched_params=f_params["engine2_schedule_mod"],
                tact_params=f_params["engine3_tactical"],
                sim_params=f_params["engine_simulation"],
            )
            ev_va_cand = evaluate_match_probabilities(va_df, cf_va, ca_va, f_params["engine_simulation"])
            nested_cand_frames.append(ev_va_cand)
            fold_diagnostics.append(
                {
                    "fold_idx": f_i,
                    "train_n": int(len(tr_df)),
                    "val_n": int(len(va_df)),
                    "base_rps": round(float(ev_va_base["rps"].mean()), 5),
                    "cand_rps": round(float(ev_va_cand["rps"].mean()), 5),
                    "base_npxg_mae": round(float(ev_va_base["npxg_mae"].mean()), 5),
                    "cand_npxg_mae": round(float(ev_va_cand["npxg_mae"].mean()), 5),
                }
            )

    exp_f_eval_cand, exp_a_eval_cand = predict_match_panel_expectations(
        eval_match_df,
        e1_params=cand_params["engine1_prior"],
        sched_params=cand_params["engine2_schedule_mod"],
        tact_params=cand_params["engine3_tactical"],
        sim_params=cand_params["engine_simulation"],
    )

    if enable_nested_cv and nested_base_frames and nested_cand_frames:
        match_eval_base = pd.concat(nested_base_frames, ignore_index=True)
        match_eval_cand = pd.concat(nested_cand_frames, ignore_index=True)
        eval_protocol = "strict_nested_purged_walk_forward"
    else:
        exp_f_base, exp_a_base = predict_match_panel_expectations(
            eval_match_df,
            e1_params=champ_params["engine1_prior"],
            sched_params=champ_params["engine2_schedule_mod"],
            tact_params=champ_params["engine3_tactical"],
            sim_params=champ_params["engine_simulation"],
        )
        match_eval_base = evaluate_match_probabilities(eval_match_df, exp_f_base, exp_a_base, champ_params["engine_simulation"])
        match_eval_cand = evaluate_match_probabilities(eval_match_df, exp_f_eval_cand, exp_a_eval_cand, cand_params["engine_simulation"])
        eval_protocol = "expanding_purged_oof_fallback"

    # Full-fit optimistic diagnostic (for explicit overfitting-gap monitoring only — NEVER used for promotion!)
    full_fit_eval_cand = evaluate_match_probabilities(eval_match_df, exp_f_eval_cand, exp_a_eval_cand, cand_params["engine_simulation"])
    full_fit_summary = summarize_match_eval(full_fit_eval_cand)

    match_base_summary = summarize_match_eval(match_eval_base)
    match_cand_summary = summarize_match_eval(match_eval_cand)

    # Feature Tier Ablation, Nested Strategy Comparison & Market Odds Benchmark
    feature_ablation = (
        run_feature_tier_ablation(match_df, match_folds, champ_params, feature_tiers=feature_tiers)
        if run_ablation
        else {"available": False, "reason": f"skipped_by_mode_{mode_norm}"}
    )
    strategy_comparison = (
        run_model_strategy_comparison(
            match_df,
            match_folds,
            champ_params,
            feature_tiers=feature_tiers,
            embargo_days=request.embargo_days,
            bootstrap_samples=request.bootstrap_samples,
            seed=request.random_seed,
        )
        if run_strategy
        else {"available": False, "reason": f"skipped_by_mode_{mode_norm}"}
    )
    market_benchmark = (
        evaluate_market_odds_benchmark(match_eval_cand, match_df)
        if enable_market_benchmark
        else {"available": False, "reason": "disabled_by_spec"}
    )

    match_bootstrap_rps = paired_block_bootstrap_test(
        base_losses=match_eval_base["rps"].to_numpy(dtype=float),
        cand_losses=match_eval_cand["rps"].to_numpy(dtype=float),
        block_ids=match_eval_base["matchday_block"].tolist(),
        n_bootstrap=request.bootstrap_samples,
        min_improvement=request.min_rps_improvement,
        seed=request.random_seed + 201,
    )
    match_bootstrap_npxg = paired_block_bootstrap_test(
        base_losses=match_eval_base["npxg_mae"].to_numpy(dtype=float),
        cand_losses=match_eval_cand["npxg_mae"].to_numpy(dtype=float),
        block_ids=match_eval_base["matchday_block"].tolist(),
        n_bootstrap=request.bootstrap_samples,
        min_improvement=max(0.005, float(request.min_rps_improvement) * 2.5),
        seed=request.random_seed + 202,
    )

    merged_m = match_eval_base[["home_rest_hours", "is_home_favorite", "rps"]].rename(columns={"rps": "base_loss"}).copy()
    merged_m["cand_loss"] = match_eval_cand["rps"].to_numpy(dtype=float)
    match_slices = evaluate_slice_non_degradation(
        merged_m,
        base_loss_col="base_loss",
        cand_loss_col="cand_loss",
        slice_specs={
            "home_favorite": merged_m["is_home_favorite"],
            "underdog_or_even": ~merged_m["is_home_favorite"],
            "short_rest_under_96h": merged_m["home_rest_hours"] < 96.0,
            "normal_rest_96h_plus": merged_m["home_rest_hours"] >= 96.0,
        },
        max_degradation=request.max_slice_degradation_rps,
        min_slice_n=6,
    )

    # =========================================================================
    # STAGE D: Player Context Expectations (Schedule + Game-State Multi-Task GLM/Huber)
    # =========================================================================
    ctx_panel_meta: Dict[str, Any] = {"rows": 0}
    stage_d_res: Dict[str, Any] = {"available": False, "domain_gate_passed": False}
    if run_tuning and "engine_player_context" in target_set:
        ctx_df, ctx_panel_meta = build_player_context_raw_panel(
            lake_conn,
            cfg,
            scope=request.dataset_scope,
            training_cache=training_cache,
        )
        ctx_space = reg.get("engine_player_context")
        if ctx_space is not None and not ctx_df.empty:
            stage_d_res = run_stage_d_player_context_calibration(
                ctx_df,
                ctx_space,
                champ_params["engine_player_context"],
                n_outer_folds=min(request.n_outer_folds, 4),
                n_trials=max(6, min(int(request.n_trials_per_stage), 20)),
                embargo_days=request.embargo_days,
                prior_strength=request.prior_anchor_strength,
                bootstrap_samples=request.bootstrap_samples,
                min_improvement=max(0.002, float(request.min_ml_mae_improvement)),
                seed=request.random_seed + 601,
                study_prefix=f"{study_prefix}_stageD_ctx",
                storage_url=request.study_storage_url,
                enable_nested_cv=enable_nested_cv,
            )
            if stage_d_res.get("available") and stage_d_res.get("candidate_params"):
                cand_params["engine_player_context"].update(stage_d_res["candidate_params"])
            stage_reports["stage_d_player_context"] = stage_d_res.get("stage_meta", {})

    # =========================================================================
    # STAGE E: Dual-Paradigm Offline RL & Physical Expectation (Banister-MDP DP + PEVI-FQI)
    # =========================================================================
    mdp_panel_meta: Dict[str, Any] = {"rows": 0}
    stage_e_res: Dict[str, Any] = {
        "available": False,
        "domain_gate_passed": False,
        "policy_mode": "CONSERVATIVE_RULE_FALLBACK",
    }
    if run_tuning and "engine2_physical_rl" in target_set:
        mdp_df, mdp_panel_meta = build_player_mdp_raw_panel(
            lake_conn,
            cfg,
            scope=request.dataset_scope,
            feature_cache=feature_cache,
            training_cache=training_cache,
        )
        rl_space = reg.get("engine2_physical_rl")
        if rl_space is not None and not mdp_df.empty:
            eff_ctx_for_e = (
                cand_params["engine_player_context"]
                if stage_d_res.get("domain_gate_passed")
                else champ_params["engine_player_context"]
            )
            stage_e_res = run_stage_e_physical_rl_calibration(
                mdp_df,
                rl_space,
                champ_params["engine2_physical_rl"],
                eff_ctx_for_e,
                n_outer_folds=min(request.n_outer_folds, 4),
                n_trials=max(6, min(int(request.n_trials_per_stage), 16)),
                bootstrap_samples=request.bootstrap_samples,
                min_improvement=max(0.002, float(request.min_ml_mae_improvement)),
                seed=request.random_seed + 701,
                study_prefix=f"{study_prefix}_stageE_rl",
                storage_url=request.study_storage_url,
            )
            if stage_e_res.get("available") and stage_e_res.get("candidate_params"):
                cand_params["engine2_physical_rl"].update(stage_e_res["candidate_params"])
            stage_reports["stage_e_physical_rl"] = stage_e_res.get("stage_meta", {})
            # Persist fitted L4 RL artifact in ModelCacheStore for <5ms Pass-0 inference
            fitted_art = stage_e_res.get("fitted_artifact")
            if isinstance(fitted_art, dict) and fitted_art:
                try:
                    mstore = ModelCacheStore()
                    rl_param_hash = compute_param_values_hash(cand_params["engine2_physical_rl"])[:8]
                    mstore.save_json_artifact(
                        scope=f"physical_rl_{request.dataset_scope.league_slug}_{ver_fp}_{rl_param_hash}",
                        fingerprint=db_fp,
                        payload=fitted_art,
                    )
                except Exception as exc:
                    logger.warning("Failed to cache Stage-E RL fitted artifact: %s", exc)

    # 4-Domain Independent Promotion Router (Match | Readiness | PlayerContext | PhysicalRL)
    # Strictly governed by Nested Outer-OOS: Stage E failure NEVER blocks Stage D!
    match_domain_engines = ("engine1_prior", "engine2_schedule_mod", "engine3_tactical", "engine_simulation")
    match_improved_stat = bool(
        run_tuning
        and (match_bootstrap_rps.get("statistically_significant") or match_bootstrap_npxg.get("statistically_significant"))
        and match_slices.get("passed", False)
        and (float(match_cand_summary.get("mean_rps", 1.0)) <= float(match_base_summary.get("mean_rps", 1.0)) + 0.001)
    )
    player_improved_stat = bool(
        run_tuning
        and player_bootstrap.get("statistically_significant", False)
        and player_slices.get("passed", False)
        and player_monotone_ok
    )
    player_ctx_improved_stat = bool(run_tuning and stage_d_res.get("domain_gate_passed", False))
    physical_rl_improved_stat = bool(run_tuning and stage_e_res.get("domain_gate_passed", False))

    promoted_engines: List[str] = []
    candidate_packs: Dict[str, Dict[str, Any]] = {}
    param_diffs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    ts_now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"

    for eid in reg.engine_ids():
        if eid not in target_set:
            continue
        if eid in match_domain_engines:
            dom_pass = match_improved_stat
            val_metrics_pack = {
                "champion": match_base_summary,
                "candidate": match_cand_summary,
                "bootstrap_rps": match_bootstrap_rps,
            }
        elif eid == "engine2_ml_readiness":
            dom_pass = player_improved_stat
            val_metrics_pack = {
                "champion": summarize_player_eval(player_eval_base),
                "candidate": summarize_player_eval(player_eval_cand),
                "bootstrap_mae": player_bootstrap,
            }
        elif eid == "engine_player_context":
            dom_pass = player_ctx_improved_stat
            val_metrics_pack = {
                "champion": stage_d_res.get("champion", {}),
                "candidate": stage_d_res.get("candidate", {}),
                "bootstrap_composite": stage_d_res.get("bootstrap_composite", {}),
            }
        elif eid == "engine2_physical_rl":
            dom_pass = physical_rl_improved_stat
            val_metrics_pack = {
                "policy_mode": stage_e_res.get("policy_mode", "CONSERVATIVE_RULE_FALLBACK"),
                "ope_summary": stage_e_res.get("ope_summary", {}),
                "bootstrap_mbdp_vs_full": stage_e_res.get("bootstrap_mbdp_vs_full", {}),
            }
        else:
            dom_pass = False
            val_metrics_pack = {}

        ediff: Dict[str, Dict[str, Any]] = {}
        for k, cv in cand_params[eid].items():
            bv = champ_params[eid].get(k)
            if isinstance(cv, float) and isinstance(bv, (int, float)):
                if abs(float(cv) - float(bv)) > 1e-5:
                    ediff[k] = {"champion": round(float(bv), 5), "candidate": round(float(cv), 5)}
            elif cv != bv:
                ediff[k] = {"champion": bv, "candidate": cv}
        if ediff:
            param_diffs[eid] = ediff

        sp = reg.get(eid)
        assert sp is not None
        next_ver = pstore.next_version(request.param_scope, eid)
        cur_pack = pstore.load_pack(request.param_scope, eid)
        pack = ParamPack(
            engine_id=eid,
            scope=request.param_scope,
            version=next_ver,
            schema_version=sp.schema_version,
            values=cand_params[eid],
            created_utc=ts_now,
            parent_version=cur_pack.version if cur_pack is not None else None,
            corpus_fingerprint=db_fp,
            dataset_summary={
                "league_slug": request.dataset_scope.league_slug,
                "league_id": request.dataset_scope.league_id,
                "competition_only": request.dataset_scope.competition_only,
                "season_only": request.dataset_scope.season_only,
                "match_rows": int(len(match_df)),
                "eval_match_rows": int(len(eval_match_df)),
                "player_rows": int(len(player_df)),
                "player_context_rows": int(ctx_panel_meta.get("rows", 0)),
                "player_mdp_rows": int(mdp_panel_meta.get("rows", 0)),
            },
            validation_metrics=val_metrics_pack,
            instruction_summary=request.instruction_summary,
        )
        candidate_packs[eid] = pack.to_dict()
        if dom_pass and ediff:
            promoted_engines.append(eid)

    promoted_overrides = {
        eid: (cand_params[eid] if eid in promoted_engines else champ_params[eid])
        for eid in reg.engine_ids()
    }

    any_promoted = len(promoted_engines) > 0
    status = "PROMOTION_CANDIDATE_READY" if any_promoted else "NO_SIGNIFICANT_IMPROVEMENT"
    logger.info(
        "Engine 4 V6.0 calibration finished: mode=%s status=%s promoted=%s rps=%s->%s rl_mode=%s",
        mode_norm,
        status,
        promoted_engines,
        match_base_summary.get("mean_rps"),
        match_cand_summary.get("mean_rps"),
        stage_e_res.get("policy_mode"),
    )

    return {
        "available": True,
        "status": status,
        "iteration_mode": mode_norm,
        "any_promoted": any_promoted,
        "promoted_engines": promoted_engines,
        "request": request.to_dict(),
        "corpus_fingerprint": db_fp,
        "param_schema_fingerprint": schema_fp,
        "champion_bundle_fingerprint": champ_bundle.bundle_fingerprint,
        "candidate_bundle_fingerprint": compute_param_values_hash(promoted_overrides)[:12],
        "dataset_meta": {
            "match_panel": match_meta,
            "player_panel": player_meta,
            "player_context_panel": ctx_panel_meta,
            "player_mdp_panel": mdp_panel_meta,
            "n_match_folds": len(match_folds),
            "n_eval_matches": int(len(eval_match_df)),
        },
        "stage_reports": stage_reports,
        "evaluation": {
            "evaluation_protocol": eval_protocol,
            "player_evaluation_protocol": player_eval_protocol,
            "match_domain": {
                "champion": match_base_summary,
                "candidate": match_cand_summary,
                "full_fit_diagnostic": full_fit_summary,
                "nested_fold_diagnostics": fold_diagnostics,
                "bootstrap_rps": match_bootstrap_rps,
                "bootstrap_npxg_mae": match_bootstrap_npxg,
                "slice_non_degradation": match_slices,
                "domain_gate_passed": match_improved_stat,
            },
            "player_domain": {
                "evaluation_protocol": player_eval_protocol,
                "champion": summarize_player_eval(player_eval_base),
                "candidate": summarize_player_eval(player_eval_cand),
                "full_fit_diagnostic": player_full_fit_summary,
                "nested_fold_diagnostics": player_fold_diagnostics,
                "bootstrap_mae": player_bootstrap,
                "slice_non_degradation": player_slices,
                "physiological_monotone_ok": player_monotone_ok,
                "domain_gate_passed": player_improved_stat,
            },
            "player_context_domain": {
                "available": bool(stage_d_res.get("available", False)),
                "evaluation_protocol": stage_d_res.get("evaluation_protocol", "not_run"),
                "champion": stage_d_res.get("champion", {}),
                "candidate": stage_d_res.get("candidate", {}),
                "bootstrap_composite": stage_d_res.get("bootstrap_composite", {}),
                "slice_non_degradation": stage_d_res.get("slice_non_degradation", {}),
                "nested_fold_diagnostics": stage_d_res.get("nested_fold_diagnostics", []),
                "stage_meta": stage_d_res.get("stage_meta", {}),
                "domain_gate_passed": player_ctx_improved_stat,
            },
            "physical_rl_domain": {
                "available": bool(stage_e_res.get("available", False)),
                "policy_mode": stage_e_res.get("policy_mode", "CONSERVATIVE_RULE_FALLBACK"),
                "evaluation_protocol": stage_e_res.get("evaluation_protocol", "not_run"),
                "support_diagnostics": stage_e_res.get("support_diagnostics", {}),
                "ope_summary": stage_e_res.get("ope_summary", {}),
                "bootstrap_mbdp_vs_full": stage_e_res.get("bootstrap_mbdp_vs_full", {}),
                "bootstrap_pevi_vs_full": stage_e_res.get("bootstrap_pevi_vs_full", {}),
                "nested_fold_diagnostics": stage_e_res.get("nested_fold_diagnostics", []),
                "domain_gate_passed": physical_rl_improved_stat,
            },
            "feature_ablation": feature_ablation,
            "strategy_comparison": strategy_comparison,
            "market_odds_benchmark": market_benchmark,
        },
        "param_diffs": param_diffs,
        "candidate_packs": candidate_packs,
        "champion_params": champ_params,
        "candidate_params": cand_params,
        "promoted_overrides": promoted_overrides,
    }
