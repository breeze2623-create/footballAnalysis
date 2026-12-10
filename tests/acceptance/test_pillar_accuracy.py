from __future__ import annotations

from src.app.services.acceptance_service import evaluate_accuracy_pillar
from src.contracts.param_protocol import DatasetScopeSpec, OptimizationRequest
from src.engine.facade import QuantEngineFacade
from src.storage.cache_store import FeatureCacheStore, TrainingSetCacheStore
from src.storage.duckdb_client import DuckDBClient


def test_pillar_accuracy_standalone_backtest_and_monotonicity(acceptance_env):
    """Pillar 1 (Accuracy): Standalone walk-forward backtests & physiological monotonicity pass cleanly."""
    res = evaluate_accuracy_pillar(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        candidate_overrides=acceptance_env["candidate_overrides"],
    )
    assert res.pillar == "accuracy"
    assert res.passed is True, f"Accuracy pillar failures: {res.failures}"
    assert res.score == 100.0
    assert res.checks_total >= 1


def test_pillar_accuracy_with_engine4_optuna_calibration(acceptance_env, tmp_path):
    """Pillar 1 (Accuracy): Engine 4 Optuna out-of-fold evaluation satisfies RPS/MAE/ECE/slice/monotonicity gates."""
    req = OptimizationRequest(
        request_id="accept_acc_opt",
        dataset_scope=DatasetScopeSpec(
            league_id=55,
            league_slug="serie-a",
            competition_only=True,
            season_only=True,
            min_valid_matches=10,
        ),
        target_engines=("engine1_prior", "engine2_schedule_mod", "engine2_ml_readiness", "engine3_tactical", "engine_simulation"),
        param_scope="league:serie_a",
        n_trials_per_stage=6,
        n_outer_folds=3,
        embargo_days=2,
        random_seed=42,
        bootstrap_samples=100,
    )
    with DuckDBClient(acceptance_env["lake_path"]) as ldb:
        facade = QuantEngineFacade(
            ldb.conn,
            acceptance_env["cfg"],
            corpus_conn=ldb.conn,
            feature_cache=FeatureCacheStore(features_dir=tmp_path / "features"),
            params_dir=tmp_path / "params",
        )
        cal = facade.run_parameter_optimization(
            request=req,
            lake_conn=ldb.conn,
            training_cache=TrainingSetCacheStore(training_sets_dir=tmp_path / "tsets"),
        )
    assert cal["available"] is True
    res = evaluate_accuracy_pillar(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        calibration_result=cal,
        candidate_overrides=cal["candidate_params"],
    )
    assert res.passed is True, f"Optuna accuracy pillar failures: {res.failures}"
    assert res.metrics["player_domain"]["physiological_monotone_ok"] is True
