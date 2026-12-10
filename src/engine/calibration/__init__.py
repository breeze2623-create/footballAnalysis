from src.engine.calibration.cv_splitter import PurgedFold, build_purged_expanding_folds
from src.engine.calibration.dataset_builder import (
    build_causal_match_training_panel,
    build_causal_player_training_panel,
)
from src.engine.calibration.feature_registry import (
    FEATURE_GROUPS,
    MARKET_BENCHMARK_COLUMNS,
    evaluate_market_odds_benchmark,
    run_feature_tier_ablation,
    run_model_strategy_comparison,
)
from src.engine.calibration.pipeline import run_engine4_calibration
from src.engine.calibration.significance import (
    brier_3way,
    evaluate_slice_non_degradation,
    expected_calibration_error,
    multiclass_logloss,
    paired_block_bootstrap_test,
    rps_3way,
)

__all__ = [
    "PurgedFold",
    "build_purged_expanding_folds",
    "build_causal_match_training_panel",
    "build_causal_player_training_panel",
    "FEATURE_GROUPS",
    "MARKET_BENCHMARK_COLUMNS",
    "run_feature_tier_ablation",
    "run_model_strategy_comparison",
    "evaluate_market_odds_benchmark",
    "run_engine4_calibration",
    "rps_3way",
    "multiclass_logloss",
    "brier_3way",
    "expected_calibration_error",
    "paired_block_bootstrap_test",
    "evaluate_slice_non_degradation",
]
