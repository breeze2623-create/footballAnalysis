from datetime import datetime
from unittest.mock import patch

import src.engine.ml_readiness.backtest as bt_mod
import src.engine.ml_readiness.causal_panel as cp_mod
import src.engine.ml_readiness.pipeline as pipe_mod
from src.engine.facade import QuantEngineFacade
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.duckdb_client import DuckDBClient
from tests.test_engine2_ml_readiness import _seed_synthetic_fatigue_db


def test_facade_cache_numerical_equivalence_and_deduplication(tmp_path, ac_milan_cfg):
    """QuantEngineFacade must eliminate redundant causal panel recomputations and produce identical cold vs warm results."""
    db_path = _seed_synthetic_fatigue_db(tmp_path / "eq.duckdb", n_matches=10)
    f_cache = FeatureCacheStore(features_dir=tmp_path / "features")
    m_cache = ModelCacheStore(models_dir=tmp_path / "models")
    ref1 = datetime(2026, 11, 6, 12, 0, 0)
    ref2 = datetime(2026, 11, 6, 12, 5, 30)  # 5m30s later, same unchanged DB -> must still hit cache!

    with DuckDBClient(db_path) as db:
        # 1. Baseline uncached run
        res_uncached = QuantEngineFacade(db.conn, ac_milan_cfg, use_cache=False).run_full_suite(ref_utc=ref1)

        # 2. Cold cached run: verify panel computation is deduplicated (<= 2 calls: latest + pre-match; down from 4)
        with patch.object(cp_mod, "_compute_causal_panel_from_tables", wraps=cp_mod._compute_causal_panel_from_tables) as spy_panel:
            res_cold = QuantEngineFacade(
                db.conn, ac_milan_cfg, use_cache=True, feature_cache=f_cache, model_cache=m_cache
            ).run_full_suite(ref_utc=ref1)
            assert spy_panel.call_count == 2, f"Expected 2 causal panel builds on cold suite, got {spy_panel.call_count}"

        # 3. Warm cached run at a later clock timestamp: ZERO panel builds & ZERO walk-forward recomputations!
        with patch.object(cp_mod, "_compute_causal_panel_from_tables", wraps=cp_mod._compute_causal_panel_from_tables) as spy_panel_warm, \
             patch.object(pipe_mod, "run_walk_forward_backtest", wraps=bt_mod.run_walk_forward_backtest) as spy_bt_warm:
            res_warm = QuantEngineFacade(
                db.conn, ac_milan_cfg, use_cache=True, feature_cache=f_cache, model_cache=m_cache
            ).run_full_suite(ref_utc=ref2)
            assert spy_panel_warm.call_count == 0, f"Expected 0 panel builds on warm cache, got {spy_panel_warm.call_count}"
            assert spy_bt_warm.call_count == 0, f"Expected 0 walk-forward runs on warm cache, got {spy_bt_warm.call_count}"

    # Verify strict numerical equivalence across uncached, cold-cached, and warm-cached outputs
    for other in (res_cold, res_warm):
        p_base = {p["player_id"]: p for p in res_uncached["engine2_ml"]["players"]}
        p_oth = {p["player_id"]: p for p in other["engine2_ml"]["players"]}
        assert set(p_base.keys()) == set(p_oth.keys())
        for pid in p_base:
            for field in (
                "readiness_score",
                "physiological_freshness",
                "athletic_trend_score",
                "predicted_athletic_delta_sigma",
                "atl_eq",
                "kalman_level",
            ):
                assert abs(p_base[pid][field] - p_oth[pid][field]) < 1e-12, f"Drift on pid={pid} field={field}"
        assert res_uncached["engine2_ml"]["squad_readiness_bridge"]["orthogonal_deltas"] == other["engine2_ml"]["squad_readiness_bridge"]["orthogonal_deltas"]
        assert res_uncached["physical_audit"]["player_audit_rows"] == other["physical_audit"]["player_audit_rows"]


def test_cached_engine_preserves_strict_zero_future_leakage(tmp_path, ac_milan_cfg):
    """Even with shared L3/L4 caches enabled, mutating future match 10 must produce ZERO leakage before match 10."""
    db_clean = _seed_synthetic_fatigue_db(tmp_path / "c_clean.duckdb", n_matches=10, mutate_last_match=False)
    db_mut = _seed_synthetic_fatigue_db(tmp_path / "c_mut.duckdb", n_matches=10, mutate_last_match=True)
    f_cache = FeatureCacheStore(features_dir=tmp_path / "shared_features")
    m_cache = ModelCacheStore(models_dir=tmp_path / "shared_models")

    # Populate cache with FULL mutated DB first (worst-case adversarial cache state!)
    with DuckDBClient(db_mut) as db_m:
        QuantEngineFacade(db_m.conn, ac_milan_cfg, feature_cache=f_cache, model_cache=m_cache).run_full_suite(
            ref_utc=datetime(2026, 11, 6, 12, 0, 0)
        )

    # Now evaluate strictly BEFORE match 10 (Nov 2 < Nov 4) on both clean & mutated DBs sharing the same cache dirs
    cutoff = datetime(2026, 11, 2, 12, 0, 0)
    with DuckDBClient(db_clean) as c1, DuckDBClient(db_mut) as c2:
        r1 = QuantEngineFacade(c1.conn, ac_milan_cfg, feature_cache=f_cache, model_cache=m_cache).run_full_suite(
            ref_utc=cutoff, include_backtest=False
        )
        r2 = QuantEngineFacade(c2.conn, ac_milan_cfg, feature_cache=f_cache, model_cache=m_cache).run_full_suite(
            ref_utc=cutoff, include_backtest=False
        )

    m1 = {p["player_id"]: p for p in r1["engine2_ml"]["players"]}
    m2 = {p["player_id"]: p for p in r2["engine2_ml"]["players"]}
    assert set(m1.keys()) == set(m2.keys())
    for pid in m1:
        for field in ("readiness_score", "physiological_freshness", "athletic_trend_score", "atl_eq", "kalman_level"):
            assert abs(m1[pid][field] - m2[pid][field]) < 1e-12


def test_team_agnostic_default_replay_players_auto_selection(tmp_path, ac_milan_cfg):
    """When config has no default_replay_players, backtest dynamically picks top 4 outfielders + primary GK."""
    db_path = _seed_synthetic_fatigue_db(tmp_path / "auto_replay.duckdb", n_matches=6)
    generic_cfg = dict(ac_milan_cfg)
    generic_cfg.pop("default_replay_players", None)

    with DuckDBClient(db_path) as db:
        out = QuantEngineFacade(db.conn, generic_cfg, use_cache=False).run_fatigue_backtest(
            replay_players=None,
            ref_utc=datetime(2026, 11, 6, 12, 0, 0),
        )
    replays = out["player_replays"]
    assert len(replays) == 5
    assert "Mike Maignan" in replays
    assert all(len(v) == 6 for v in replays.values())
