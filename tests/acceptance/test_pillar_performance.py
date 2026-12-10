from __future__ import annotations

from src.app.services.acceptance_service import evaluate_performance_pillar


def test_pillar_performance_latency_memory_and_cache_equivalence(acceptance_env):
    """
    Pillar 3 (Performance): Independently enforces cold/warm latency budgets, peak traced memory,
    zero-drift cold-vs-warm numerical equivalence (< 1e-9), and bounded regression vs Champion.
    """
    res = evaluate_performance_pillar(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        candidate_overrides=acceptance_env["candidate_overrides"],
    )
    assert res.pillar == "performance"
    assert res.passed is True, f"Performance pillar failures: {res.failures}"
    assert res.score == 100.0
    assert res.metrics["cold_warm_lambda_diff"] < 1e-9
    assert res.metrics["peak_traced_memory_mb"] < 320.0
