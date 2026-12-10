from __future__ import annotations

from src.app.services.acceptance_service import (
    evaluate_architecture_stability_pillar,
    run_four_pillar_acceptance,
)


def test_pillar_architecture_stability_compat_dag_and_immutability(acceptance_env):
    """
    Pillar 4 (Architecture Stability): Independently verifies contract compatibility gate (L0/L1/L2),
    AST single-entrypoint firewall, V2.1 SHA-256 read-only lock, EngineRegistry DAG acyclicity,
    and deep EngineRunSnapshot immutability.
    """
    res = evaluate_architecture_stability_pillar(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        candidate_overrides=acceptance_env["candidate_overrides"],
    )
    assert res.pillar == "architecture_stability"
    assert res.passed is True, f"Architecture stability failures: {res.failures}"
    assert res.score == 100.0
    assert res.metrics["snapshot_immutable"] is True
    assert res.metrics["compatibility_status"] in ("PASS", "PASS_WITH_ADDITIONS", "WARN")
    assert "engine4_calibration" in res.metrics["dag_execution_order"]


def test_full_four_pillar_acceptance_scorecard(acceptance_env):
    """Unified four-pillar scorecard aggregates all 4 independent pillars cleanly."""
    sc = run_four_pillar_acceptance(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        candidate_overrides=acceptance_env["candidate_overrides"],
    )
    assert sc.overall_passed is True
    assert set(sc.pillars.keys()) == {"accuracy", "report_quality", "performance", "architecture_stability"}
    assert all(p.passed for p in sc.pillars.values())
    assert sc.baseline_fingerprint != sc.candidate_fingerprint
