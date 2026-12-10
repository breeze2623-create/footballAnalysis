from __future__ import annotations

from src.app.services.acceptance_service import evaluate_report_quality_pillar


def test_pillar_report_quality_preview_review_and_golden_diff(acceptance_env):
    """
    Pillar 2 (Report Quality): Independently verifies real application-side Pre-Match Preview
    and Post-Match Review deliverables (.json/.md/.html + SVG charts), MECE Gate-10 presence,
    W/D/L & 5x5 probability conservation, zero NaN/Inf/external CDN leakage, What-If directional
    sanity, and Champion vs Candidate golden report diff propagation.
    """
    res, diffs = evaluate_report_quality_pillar(
        cfg=acceptance_env["cfg"],
        db_path=acceptance_env["team_path"],
        corpus_db_path=acceptance_env["lake_path"],
        candidate_overrides=acceptance_env["candidate_overrides"],
    )
    assert res.pillar == "report_quality"
    assert res.passed is True, f"Report quality pillar failures: {res.failures}"
    assert res.score == 100.0
    assert res.metrics["preview_available"] is True
    assert res.metrics["review_available"] is True

    # Verify candidate param overrides genuinely propagated into application preview scorelines
    prev_diffs = [d for d in diffs if d.get("report_type") == "pre_match_preview"]
    rev_diffs = [d for d in diffs if d.get("report_type") == "post_match_review"]
    assert len(prev_diffs) == 1
    assert len(rev_diffs) == 1
    assert prev_diffs[0]["candidate_exp_npxg_for"] != prev_diffs[0]["champion_exp_npxg_for"] or (
        prev_diffs[0]["candidate_win_pct"] != prev_diffs[0]["champion_win_pct"]
    )
