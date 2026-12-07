"""Adversarial integrity cases from DESIGN_AMENDMENTS_V2.2."""
from __future__ import annotations

from src.core.validate import validate_brief, validate_insights, validate_metric_card_payload


def test_fake_zero_rating_is_fail():
    card = {
        "player_name": "Corrupt Player",
        "metrics": {
            "rating_avg_15m": {
                "long": 7.0,
                "expected": 7.0,
                "actual": 0.0,
                "updated_long": 6.5,
                "source_long": "x",
            }
        },
    }
    issues = validate_metric_card_payload(card, phase="post")
    assert any(i["code"] == "fake_zero_rating_actual" and i["level"] == "FAIL" for i in issues)


def test_insight_empty_evidence_fails():
    issues = validate_insights([{"kind": "x", "subject": "y", "text": "z", "evidence": {}}])
    assert any(i["level"] == "FAIL" for i in issues)


def test_updated_without_observation_fails():
    card = {
        "player_name": "Bench Soft",
        "metrics": {
            "rating_avg_15m": {
                "long": 7.0,
                "expected": 7.0,
                "actual": None,
                "updated_long": 7.0,
                "source_updated_long": "identity_no_ft_row",
                "quality": "not_observed",
                "source_long": "x",
            }
        },
    }
    issues = validate_metric_card_payload(card, phase="post")
    assert any(i["code"] == "updated_without_observation" for i in issues)


def test_brief_approved_false_when_review():
    brief = {
        "phase": "pre",
        "fixture": "a vs b",
        "teams": {
            "home": {"team_name": "H", "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.5, "expected": 1.5, "source_long": "t"}}},
            "away": {"team_name": "A", "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.0, "expected": 1.0, "source_long": "t"}}},
        },
        "players": {
            "home": [{
                "player_name": "P",
                "metrics": {
                    "rating_avg_15m": {"long": 7.0, "expected": 7.0, "source_long": "t"},
                    "gs_weighted_xg_p90": {"long": 0.2, "expected": 0.2, "source_long": "t"},
                    "chances_created_p90": {"long": 1.0, "expected": 1.0, "source_long": "t"},
                    "def_actions_p90": {"long": 2.0, "expected": 2.0, "source_long": "t"},
                    "progression_passes_p90": {"long": 3.0, "expected": 3.0, "source_long": "t"},
                },
            }],
            "away": [],
        },
        "insights": [{
            "kind": "team_attack",
            "subject": "H",
            "text": "ok",
            "evidence": {"npxg_pm": 1.5, "source": "test"},
        }],
        "crosscheck": {"rows": [{
            "claim": "c",
            "home_evidence": {"a": 1},
            "away_evidence": {"b": 1},
            "status": "weak",
        }]},
        "radars": {"players": {}, "teams": {
            "H": {"axes": [{"label": f"a{i}", "score_0_100": 50, "raw": 1} for i in range(6)]},
            "A": {"axes": [{"label": f"a{i}", "score_0_100": 40, "raw": 1} for i in range(6)]},
        }},
        "manual_veto": {"checklist": [
            {"id": i, "item": f"x{i}", "status": "cleared", "reviewer": "t", "notes": ""} for i in range(1, 11)
        ]},
    }
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "NEEDS_REVIEW"
    assert result["APPROVED"] is False
