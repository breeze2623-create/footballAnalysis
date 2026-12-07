"""Adversarial integrity cases from DESIGN_AMENDMENTS_V2.2 — must refuse false-green."""
from __future__ import annotations

from src.core.validate import validate_brief, validate_insights, validate_metric_card_payload


def _player(name: str, *, with_actual: bool = False, with_updated: bool = False) -> dict:
    rating = {
        "long": 7.0,
        "expected": 7.0,
        "actual": 7.2 if with_actual else None,
        "updated_long": 7.05 if with_updated else None,
        "source_long": "t",
        "source_expected": "t",
        "source_actual": "t" if with_actual else "",
        "source_updated_long": "minute_weighted_blend" if with_updated else "",
    }
    return {
        "player_name": name,
        "metrics": {
            "rating_avg_15m": rating,
            "gs_weighted_xg_p90": {"long": 0.2, "expected": 0.2, "source_long": "t"},
            "chances_created_p90": {"long": 1.0, "expected": 1.0, "source_long": "t"},
            "def_actions_p90": {"long": 2.0, "expected": 2.0, "source_long": "t"},
            "progression_passes_p90": {"long": 3.0, "expected": 3.0, "source_long": "t"},
        },
    }


def _axes(n: int = 6, score: float = 50.0) -> list:
    return [{"label": f"a{i}", "score_0_100": score, "raw": 1} for i in range(n)]


def _overlay(*states: str) -> dict:
    return {"overlays": {st: {"axes": _axes()} for st in states}}


def _veto_cleared() -> dict:
    return {
        "checklist": [
            {
                "id": i,
                "item": f"x{i}",
                "status": "cleared",
                "reviewer": "offline_acceptance_bot",
                "notes": "Offline fixture replay only",
                "timestamp_utc": "2026-01-01T00:00:00",
            }
            for i in range(1, 11)
        ]
    }


def _minimal_passing_pre() -> dict:
    home = [_player(f"H{i}") for i in range(5)]
    away = [_player(f"A{i}") for i in range(5)]
    insights = [
        {"kind": "team_attack", "subject": "H", "text": f"ok{i}", "evidence": {"npxg_pm": 1.5, "source": "test"}}
        for i in range(3)
    ]
    players_radar = {
        f"home:H{i}": _overlay("long", "expected") for i in range(5)
    }
    players_radar.update({f"away:A{i}": _overlay("long", "expected") for i in range(5)})
    return {
        "phase": "pre",
        "fixture": "a vs b",
        "teams": {
            "home": {
                "team_name": "H",
                "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.5, "expected": 1.5, "source_long": "t"}},
            },
            "away": {
                "team_name": "A",
                "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.0, "expected": 1.0, "source_long": "t"}},
            },
        },
        "players": {"home": home, "away": away},
        "insights": insights,
        "crosscheck": {
            "rows": [{
                "claim": "c",
                "home_evidence": {"a": 1},
                "away_evidence": {"b": 1},
                "status": "ok",
            }]
        },
        "radars": {
            "players": players_radar,
            "teams": {
                "H": {"axes": _axes()},
                "A": {"axes": _axes()},
            },
        },
        "manual_veto": _veto_cleared(),
        "appendix": {"offline_fixture_acceptance": True},
        "sections": {
            "1_provenance": {},
            "2_ability_gap": {},
            "4_radar_wall": {},
            "5_insights": insights,
            "6_crosscheck": {},
            "8_manual_veto": _veto_cleared(),
        },
    }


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


def test_fake_zero_rating_long_is_fail():
    card = {
        "player_name": "Zero Long",
        "metrics": {
            "rating_avg_15m": {
                "long": 0.0,
                "expected": 0.0,
                "source_long": "x",
            }
        },
    }
    issues = validate_metric_card_payload(card, phase="pre")
    assert any(i["code"] == "fake_zero_rating_long" and i["level"] == "FAIL" for i in issues)


def test_require_actual_is_enforced():
    card = {
        "player_name": "No Actual",
        "metrics": {
            "rating_avg_15m": {"long": 7.0, "expected": 7.0, "actual": None, "source_long": "x"},
        },
    }
    issues = validate_metric_card_payload(card, require_actual=True, phase="live")
    assert any(i["code"] == "missing_actual" and i["level"] == "FAIL" for i in issues)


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


def test_empty_shell_brief_cannot_approve():
    brief = {
        "phase": "pre",
        "fixture": "a vs b",
        "teams": {"home": {}, "away": {}},
        "players": {"home": [], "away": []},
        "insights": [],
        "crosscheck": {},
        "radars": {"players": {}, "teams": {}},
        "sections": {},
    }
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "FAIL"
    assert result["APPROVED"] is False
    codes = {i["code"] for i in result["issues"]}
    assert "insights_too_few" in codes
    assert "player_radars_missing" in codes or "team_radars_missing" in codes
    assert "roster_too_thin" in codes


def test_live_without_actuals_fails():
    brief = _minimal_passing_pre()
    brief["phase"] = "live"
    brief["appendix"] = {"provisional": True}
    result = validate_brief(brief, "live")
    assert result["STATUS"] == "FAIL"
    assert result["APPROVED"] is False
    assert any(i["code"] == "live_actual_coverage" for i in result["issues"])


def test_live_without_provisional_flag_fails():
    brief = _minimal_passing_pre()
    brief["phase"] = "live"
    # Inject fake actuals + radars so only provisional flag is the gap
    for i, p in enumerate(brief["players"]["home"] + brief["players"]["away"]):
        p["metrics"]["rating_avg_15m"]["actual"] = 6.8
        p["metrics"]["rating_avg_15m"]["source_actual"] = "t"
    for key in list(brief["radars"]["players"]):
        brief["radars"]["players"][key] = _overlay("long", "expected", "actual")
    brief["appendix"] = {}
    result = validate_brief(brief, "live")
    assert result["STATUS"] == "FAIL"
    assert any(i["code"] == "live_not_provisional" for i in result["issues"])
    assert result["APPROVED"] is False


def test_post_without_four_state_fails():
    brief = _minimal_passing_pre()
    brief["phase"] = "post"
    # Actual without updated_long → four-state coverage FAIL
    for p in brief["players"]["home"] + brief["players"]["away"]:
        p["metrics"]["rating_avg_15m"]["actual"] = 7.1
    for key in list(brief["radars"]["players"]):
        brief["radars"]["players"][key] = _overlay("long", "expected", "actual")
    result = validate_brief(brief, "post")
    assert result["STATUS"] == "FAIL"
    assert result["APPROVED"] is False
    assert any(i["code"] in ("post_four_state_coverage", "post_radar_four_state_coverage") for i in result["issues"])


def test_brief_approved_false_when_review():
    brief = _minimal_passing_pre()
    brief["crosscheck"]["rows"][0]["status"] = "weak"
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "NEEDS_REVIEW"
    assert result["APPROVED"] is False


def test_crosscheck_conflict_blocks_release_but_keeps_the_report_readable():
    # The rule file, the design notes and the glossary all say a conflict needs human review.
    brief = _minimal_passing_pre()
    brief["crosscheck"]["rows"][0]["status"] = "conflict"
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "NEEDS_REVIEW"
    assert result["APPROVED"] is False
    assert any(i["code"] == "crosscheck_conflict" and i["level"] == "NEEDS_REVIEW" for i in result["issues"])


def test_approved_only_when_pass():
    brief = _minimal_passing_pre()
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "PASS", result.get("issues")
    assert result["APPROVED"] is True


def test_nan_actual_cannot_approve():
    brief = _minimal_passing_pre()
    brief["phase"] = "live"
    brief["appendix"] = {"provisional": True, "offline_fixture_acceptance": True}
    for p in brief["players"]["home"] + brief["players"]["away"]:
        p["metrics"]["rating_avg_15m"]["actual"] = float("nan")
        p["metrics"]["rating_avg_15m"]["source_actual"] = "t"
    for key in list(brief["radars"]["players"]):
        brief["radars"]["players"][key] = _overlay("long", "expected", "actual")
        for ax in brief["radars"]["players"][key]["overlays"]["actual"]["axes"]:
            ax["score_0_100"] = float("nan")
    result = validate_brief(brief, "live")
    assert result["STATUS"] == "FAIL"
    assert result["APPROVED"] is False


def test_updated_without_actual_unconditional_fail():
    card = {
        "player_name": "Ghost Update",
        "metrics": {
            "rating_avg_15m": {
                "long": 7.0,
                "expected": 7.0,
                "actual": None,
                "updated_long": 7.1,
                "source_long": "x",
                "source_updated_long": "minute_weighted_blend",
                "quality": "ok",
            }
        },
    }
    issues = validate_metric_card_payload(card, phase="post")
    assert any(i["code"] == "updated_without_observation" for i in issues)


def test_rating_oob_actual_fails():
    card = {
        "player_name": "OOB",
        "metrics": {
            "rating_avg_15m": {
                "long": 7.0,
                "expected": 7.0,
                "actual": 99.0,
                "source_long": "x",
                "source_actual": "t",
            }
        },
    }
    issues = validate_metric_card_payload(card, phase="live")
    assert any(i["code"] == "rating_oob" for i in issues)


def test_radar_raw_nan_cannot_approve():
    from src.core.radar import normalize
    from src.core.validate import validate_radar

    assert normalize(float("nan"), "rating_avg_15m") is None
    issues = validate_radar({"axes": [
        {"label": "a", "key": "rating_avg_15m", "raw": float("nan"), "score_0_100": 50.0},
        {"label": "b", "key": "x", "raw": 1, "score_0_100": 40.0},
        {"label": "c", "key": "y", "raw": 1, "score_0_100": 30.0},
        {"label": "d", "key": "z", "raw": 1, "score_0_100": 20.0},
    ]})
    assert any(i["code"] == "radar_non_finite_raw" and i["level"] == "FAIL" for i in issues)

    brief = _minimal_passing_pre()
    # Inject raw NaN into an otherwise finite long radar axis while keeping a finite score.
    first = next(iter(brief["radars"]["players"].values()))
    first["overlays"]["long"]["axes"][0]["raw"] = float("nan")
    first["overlays"]["long"]["axes"][0]["score_0_100"] = 50.0
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "FAIL"
    assert result["APPROVED"] is False


def test_malformed_ht_dribble_not_invented_zero():
    from src.briefing.live import _parse_dribbles_succ, _starter_row_from_ht

    assert _parse_dribbles_succ("bad") is None
    assert _parse_dribbles_succ("0/2") == 0.0
    row = _starter_row_from_ht({"player_name": "X", "dribbles_succ_att": "bad", "xg_1h": 0.1})
    assert "dribbles_succ_p90" not in row
    assert row["gs_weighted_xg_p90"] == 0.2
