"""Framework unit + integration gates (offline fixtures)."""
from __future__ import annotations

from src.briefing.post import build_post_brief
from src.briefing.pre import build_pre_brief
from src.core.expectancy import apply_expected_to_card, fatigue_multiplier
from src.core.metric_card import build_player_card, find_player_card, load_team_report
from src.core.validate import validate_brief, validate_scout_payload
from src.scout.query import scout_player, scout_rank
from src.sim.scenario_validate import run_simulation


def test_player_card_has_numeric_long_metrics():
    card = find_player_card("ac_milan", "Adrien Rabiot")
    assert card.metrics, "metrics must be populated"
    assert "rating_avg_15m" in card.metrics
    assert isinstance(card.metrics["rating_avg_15m"].long, float)
    assert card.metrics["rating_avg_15m"].source_long


def test_expectancy_applies_fatigue_shrinkage():
    report = load_team_report("ac_milan")
    card = find_player_card("ac_milan", "Adrien Rabiot")
    # Force amber fatigue path
    card.load_light_14d = "AMBER_WATCH"
    card.mins_14d = 250
    fat_m, _ = fatigue_multiplier(card.load_light_14d, card.mins_14d)
    assert fat_m < 1.0
    apply_expected_to_card(card, report, load_team_report("parma"))
    rating = card.metrics["rating_avg_15m"]
    assert rating.expected is not None
    assert rating.expected <= rating.long


def test_scout_player_validation_pass():
    payload = scout_player("Adrien Rabiot", team_key="ac_milan", vs_team="parma")
    assert payload["validation"]["STATUS"] in ("PASS", "NEEDS_REVIEW")
    assert payload["validation"]["fail_count"] == 0
    assert payload["player"]["metrics"]["rating_avg_15m"]["expected"] is not None


def test_scout_rank_mid_progression():
    payload = scout_rank("ac_milan", line="MID", by="progression_passes_p90", limit=5)
    assert payload["validation"]["STATUS"] == "PASS"
    assert len(payload["rows"]) >= 1
    vals = [r["value"] for r in payload["rows"]]
    assert vals == sorted(vals, reverse=True)


def test_pre_and_post_brief_share_rating_long():
    scout = scout_player("Adrien Rabiot", team_key="ac_milan")
    pre = build_pre_brief("ac_milan", "parma", offline_fixture_acceptance=True)
    scout_long = scout["player"]["metrics"]["rating_avg_15m"]["long"]
    pre_long = next(
        p["metrics"]["rating_avg_15m"]["long"]
        for p in pre["players"]["home"]
        if p["player_name"] == "Adrien Rabiot"
    )
    assert scout_long == pre_long
    assert pre["validation"]["fail_count"] == 0

    post = build_post_brief(
        "ac_milan",
        "parma",
        "data/fixtures/match_5749770_ft.json",
        audit_path="outputs/ac_milan_vs_parma_audit_20261206.json",
        offline_fixture_acceptance=True,
    )
    assert post["validation"]["fail_count"] == 0
    rabiot = next(p for p in post["players"]["home"] if p["player_name"] == "Adrien Rabiot")
    rating = rabiot["metrics"]["rating_avg_15m"]
    assert rating["long"] is not None
    assert rating["expected"] is not None
    assert rating["actual"] is not None
    assert rating["updated_long"] is not None


def test_validate_rejects_insight_without_evidence():
    brief = {
        "phase": "pre",
        "fixture": "x vs y",
        "teams": {"home": {"team_name": "H", "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.0, "expected": 1.0}}}, "away": {"team_name": "A", "metrics": {"bayesian_smoothed_npxg_pm": {"long": 1.0, "expected": 1.0}}}},
        "players": {"home": [], "away": []},
        "insights": [{"kind": "x", "subject": "y", "text": "no evidence"}],
        "crosscheck": {"rows": [{"claim": "c", "home_evidence": {"a": 1}, "away_evidence": {"b": 1}, "status": "ok"}]},
        "radars": {"players": {}, "teams": {}},
    }
    # Force enough source_long via empty players will trip insufficient_trace; craft with one traced player
    brief["players"]["home"] = [{
        "player_name": "P",
        "metrics": {
            "rating_avg_15m": {"long": 7.0, "expected": 7.0, "source_long": "t"},
            "gs_weighted_xg_p90": {"long": 0.2, "expected": 0.2, "source_long": "t"},
            "chances_created_p90": {"long": 1.0, "expected": 1.0, "source_long": "t"},
            "def_actions_p90": {"long": 2.0, "expected": 2.0, "source_long": "t"},
            "progression_passes_p90": {"long": 3.0, "expected": 3.0, "source_long": "t"},
        },
    }]
    result = validate_brief(brief, "pre")
    assert result["STATUS"] == "FAIL"
    assert any(i["code"] == "insight_without_evidence" for i in result["issues"])


def test_scenario_validate_milan_parma_pass():
    result = run_simulation()
    assert result["STATUS"] == "PASS"
    assert not result["fails"]
    plan_step = next(s for s in result["steps"] if s["id"] == "C1_plan_checklist")
    assert plan_step["STATUS"] == "PASS"


def test_brief_has_定稿_sections_and_manual_veto():
    pre = build_pre_brief("ac_milan", "parma", offline_fixture_acceptance=True)
    for key in ("1_provenance", "2_ability_gap", "3_line_matchup", "4_radar_wall", "5_insights", "6_crosscheck", "8_manual_veto"):
        assert key in pre["sections"]
    assert len(pre["manual_veto_checklist"]) == 10
    assert pre["appendix"].get("sim_and_scripts_policy")


def test_live_marks_provisional_and_reuses_analyzer():
    from src.briefing.live import build_live_brief

    live = build_live_brief("ac_milan", "parma", "outputs/ac_milan_vs_parma_ht_20261206.json", offline_fixture_acceptance=True)
    assert live["appendix"]["provisional"] is True
    assert live["appendix"]["actual_source"] == "live_half_analyzer"


def test_post_has_updated_long_board():
    post = build_post_brief(
        "ac_milan",
        "parma",
        "data/fixtures/match_5749770_ft.json",
        audit_path="outputs/ac_milan_vs_parma_audit_20261206.json",
        offline_fixture_acceptance=True,
    )
    assert post.get("updated_long_board")
    assert "5b_updated_long_board" in post["sections"]
