"""Reports must work for fixtures other than the one the pipeline was first written against.

The cross-check used to assert "the home side creates a lot, the away side creates little" for
every match and then fail the whole report when that was untrue. Claims have to come from the
numbers of the fixture at hand.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import src.briefing.common as common
from src.briefing.pre import build_pre_brief
from src.core.crosscheck import build_crosscheck
from src.core.metric_card import MetricValue, TeamCard, build_team_card


def _team(key: str, created: float, conceded: float, finishing: float = 0.5) -> TeamCard:
    return TeamCard(
        team_key=key,
        team_name=key,
        metrics={
            "bayesian_smoothed_npxg_pm": MetricValue(long=created),
            "bayesian_smoothed_npxga_pm": MetricValue(long=conceded),
            "finishing_xgot_minus_xg": MetricValue(long=finishing),
        },
    )


def _claims(home: TeamCard, away: TeamCard) -> dict:
    return {row["claim"]: row for row in build_crosscheck(home, away)["rows"]}


def test_attack_claims_are_raised_only_when_the_numbers_prompt_them():
    # Home creates an average amount, away creates a lot: the old fixed claims were both false here.
    claims = _claims(_team("home", 1.32, 1.37), _team("away", 1.85, 1.28))
    assert "home整体创造机会的能力强" not in claims
    assert "away创造机会的能力偏弱" not in claims
    strong = claims["away整体创造机会的能力强"]
    assert strong["away_evidence"] == {"away_npxg_pm": 1.85}
    assert strong["home_evidence"] == {"home_npxga_pm": 1.37}
    assert strong["status"] == "weak"  # the defence it meets concedes only a moderate amount


@pytest.mark.parametrize(
    "conceded,status",
    [(1.60, "consistent"), (1.40, "weak"), (1.10, "conflict")],
)
def test_a_strong_attack_is_checked_against_what_the_opponent_concedes(conceded, status):
    claims = _claims(_team("home", 1.70, 1.30), _team("away", 1.30, conceded))
    assert claims["home整体创造机会的能力强"]["status"] == status


def test_the_same_claims_come_out_whichever_side_is_at_home():
    strong_weak = (_team("a", 1.54, 1.34), _team("b", 0.99, 1.68))
    one_way = _claims(*strong_weak)
    other_way = _claims(*reversed(strong_weak))
    assert set(one_way) == set(other_way) == {"a整体创造机会的能力强", "b创造机会的能力偏弱"}
    assert {c: r["status"] for c, r in one_way.items()} == {c: r["status"] for c, r in other_way.items()}


def test_two_average_teams_get_an_explicit_no_claim_row_not_an_empty_matrix():
    cross = build_crosscheck(_team("home", 1.30, 1.30), _team("away", 1.31, 1.33))
    assert len(cross["rows"]) == 1
    row = cross["rows"][0]
    assert row["status"] == "consistent" and "没有需要互相印证" in row["claim"]
    assert row["home_evidence"] == {"npxg_pm": 1.30, "npxga_pm": 1.30}
    assert row["away_evidence"] == {"npxg_pm": 1.31, "npxga_pm": 1.33}


def test_second_fixture_builds_a_deliverable_report(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT_BRIEFS", tmp_path / "briefs")
    monkeypatch.setattr(common, "OUT_REPORTS", tmp_path / "reports")
    monkeypatch.setattr(common, "OUT_ACCEPTANCE", tmp_path / "acceptance")
    doc = build_pre_brief("chelsea", "liverpool")
    validation = doc["validation"]
    assert validation["STATUS"] == "NEEDS_REVIEW" and validation["fail_count"] == 0
    assert validation["APPROVED"] is False
    assert all(len(doc["audience_views"][aud]["items"]) >= 3 for aud in ("fan", "coach", "director"))
    home, away = build_team_card("chelsea"), build_team_card("liverpool")
    claims = [row["claim"] for row in doc["crosscheck"]["rows"]]
    # Chelsea's creation is at the baseline and Liverpool's is high: neither old fixed claim may appear.
    assert home.metrics["bayesian_smoothed_npxg_pm"].long < 1.35 < away.metrics["bayesian_smoothed_npxg_pm"].long
    assert not [c for c in claims if "切尔西整体创造机会的能力强" in c or "利物浦创造机会的能力偏弱" in c]
    assert "利物浦整体创造机会的能力强" in claims
    assert Path(doc["coach_artifacts"]["html"]).is_file()
