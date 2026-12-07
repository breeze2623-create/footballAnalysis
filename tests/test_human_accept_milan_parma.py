"""Human-grade acceptance for AC Milan vs Parma (offline fixture).

This suite is intentionally strict. Passing pytest smoke tests is NOT enough.
Exit non-zero semantics: any assertion failure rejects the agent deliverable.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import pytest

from src.briefing.live import build_live_brief
from src.briefing.post import build_post_brief
from src.briefing.pre import build_pre_brief
from src.core.radar import LINE_AXES, TEAM_AXES
from src.scout.query import scout_compare, scout_matchup_gaps, scout_player, scout_rank


HOME, AWAY = "ac_milan", "parma"
HT = "outputs/ac_milan_vs_parma_ht_20261206.json"
FT = "data/fixtures/match_5749770_ft.json"
AUDIT = "outputs/ac_milan_vs_parma_audit_20261206.json"


@pytest.fixture(scope="module")
def pre():
    return build_pre_brief(HOME, AWAY, offline_fixture_acceptance=True)


@pytest.fixture(scope="module")
def live():
    return build_live_brief(HOME, AWAY, HT, offline_fixture_acceptance=True)


@pytest.fixture(scope="module")
def post():
    return build_post_brief(HOME, AWAY, FT, audit_path=AUDIT, offline_fixture_acceptance=True)


def _players(brief: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(brief["players"]["home"]) + list(brief["players"]["away"])


def _assert_validation_clean(brief: Dict[str, Any], phase: str) -> None:
    v = brief["validation"]
    assert v["fail_count"] == 0, f"{phase} validation FAIL issues={v.get('issues')}"
    assert v["STATUS"] in ("PASS", "NEEDS_REVIEW")
    assert "APPROVED" in v
    # Offline fixture clears manual veto via offline_acceptance_bot; remaining NEEDS_REVIEW
    # must not be integrity FAILs. APPROVED is True only when STATUS==PASS.
    if v["STATUS"] == "PASS":
        assert v["APPROVED"] is True


def _radar_axes_ok(axes: List[Dict[str, Any]], ctx: str) -> None:
    assert len(axes) >= 6, f"{ctx}: need >=6 axes, got {len(axes)}"
    for ax in axes:
        sc = ax.get("score_0_100")
        raw = ax.get("raw")
        if raw is None and sc is None:
            continue
        assert sc is not None, f"{ctx}: axis {ax.get('label')} has raw={raw} but null score"
        assert isinstance(sc, (int, float)) and not isinstance(sc, bool)
        assert 0.0 <= float(sc) <= 100.0, f"{ctx}: score OOB {sc} on {ax.get('label')}"


class TestDesignSurfaceFrozen:
    def test_line_and_team_axes_are_six(self):
        for line, axes in LINE_AXES.items():
            assert len(axes) == 6, line
        assert len(TEAM_AXES) == 6


class TestPreMatchHumanAccept:
    def test_validation_and_sections(self, pre):
        _assert_validation_clean(pre, "pre")
        for key in (
            "1_provenance",
            "2_ability_gap",
            "3_line_matchup",
            "4_radar_wall",
            "5_insights",
            "6_crosscheck",
            "8_manual_veto",
        ):
            assert key in pre["sections"], f"missing section {key}"
        assert len(pre["manual_veto_checklist"]) == 10

    def test_team_radars_usable(self, pre):
        wall = pre["sections"]["4_radar_wall"]["teams"]
        for key in ("ac_milan", "parma", "ac_milan_expected", "parma_expected"):
            assert key in wall
            _radar_axes_ok(wall[key]["axes"], f"pre.team.{key}")

    def test_player_radar_wall_long_expected(self, pre):
        players = pre["sections"]["4_radar_wall"]["players"]
        assert len(players) >= 12
        for key, overlay in players.items():
            assert "long" in overlay["overlays"] and "expected" in overlay["overlays"]
            _radar_axes_ok(overlay["overlays"]["long"]["axes"], f"pre.{key}.long")
            _radar_axes_ok(overlay["overlays"]["expected"]["axes"], f"pre.{key}.expected")

    def test_insights_all_have_evidence(self, pre):
        assert len(pre["insights"]) >= 5
        for i, it in enumerate(pre["insights"]):
            assert it.get("evidence"), f"pre insight[{i}] missing evidence: {it}"
            assert it.get("kind") and it.get("subject")

    def test_crosscheck_bilateral_and_no_silent_conflict(self, pre):
        cross = pre["crosscheck"]
        assert cross["rows"], "empty crosscheck"
        for row in cross["rows"]:
            assert row.get("home_evidence") is not None
            assert row.get("away_evidence") is not None
        if cross["summary"]["conflict"] > 0:
            assert pre["validation"]["STATUS"] == "NEEDS_REVIEW"

    def test_injured_expected_shrinks(self, pre):
        injured = [p for p in _players(pre) if p.get("current_tm_injury") not in ("None", "", None)]
        assert injured, "fixture should include injured players for prior test"
        shrunk = 0
        for p in injured:
            rating = p["metrics"]["rating_avg_15m"]
            assert rating["long"] is not None and rating["expected"] is not None
            if rating["expected"] < rating["long"]:
                shrunk += 1
        assert shrunk >= 1, f"injured players must show Expected<Long somewhere; got {[ (p['player_name'], p['metrics']['rating_avg_15m']) for p in injured ]}"

    def test_ability_gap_numbers_present(self, pre):
        gap = pre["sections"]["2_ability_gap"]
        for k in ("home_attack_long", "home_attack_expected", "away_defense_long", "home_defense_long", "away_attack_long"):
            assert gap[k] is not None


class TestLiveInquiryHumanAccept:
    def test_provisional_live_half_source(self, live):
        _assert_validation_clean(live, "live")
        assert live["appendix"].get("provisional") is True
        assert live["appendix"].get("actual_source") == "live_half_analyzer"

    def test_actual_overlays_and_notes(self, live):
        n_actual = 0
        for p in _players(live):
            rating = p["metrics"].get("rating_avg_15m") or {}
            if rating.get("actual") is None:
                continue
            n_actual += 1
            assert any("provisional" in str(n).lower() or "Actual=provisional" in str(n) for n in p.get("notes") or []), (
                f"{p['player_name']} missing provisional note"
            )
        assert n_actual >= 8, f"insufficient HT actuals: {n_actual}"

    def test_moreira_noise_does_not_erase_long(self, live):
        moreira = next(p for p in live["players"]["home"] if p["player_name"] == "Diego Moreira")
        r = moreira["metrics"]["rating_avg_15m"]
        assert r["long"] is not None
        assert r["expected"] is not None
        assert r["actual"] is not None
        assert r["actual"] < r["expected"] - 1.0  # known HT noise
        # Long must remain the ability anchor
        assert r["long"] >= 7.5
        assert any("provisional" in str(n).lower() or "Long" in str(n) for n in moreira.get("notes") or [])

    def test_live_player_radars_include_actual(self, live):
        count = 0
        for key, overlay in live["radars"]["players"].items():
            if "actual" not in overlay["overlays"]:
                continue
            axes = overlay["overlays"]["actual"]["axes"]
            # actual radar may have nulls for derived axes; require >=4 numeric scores
            numeric = [a for a in axes if isinstance(a.get("score_0_100"), (int, float))]
            if len(numeric) >= 4:
                count += 1
        assert count >= 6, f"usable actual radars={count}"

    def test_live_radar_overlay_axis_parity(self, live):
        for key, radar in live["radars"]["players"].items():
            ov = radar["overlays"]
            base = [a.get("key") for a in ov["long"]["axes"]]
            assert len(base) == 6
            for st, block in ov.items():
                keys = [a.get("key") for a in block["axes"]]
                assert keys == base, f"{key}.{st} axis mismatch {keys} != {base}"

    def test_live_uses_ht_starters_not_season_xi(self, live):
        xi = (live.get("appendix") or {}).get("match_xi") or {}
        home_xi = set(xi.get("home_starters") or [])
        away_xi = set(xi.get("away_starters") or [])
        assert "Giovanni Daffara" in away_xi
        assert "Fikayo Tomori" in home_xi
        assert "Davide Bartesaghi" in home_xi
        home_names = {p["player_name"] for p in live["players"]["home"]}
        away_names = {p["player_name"] for p in live["players"]["away"]}
        assert home_xi <= home_names, f"missing HT home starters in brief: {home_xi - home_names}"
        assert away_xi <= away_names, f"missing HT away starters in brief: {away_xi - away_names}"
        # Season-minutes placeholders who did not start HT should not crowd out starters.
        assert "Strahinja Pavlović" not in home_names or "Strahinja Pavlović" in home_xi
        assert "Edoardo Corvi" not in away_names

    def test_live_insights_lead_with_delivery_gaps(self, live):
        kinds = [it.get("kind") for it in live.get("insights") or []]
        assert "delivery_gap" in kinds
        # Top insights should include the known HT collapses.
        top_subjects = [it.get("subject") for it in (live.get("insights") or [])[:5]]
        assert "Diego Moreira" in top_subjects or any(
            it.get("subject") == "Diego Moreira" and it.get("kind") == "delivery_gap"
            for it in live["insights"]
        )
        moreira = next(it for it in live["insights"] if it.get("subject") == "Diego Moreira" and it.get("kind") == "delivery_gap")
        assert (moreira.get("evidence") or {}).get("provisional") is True


class TestScoutAnd口径:
    def test_scout_modes(self):
        a1 = scout_player("Adrien Rabiot", team_key=HOME, vs_team=AWAY)
        assert a1["validation"]["fail_count"] == 0
        assert a1["player"]["metrics"]["rating_avg_15m"]["expected"] is not None
        assert a1["radar"]["axes"]
        _radar_axes_ok(a1["radar"]["axes"], "scout.rabiot")

        a2 = scout_compare(
            ["Christian Pulisic", "Yunus Musah"],
            {"Christian Pulisic": HOME, "Yunus Musah": HOME},
        )
        assert a2["validation"]["fail_count"] == 0
        assert len(a2["players"]) == 2

        a3 = scout_rank(HOME, line="FWD", by="gs_weighted_xg_p90", limit=5)
        assert a3["validation"]["fail_count"] == 0 and a3["rows"]

        a4 = scout_matchup_gaps(HOME, AWAY)
        assert a4["validation"]["fail_count"] == 0
        assert a4["crosscheck"]["rows"]
        assert a4["team_radars"][HOME]["axes"]

    def test_scout_pre_口径一致(self, pre):
        scout = scout_player("Adrien Rabiot", team_key=HOME)
        scout_long = scout["player"]["metrics"]["rating_avg_15m"]["long"]
        pre_long = next(p["metrics"]["rating_avg_15m"]["long"] for p in pre["players"]["home"] if p["player_name"] == "Adrien Rabiot")
        assert scout_long == pre_long


class TestPostMatchHumanAccept:
    def test_four_state_and_board(self, post):
        _assert_validation_clean(post, "post")
        four = 0
        zero_actual_trap = []
        for p in _players(post):
            r = p["metrics"].get("rating_avg_15m") or {}
            if all(r.get(k) is not None for k in ("long", "expected", "actual", "updated_long")):
                four += 1
                # A literal 0.0 rating is almost never a real FT rating for a played player.
                if r["actual"] == 0.0:
                    zero_actual_trap.append(p["player_name"])
            key = f"{p['team_key']}:{p['player_name']}"
            overlay = post["radars"]["players"][key]["overlays"]
            for st in ("long", "expected"):
                assert st in overlay
                _radar_axes_ok(overlay[st]["axes"], f"post.{key}.{st}")
            # Actual/UpdatedLong overlays only when any metric was observed (rating may be null
            # for short-minute rows with credible event stats but no Opta rating).
            has_obs = any(
                isinstance(mv, dict) and mv.get("actual") is not None
                for mv in (p.get("metrics") or {}).values()
            )
            if has_obs:
                assert "actual" in overlay, f"missing actual radar for observed {key}"
                assert "updated_long" in overlay, f"missing updated_long radar for observed {key}"
                _radar_axes_ok(overlay["actual"]["axes"], f"post.{key}.actual")
                _radar_axes_ok(overlay["updated_long"]["axes"], f"post.{key}.updated_long")
            else:
                assert "actual" not in overlay
                assert "updated_long" not in overlay
        assert four >= 8, f"four-state players={four}"
        assert post.get("updated_long_board"), "missing UpdatedLong correction board"
        assert not zero_actual_trap, (
            "FT actual rating==0.0 treated as real delivery — likely parse bug: "
            + ", ".join(zero_actual_trap)
        )

    def test_ht_noise_regresses_toward_long(self, live, post):
        """Moreira HT crash should not remain as FT ability collapse."""
        ht = next(p for p in live["players"]["home"] if p["player_name"] == "Diego Moreira")
        ft = next(p for p in post["players"]["home"] if p["player_name"] == "Diego Moreira")
        ht_a = ht["metrics"]["rating_avg_15m"]["actual"]
        ft_a = ft["metrics"]["rating_avg_15m"]["actual"]
        long_v = ft["metrics"]["rating_avg_15m"]["long"]
        assert ht_a < 6.5
        assert ft_a > ht_a + 0.5
        assert abs(ft_a - long_v) < abs(ht_a - long_v)

    def test_post_insights_evidence(self, post):
        for it in post["insights"]:
            assert it.get("evidence"), it

    def test_post_radar_overlay_axis_parity(self, post):
        for key, radar in post["radars"]["players"].items():
            ov = radar["overlays"]
            base = [a.get("key") for a in ov["long"]["axes"]]
            for st, block in ov.items():
                keys = [a.get("key") for a in block["axes"]]
                assert keys == base, f"{key}.{st} axis mismatch"

    def test_post_match_story_in_main_sections(self, post):
        story = post["sections"].get("2b_match_story") or post.get("match_story") or {}
        assert story.get("score"), story
        goals = story.get("goals") or []
        assert goals, "missing FT goals in match story"
        assert any("Jashari" in str(g.get("player")) for g in goals)
        cards = story.get("cards") or []
        assert any(c.get("card") == "Red" and "Fabbian" in str(c.get("player")) for c in cards)
        assert "radars.players" in str(post.get("sections", {}).get("4_radar_wall", {})) or post.get("radars", {}).get("players")
        away_names = {p["player_name"] for p in post["players"]["away"]}
        home_names = {p["player_name"] for p in post["players"]["home"]}
        assert "Giovanni Daffara" in away_names
        assert "Edoardo Corvi" not in away_names
        xi = (post.get("appendix") or {}).get("match_xi") or {}
        assert not (set(xi.get("home") or []) & set(xi.get("away") or [])), "match_xi home/away must be disjoint"
        # Short cameo with null rating must still be selectable when minutes > 0
        assert any("Pavl" in n for n in home_names), "Pavlović FT cameo missing from post roster"


class TestAppendixPolicy:
    def test_sim_is_appendix_not_core_section(self, pre):
        assert "matchup_sim_summary" in (pre.get("appendix") or {})
        assert "sim_and_scripts_policy" in (pre.get("appendix") or {})
        # core sections must not be named around probs
        assert "1x2" not in str(pre["sections"].keys()).lower()
