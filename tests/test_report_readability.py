"""One report, three readers: fan, coach, sporting director.

These gates fail when a detailed report stops being readable by a person:
missing audience findings, findings without evidence, raw field names or enum
codes leaking into reader text, sections dropped from the rendered report, or
an acceptance sample replacing a production report.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest

import src.briefing.common as common
from src.briefing.audience import AUDIENCES, AXIS_PHRASES, _PROFILE_SKIP, radar_profile
from src.briefing.live import _load_live_state, build_live_brief
from src.briefing.post import CUMULATIVE_METRICS, _parse_match_story, build_post_brief
from src.briefing.pre import build_pre_brief
from src.briefing.render import render_report_html, render_report_markdown
from src.briefing.report_view import SECTION_TITLES, build_report_view
from src.core import glossary
from src.core.metric_card import PLAYER_METRIC_KEYS, TEAM_METRIC_KEYS, team_display_name
from src.core.radar import LINE_AXES, TEAM_AXES
from src.core.validate import validate_brief
from src.live_half_analyzer import _STAT_SOURCES, _live_data_note, _missing_stats

HOME, AWAY = "ac_milan", "parma"
HT = "outputs/ac_milan_vs_parma_ht_20261206.json"
FT = "data/fixtures/match_5749770_ft.json"
AUDIT = "outputs/ac_milan_vs_parma_audit_20261206.json"

EXPECTED_SECTIONS = {
    "pre": ["guide", "lens-fan", "lens-coach", "lens-director", "teams", "lines", "players", "watch", "insights", "crosscheck", "veto", "appendix", "glossary"],
    "live": ["guide", "lens-fan", "lens-coach", "lens-director", "match", "teams", "lines", "players", "insights", "crosscheck", "veto", "appendix", "glossary"],
    "post": ["guide", "lens-fan", "lens-coach", "lens-director", "match", "teams", "lines", "players", "board", "insights", "crosscheck", "veto", "appendix", "glossary"],
}


@pytest.fixture(scope="module")
def docs(tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    """Production-mode documents (manual veto unchecked), written to a scratch dir only."""
    root = tmp_path_factory.mktemp("reports")
    mp = pytest.MonkeyPatch()
    mp.setattr(common, "OUT_BRIEFS", root / "briefs")
    mp.setattr(common, "OUT_REPORTS", root / "reports")
    mp.setattr(common, "OUT_ACCEPTANCE", root / "acceptance")
    try:
        return {
            "pre": build_pre_brief(HOME, AWAY),
            "live": build_live_brief(HOME, AWAY, HT),
            "post": build_post_brief(HOME, AWAY, FT, audit_path=AUDIT),
        }
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def views(docs) -> Dict[str, Dict[str, Any]]:
    return {phase: build_report_view(doc) for phase, doc in docs.items()}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _reader_strings(node: Any) -> Iterator[str]:
    """Every string a reader sees in the view; cells flagged ``raw`` (field-name column) are skipped."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        if node.get("raw") is True:
            return
        for key, value in node.items():
            if key in ("t", "id", "href", "tone", "color", "aud", "code", "phase"):
                continue
            yield from _reader_strings(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _reader_strings(item)


# ---------------------------------------------------------------- audience layer


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_each_reader_gets_evidenced_findings(docs, phase):
    doc = docs[phase]
    assert doc["document_kind"] == "detailed_report"
    assert doc["validation"]["fail_count"] == 0, doc["validation"]["issues"]
    for aud in AUDIENCES:
        items = doc["audience_views"][aud]["items"]
        assert len(items) >= 5, f"{phase}/{aud}: only {len(items)} findings"
        for it in items:
            assert it["title"].strip() and (it["text"].strip() or it["bullets"]), it
            ev = it["evidence"]
            assert str(ev.get("source") or "").strip(), f"{phase}/{aud}/{it['id']} has no source"
            assert any(_is_number(v) for v in ev.values()), f"{phase}/{aud}/{it['id']} has no numeric evidence"


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_every_carded_player_has_a_note_for_each_reader(docs, phase):
    doc = docs[phase]
    for side in ("home", "away"):
        for p in doc["players"][side]:
            note = doc["player_notes"][f"{p['team_key']}:{p['player_name']}"]
            for aud in AUDIENCES:
                assert len(note[aud]) >= 12, (p["player_name"], aud, note[aud])


def test_readers_get_phase_specific_answers(docs):
    ids = {phase: {it["id"] for aud in AUDIENCES for it in doc["audience_views"][aud]["items"]} for phase, doc in docs.items()}
    assert {"fan.favourite", "fan.key_players", "coach.matchup", "coach.threats", "director.core_assets", "director.watch"} <= ids["pre"]
    assert {"fan.live_state", "coach.bench", "coach.load_projection", "director.live_policy"} <= ids["live"]
    assert {"fan.result", "coach.subs", "director.long_updates", "director.model_review"} <= ids["post"]
    # Every reader is told whether the report is cleared for use.
    for phase in ids:
        assert {"coach.release", "director.release"} <= ids[phase]


def test_post_fan_summary_states_the_result(docs):
    result = next(it for it in docs["post"]["audience_views"]["fan"]["items"] if it["id"] == "fan.result")
    assert "1 比 0" in result["text"] and "AC米兰获胜" in result["text"]
    assert any("Ardon Jashari" in b and "83" in b for b in result["bullets"])


def test_live_report_never_calls_half_time_data_final(docs):
    live = docs["live"]
    texts = " ".join(it["text"] for aud in AUDIENCES for it in live["audience_views"][aud]["items"])
    assert "临时数据" in texts
    policy = next(it for it in live["audience_views"]["director"]["items"] if it["id"] == "director.live_policy")
    assert "长期评分在赛中不会改动" in policy["text"]


# ------------------------------------------------------------- validation gate


def test_detailed_report_without_audience_layer_fails(docs):
    doc = copy.deepcopy(docs["pre"])
    del doc["audience_views"]
    result = validate_brief(doc, "pre")
    assert result["STATUS"] == "FAIL" and result["APPROVED"] is False
    assert any(i["code"] == "audience_views_missing" for i in result["issues"])


def test_one_missing_reader_fails(docs):
    doc = copy.deepcopy(docs["pre"])
    doc["audience_views"]["fan"]["items"] = doc["audience_views"]["fan"]["items"][:1]
    result = validate_brief(doc, "pre")
    assert result["STATUS"] == "FAIL"
    assert any(i["code"] == "audience_view_thin" and "fan" in i["path"] for i in result["issues"])


def test_finding_without_numeric_evidence_fails(docs):
    doc = copy.deepcopy(docs["pre"])
    doc["audience_views"]["coach"]["items"][0]["evidence"] = {"source": "nowhere", "note": "trust me"}
    result = validate_brief(doc, "pre")
    assert any(i["code"] == "audience_item_no_numeric" for i in result["issues"])
    doc["audience_views"]["coach"]["items"][0]["evidence"] = {"x": 1.0}
    result = validate_brief(doc, "pre")
    assert any(i["code"] == "audience_item_no_source" for i in result["issues"])


def test_player_without_reader_notes_fails(docs):
    doc = copy.deepcopy(docs["pre"])
    key = next(iter(doc["player_notes"]))
    doc["player_notes"][key]["director"] = ""
    result = validate_brief(doc, "pre")
    assert result["STATUS"] == "FAIL"
    assert any(i["code"] == "player_notes_missing" for i in result["issues"])


# ------------------------------------------------------------------ report view


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_report_renders_every_section(views, phase):
    assert [s["id"] for s in views[phase]["sections"]] == EXPECTED_SECTIONS[phase]
    for s in views[phase]["sections"]:
        assert s["blocks"], f"{phase}/{s['id']} is empty"
        assert set(s["aud"]) <= set(AUDIENCES) and s["aud"]


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_every_reader_has_an_entry_section_and_shared_detail(views, phase):
    by_id = {s["id"]: s for s in views[phase]["sections"]}
    for aud in AUDIENCES:
        assert by_id[f"lens-{aud}"]["aud"] == [aud]
    for shared in ("guide", "teams", "players", "glossary"):
        assert set(by_id[shared]["aud"]) == set(AUDIENCES)


_SNAKE = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b")
_CODES = re.compile(r"\b(GREEN_OK|AMBER_WATCH|RED_HIGH_RISK|UNKNOWN|NEEDS_REVIEW|APPROVED|PASS|FAIL|provisional)\b")
_STATES = re.compile(r"\b(Long|Expected|Actual|UpdatedLong|MetricCard)\b")


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_no_field_names_or_codes_reach_the_reader(views, phase):
    leaks: List[str] = []
    for text in _reader_strings(views[phase]):
        if "/" in text and text.strip().endswith(".json"):
            continue  # file paths in the data-source appendix are meant to be literal
        for pattern in (_SNAKE, _CODES, _STATES):
            hit = pattern.search(text)
            if hit:
                leaks.append(f"{hit.group(0)!r} in {text[:80]!r}")
    assert not leaks, f"{phase}: raw identifiers in reader text:\n" + "\n".join(leaks[:20])


def test_missing_data_is_a_dash_never_a_zero(views, docs):
    watch = docs["pre"]["sections"]["3b_small_sample_watch"]["home"]
    comotto = next(p for p in watch if p["player_name"] == "Christian Comotto")
    # The engine stores his missing rating as 0.0; the card must carry no rating at all.
    assert (comotto["metrics"].get("rating_avg_15m") or {}).get("long") is None
    section = next(s for s in views["pre"]["sections"] if s["id"] == "watch")
    rows = [row for b in section["blocks"] if b["t"] == "table" for row in b["rows"]]
    row = next(r for r in rows if r[0]["v"] == "Christian Comotto")
    rating_col = 5  # 球员, 位置, 样本分钟, 伤病标签, 大名单出勤率, 平均评分
    assert row[rating_col]["v"] == "—"


def test_failed_validation_hides_the_interpretation(docs):
    doc = copy.deepcopy(docs["pre"])
    doc["validation"] = {
        "STATUS": "FAIL",
        "APPROVED": False,
        "fail_count": 1,
        "issues": [{"level": "FAIL", "code": "insights_too_few", "message": "洞察过少: 0", "path": ""}],
    }
    view = build_report_view(doc)
    assert view["status"]["code"] == "FAIL"
    assert "洞察数量不足" in view["status"]["items"]
    for aud in AUDIENCES:
        section = next(s for s in view["sections"] if s["id"] == f"lens-{aud}")
        assert [b["t"] for b in section["blocks"]] == ["note"]
        assert "解读已隐藏" in section["blocks"][0]["title"]


# ------------------------------------------------------------------- rendering


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_html_and_markdown_carry_the_same_sections(views, docs, phase):
    view = views[phase]
    page, md = render_report_html(view), render_report_markdown(view)
    for s in view["sections"]:
        assert f'id="{s["id"]}"' in page
        assert f"## {s['title']}" in md
    n_players = len(docs[phase]["players"]["home"]) + len(docs[phase]["players"]["away"])
    assert page.count('<figure class="radar">') == n_players + 1  # every player plus the team radar
    assert page.count('<details class="card" open') == n_players
    assert 'data-status="NEEDS_REVIEW"' in page and "待人工复核，尚未放行" in page
    assert "AC米兰 对 帕尔马" in page and "AC米兰 对 帕尔马" in md
    for name in ("Adrien Rabiot", "Mike Maignan"):
        assert name in page and name in md
    # Reading modes are an enhancement: without script every section is in the page.
    for aud in AUDIENCES:
        assert f'data-set-lens="{aud}"' in page


def test_report_files_are_written_for_people(docs):
    for phase, doc in docs.items():
        arts = doc["coach_artifacts"]
        assert Path(arts["html"]).exists() and Path(arts["markdown"]).exists()
        assert doc["output_path"] == arts["html"]
        assert Path(doc["json_path"]).exists()


# --------------------------------------------------- acceptance vs production


def test_offline_acceptance_never_replaces_a_production_report(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT_BRIEFS", tmp_path / "briefs")
    monkeypatch.setattr(common, "OUT_REPORTS", tmp_path / "reports")
    monkeypatch.setattr(common, "OUT_ACCEPTANCE", tmp_path / "acceptance")

    prod = build_pre_brief(HOME, AWAY)
    prod_html = Path(prod["coach_artifacts"]["html"])
    prod_json = Path(prod["json_path"])
    before_html, before_json = prod_html.read_bytes(), prod_json.read_bytes()
    assert prod_html.parent == tmp_path / "reports"
    assert 'data-status="NEEDS_REVIEW"' in before_html.decode("utf-8")
    assert json.loads(before_json)["validation"]["APPROVED"] is False

    sample = build_pre_brief(HOME, AWAY, offline_fixture_acceptance=True)
    sample_html = Path(sample["coach_artifacts"]["html"])
    assert sample_html.parent == tmp_path / "acceptance"
    assert Path(sample["json_path"]).parent == tmp_path / "acceptance"
    text = sample_html.read_text(encoding="utf-8")
    assert 'data-status="OFFLINE_SAMPLE"' in text and "离线验收样本，不是正式放行的报告" in text
    assert "离线验收脚本（不是真人）" in text

    # The report a person would open is byte-for-byte untouched.
    assert prod_html.read_bytes() == before_html
    assert prod_json.read_bytes() == before_json


# ------------------------------------------------------------ vocabulary gate


def test_every_emitted_metric_has_a_reader_label():
    for key in PLAYER_METRIC_KEYS:
        info = glossary.PLAYER_METRICS[key]
        assert info.label and info.meaning and info.better in ("high", "low")
    for key in TEAM_METRIC_KEYS:
        info = glossary.TEAM_METRICS[key]
        assert info.label and info.meaning and info.better in ("high", "low")


def test_every_radar_axis_can_be_described():
    for line, axes in LINE_AXES.items():
        for ax in axes:
            assert ax["key"] in AXIS_PHRASES or ax["key"] in _PROFILE_SKIP, (line, ax["key"])
            assert not re.search(r"[A-Za-z_]", ax["label"]), f"axis label not reader-facing: {ax['label']}"
    for ax in TEAM_AXES:
        assert not re.search(r"[A-Za-z_]", ax["label"]), ax["label"]


def test_insights_and_crosschecks_use_labelled_vocabulary(docs):
    for phase, doc in docs.items():
        for it in doc["insights"]:
            assert it["kind"] in glossary.INSIGHT_KIND_LABELS, it["kind"]
            for key in it["evidence"]:
                assert key in glossary.EVIDENCE_LABELS or key in glossary.EVIDENCE_HIDDEN, (phase, it["kind"], key)
        for row in doc["crosscheck"]["rows"]:
            assert row["status"] in glossary.CROSSCHECK_STATUS_LABELS
            for side in ("home_evidence", "away_evidence"):
                for key in row[side]:
                    assert key in glossary.EVIDENCE_LABELS, (phase, key)


def test_match_data_from_the_fixture_is_fully_labelled(docs):
    live = docs["live"]["sections"]["2c_live_state"]
    funnel_keys = {k for _, fields in glossary.LIVE_FUNNEL_GROUPS for k, _ in fields}
    for side in ("home", "away"):
        assert set(live["teams"][side]) <= funnel_keys, set(live["teams"][side]) - funnel_keys
    assert set(live["physical_drain"]) <= {k for k, _ in glossary.LIVE_DRAIN_LABELS}
    for m in live["second_half_models"]["models"]:
        assert m["id"] in glossary.SECOND_HALF_MODEL_LABELS
    story = docs["post"]["sections"]["2b_match_story"]
    for grp in story["team_stats"]:
        assert grp["key"] in glossary.TEAM_STAT_GROUP_LABELS, grp["key"]
        for row in grp["rows"]:
            assert row["key"] in glossary.TEAM_STAT_LABELS, row["key"]


def test_team_names_come_from_config_with_a_safe_fallback(views):
    assert views["pre"]["hero"]["title"] == "AC米兰 对 帕尔马"
    assert team_display_name("ac_milan") == "AC米兰"
    assert team_display_name("no_such_team", "Somewhere FC") == "Somewhere FC"
    assert glossary.team_display({"team_name": "Somewhere FC"}) == "Somewhere FC"


# ------------------------------------------- statements that would mislead


def _item(doc: Dict[str, Any], aud: str, item_id: str) -> Dict[str, Any]:
    return next(it for it in doc["audience_views"][aud]["items"] if it["id"] == item_id)


def test_half_time_ratings_are_not_judged_against_full_match_baselines(docs):
    live = docs["live"]
    ids = {it["id"] for aud in AUDIENCES for it in live["audience_views"][aud]["items"]}
    # A 45-minute rating sits on a different scale from the long-term average, and the
    # pre-match scouting lists are not a half-time instruction.
    assert not ids & {"fan.surprises", "coach.threats", "coach.targets", "coach.availability"}
    for note in live["player_notes"].values():
        for aud in AUDIENCES:
            assert "低于赛前预期" not in note[aud] and "高于赛前预期" not in note[aud]
    assert "不在同一把尺子上" in _item(live, "coach", "coach.delivery")["text"]
    load = _item(live, "coach", "coach.load_projection")
    assert "优先考虑" not in load["text"] and "不能单独作为换人的依据" in load["text"]


def test_injury_lists_cover_small_sample_players_too(docs):
    doc = docs["pre"]
    flagged = [
        p["player_name"]
        for side in ("home", "away")
        for p in doc["players"][side] + ((doc["sections"].get("3b_small_sample_watch") or {}).get(side) or [])
        if glossary.has_injury(p.get("current_tm_injury"))
    ]
    assert flagged, "fixture should contain injured players"
    for aud, item_id in (("fan", "fan.fitness"), ("director", "director.risks")):
        item = _item(doc, aud, item_id)
        assert item["evidence"]["injured"] == len(set(flagged))
        listed = " ".join(item["bullets"])
        assert all(name in listed for name in flagged), item_id


@pytest.mark.parametrize("phase", ["live", "post"])
def test_match_day_absentees_are_all_named(docs, phase):
    doc = docs[phase]
    state = doc["sections"].get("2c_live_state") or doc["sections"].get("2b_match_story") or {}
    absent = [row["name"] for side in ("home", "away") for row in (state.get("unavailable") or {}).get(side) or []]
    assert absent, "fixture should list absentees"
    for aud, item_id in (("fan", "fan.fitness"), ("director", "director.risks")):
        item = _item(doc, aud, item_id)
        assert item["evidence"]["unavailable"] == len(absent)
        assert all(name in " ".join(item["bullets"]) for name in absent), (phase, item_id)


def test_weak_points_match_the_player_cards(docs):
    doc = docs["pre"]
    weak = {
        p["player_name"]
        for side in ("home", "away")
        for p in doc["players"][side]
        if radar_profile(doc["radars"]["players"], p)["weaknesses"] or p.get("line") == "GK"
    }
    named = [b.split("（")[0] for b in _item(doc, "coach", "coach.targets")["bullets"] if "（" in b]
    assert named and set(named) <= weak


def test_keepers_are_not_credited_with_on_pitch_impact(docs):
    doc = docs["pre"]
    keepers = [p["player_name"] for side in ("home", "away") for p in doc["players"][side] if p.get("line") == "GK"]
    assert keepers
    texts = [i["text"] for i in doc["insights"] if i["kind"] == "system_value"]
    texts += _item(doc, "director", "director.hidden_value")["bullets"]
    assert not [t for t in texts for k in keepers if k in t]


def test_injury_tags_and_return_dates_read_in_chinese():
    assert glossary.injury_label("Hamstring strain").startswith("大腿后侧肌肉拉伤")
    assert glossary.injury_label("Some new tag") == "Some new tag"
    assert glossary.return_label("Mid January 2027") == "2027年1月中旬"
    assert glossary.return_label("Unknown") == "Unknown"


def test_added_time_and_injury_substitutions_are_kept(docs):
    story = docs["post"]["sections"]["2b_match_story"]
    red = next(c for c in story["cards"] if c["card"] == "Red")
    assert red["player"] == "Giovanni Fabbian" and red["minute_label"] == "90+5"
    rabiot = next(s for s in story["substitutions"] if s["player_out"] == "Adrien Rabiot")
    assert rabiot["injured_out"] is True
    note = docs["post"]["player_notes"]["ac_milan:Adrien Rabiot"]["fan"]
    assert "第 68 分钟被换下" in note and "因伤" in note


# ------------------------------------------------ numbers that would be wrong


def _cards(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [p for side in ("home", "away") for p in doc["players"][side]]


def test_stats_the_provider_did_not_publish_are_never_shown_as_zero(docs):
    snapshot = json.loads(Path(HT).read_text(encoding="utf-8"))
    field_to_metric = {
        "xg_1h": "gs_weighted_xg_p90",
        "xa_1h": "gs_weighted_xa_p90",
        "chances_created_1h": "chances_created_p90",
        "passes_final3rd_1h": "progression_passes_p90",
        "dribbles_succ_att": "dribbles_succ_p90",
        "dispossessed_1h": "possession_lost_p90",
        "dribbled_past_1h": "dribbled_past_p90",
        "fouls_drawn_1h": "fouls_drawn_p90",
        "def_actions_1h": "def_actions_p90",
    }
    cards = {p["player_name"]: p for p in _cards(docs["live"])}
    checked = 0
    for team in snapshot["engine1_live_1h_players_4lines"].values():
        for starter in team["starters"]:
            for field in starter["missing_stats"]:
                metric = field_to_metric.get(field)
                if metric:
                    assert (cards[starter["player_name"]]["metrics"].get(metric) or {}).get("actual") is None, (starter["player_name"], metric)
                    checked += 1
    assert checked >= 50


def test_analyzer_records_which_stats_were_not_published():
    assert set(_missing_stats({})) == set(_STAT_SOURCES)
    published = {"expected_goals": 0.0, "interceptions": 2}
    missing = _missing_stats(published)
    assert "xg_1h" not in missing and "def_actions_1h" not in missing and "xa_1h" in missing


def test_half_time_data_note_is_built_from_the_shots_not_hard_coded():
    assert _live_data_note([]) == ""
    note = _live_data_note([{"player": "A. Player", "minute": 7, "xgot": 0.0, "is_saved_off_line": True}])
    assert "A. Player" in note and "7" in note and "Rabiot" not in note and "拉比奥" not in note


@pytest.mark.parametrize("phase,allowed", [("live", glossary.LIVE_ACTUAL_KEYS), ("post", glossary.POST_ACTUAL_KEYS)])
def test_match_values_only_exist_for_metrics_the_pipeline_reads(docs, phase, allowed):
    seen = {k for p in _cards(docs[phase]) for k, mv in p["metrics"].items() if mv.get("actual") is not None}
    assert seen and seen <= set(allowed)


def test_running_totals_are_added_not_averaged_after_the_match(docs):
    checked = 0
    for p in _cards(docs["post"]):
        for key in CUMULATIVE_METRICS:
            mv = p["metrics"].get(key) or {}
            if all(mv.get(s) is not None for s in ("long", "actual", "updated_long")):
                assert mv["updated_long"] == pytest.approx(mv["long"] + mv["actual"], abs=1e-3), (p["player_name"], key)
                # A good match can never lower a running total, nor a bad one raise it.
                assert (mv["updated_long"] - mv["long"]) * mv["actual"] >= 0
                checked += 1
    assert checked >= 4


def test_short_appearances_leave_the_average_rating_unchanged(docs):
    post = docs["post"]
    ratings = {p["player_name"]: p["metrics"].get("rating_avg_15m") or {} for p in _cards(post)}
    short = {
        name: mv for name, mv in ratings.items()
        if (mv.get("match_minutes") or 90) < 45 and mv.get("actual") is not None and mv.get("long") is not None
    }
    assert len(short) >= 3, "fixture should contain substitutes who played under 45 minutes"
    on_board = {r["player_name"] for r in post["sections"]["5b_updated_long_board"]}
    for name, mv in short.items():
        assert mv["updated_long"] == mv["long"], name
        assert name not in on_board


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_both_matchup_rows_follow_the_rule_printed_under_the_table(docs, phase):
    doc = docs[phase]
    home, away = doc["teams"]["home"]["team_key"], doc["teams"]["away"]["team_key"]
    rows = doc["sections"]["2_ability_gap"]["signed_matchup_matrix"]
    assert len(rows) == 2
    for row, (attacker, defender) in zip(rows, ((home, away), (away, home))):
        favoured = attacker if (row["own_strength_long"] + row["opp_vulnerability_long"]) / 2 > 1.32 else defender
        assert row["edge_to"] == favoured, row["claim"]


def test_matchup_rule_is_the_same_whichever_side_attacks():
    # 1.40 created against 1.50 conceded averages above the 1.32 baseline: attacker favoured,
    # even though the attacker creates less than the defender concedes.
    assert common.matchup_edge("att", "def", 1.40, 1.50) == "att"
    assert common.matchup_edge("att", "def", 0.99, 1.34) == "def"
    assert common.matchup_edge("att", "def", 1.54, 1.68) == "att"


def test_an_injury_never_improves_a_negative_expectation(docs):
    checked = 0
    for p in _cards(docs["pre"]):
        if not glossary.has_injury(p.get("current_tm_injury")):
            continue
        for key in ("on_off_npxg_diff_p90", "finishing_xgot_minus_xg"):
            mv = p["metrics"].get(key) or {}
            if mv.get("long") is not None and mv["long"] < 0:
                assert mv["expected"] < mv["long"], (p["player_name"], key, mv["long"], mv["expected"])
                checked += 1
    assert checked >= 1


@pytest.mark.parametrize("phase", ["pre", "live", "post"])
def test_report_does_not_claim_to_contain_no_estimates(views, phase):
    text = " ".join(_reader_strings(views[phase]))
    assert "没有手工填写或估算的数字" not in text and "推算值" in text


# -------------------------------------------------------------- match facts


def test_post_match_story_carries_the_facts_readers_ask_for(docs):
    story = docs["post"]["sections"]["2b_match_story"]
    assert story["score"] == {"home": 1, "away": 0} and story["score_source"] == "match_header"
    assert len(story["substitutions"]) == 10
    jashari = next(s for s in story["substitutions"] if s["player_in"] == "Ardon Jashari")
    assert jashari["player_out"] == "Adrien Rabiot" and jashari["minute"] == 68 and jashari["is_home"] is True
    assert story["player_of_the_match"]["player_name"] == "Emanuele Valeri"
    assert story["context"]["stadium"] and story["context"]["referee"]
    top = next(g for g in story["team_stats"] if g["key"] == "top_stats")
    shots = next(r for r in top["rows"] if r["key"] == "total_shots")
    assert (shots["home"], shots["away"]) == (19, 4)


def test_goalless_match_reads_the_score_from_the_header_not_from_silence(tmp_path):
    base = {
        "general": {},
        "content": {"lineup": {"homeTeam": {}, "awayTeam": {}}, "matchFacts": {"events": {"events": []}}, "playerStats": {}},
    }
    with_header = dict(base, header={"teams": [{"score": 0}, {"score": 0}]})
    p = tmp_path / "nil_nil.json"
    p.write_text(json.dumps(with_header), encoding="utf-8")
    story = _parse_match_story(p)
    assert story["score"] == {"home": 0, "away": 0} and story["score_source"] == "match_header"

    q = tmp_path / "no_header.json"
    q.write_text(json.dumps(base), encoding="utf-8")
    story = _parse_match_story(q)
    # No header and no goal events: the score is unknown, not 0-0.
    assert story["score"] == {"home": None, "away": None}


def test_live_state_keeps_missing_ratings_missing():
    state = _load_live_state(HT, HOME, AWAY)
    assert state["available"] is True and state["score"] == {"home": 0, "away": 0}
    comotto = next(b for b in state["bench"]["home"] if b["player_name"] == "Christian Comotto")
    assert comotto["pre_rating_avg_15m"] is None  # the analyzer stores a missing rating as 0.0
    assert len(state["load_projection"]["home"]) == 11 and len(state["tempo"]) == 3


def test_live_state_without_analyzer_layout_is_marked_unavailable(tmp_path):
    p = tmp_path / "raw.json"
    p.write_text(json.dumps({"content": {"playerStats": {}}}), encoding="utf-8")
    state = _load_live_state(str(p), HOME, AWAY)
    assert state["available"] is False and state["reason"]


def test_section_titles_cover_every_see_link(docs):
    for doc in docs.values():
        for aud in AUDIENCES:
            for it in doc["audience_views"][aud]["items"]:
                assert it["see"] in SECTION_TITLES, (it["id"], it["see"])
