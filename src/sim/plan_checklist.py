"""Programmatic 定稿 V2.1 Plan checklist against live artifacts + code surface."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.briefing.live import build_live_brief
from src.briefing.post import build_post_brief
from src.briefing.pre import build_pre_brief
from src.core.radar import LINE_AXES, TEAM_AXES
from src.scout.query import scout_compare, scout_matchup_gaps, scout_player, scout_rank

OUT = Path("outputs/briefs")
OUT.mkdir(parents=True, exist_ok=True)

REQUIRED_FILES = [
    "src/core/metric_card.py",
    "src/core/radar.py",
    "src/core/insights.py",
    "src/core/crosscheck.py",
    "src/core/validate.py",
    "src/core/expectancy.py",
    "src/scout/query.py",
    "src/briefing/pre.py",
    "src/briefing/live.py",
    "src/briefing/post.py",
    "src/briefing/audience.py",
    "src/briefing/report_view.py",
    "src/briefing/render.py",
    "src/core/glossary.py",
    "src/sim/scenario_validate.py",
    "src/cli.py",
    ".cursor/rules/football-analyst.mdc",
    "src/live_half_analyzer.py",
    "src/post_match_audit.py",
    "src/matchup_sim.py",
]


def _check(item_id: str, ok: bool, detail: str) -> Dict[str, Any]:
    return {"id": item_id, "ok": ok, "detail": detail}


def run_plan_checklist(
    home_key: str = "ac_milan",
    away_key: str = "parma",
    ht_path: str = "outputs/ac_milan_vs_parma_ht_20261206.json",
    ft_path: str = "data/fixtures/match_5749770_ft.json",
    audit_path: str = "outputs/ac_milan_vs_parma_audit_20261206.json",
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    for path in REQUIRED_FILES:
        p = Path(path)
        checks.append(_check(f"file:{path}", p.exists(), "present" if p.exists() else "MISSING"))

    # Radar axes frozen
    for line, axes in LINE_AXES.items():
        checks.append(_check(f"radar_axes:{line}", len(axes) == 6, f"n={len(axes)}"))
    checks.append(_check("radar_axes:TEAM", len(TEAM_AXES) == 6, f"n={len(TEAM_AXES)}"))

    # Scout modes
    a1 = scout_player("Adrien Rabiot", team_key=home_key, vs_team=away_key)
    checks.append(_check("A1_scout_player", a1["validation"]["fail_count"] == 0, a1["validation"]["STATUS"]))
    checks.append(_check(
        "A1_expected",
        a1["player"]["metrics"]["rating_avg_15m"].get("expected") is not None,
        str(a1["player"]["metrics"]["rating_avg_15m"].get("expected")),
    ))
    a2 = scout_compare(["Adrien Rabiot", "Ardon Jashari"], {"Adrien Rabiot": home_key, "Ardon Jashari": home_key})
    checks.append(_check("A2_scout_compare", a2["validation"]["fail_count"] == 0, a2["validation"]["STATUS"]))
    a3 = scout_rank(home_key, line="MID", by="progression_passes_p90", limit=8)
    checks.append(_check("A3_scout_rank", a3["validation"]["fail_count"] == 0 and bool(a3.get("rows")), a3["validation"]["STATUS"]))
    a4 = scout_matchup_gaps(home_key, away_key)
    checks.append(_check("A4_matchup_gaps", a4["validation"]["fail_count"] == 0 and bool(a4.get("crosscheck", {}).get("rows")), a4["validation"]["STATUS"]))

    pre = build_pre_brief(home_key, away_key, offline_fixture_acceptance=True)
    checks.append(_check("B1_pre_fail_count", pre["validation"]["fail_count"] == 0, pre["validation"]["STATUS"]))
    checks.append(_check("B1_sections", all(k in pre.get("sections", {}) for k in (
        "1_provenance", "2_ability_gap", "3_line_matchup", "4_radar_wall", "5_insights", "6_crosscheck", "8_manual_veto"
    )), ",".join(sorted((pre.get("sections") or {}).keys()))))
    checks.append(_check("B1_manual_veto_10", len(pre.get("manual_veto_checklist") or []) == 10, str(len(pre.get("manual_veto_checklist") or []))))
    checks.append(_check("B1_insights_have_evidence", all(i.get("evidence") for i in pre.get("insights") or []), f"n={len(pre.get('insights') or [])}"))
    # Prior: injury insight OR expected<=long somewhere OR fixture has no amber loads
    has_injury = any(i.get("kind") == "injury_drag" for i in pre.get("insights") or [])
    has_exp_shrink = False
    for side in ("home", "away"):
        for p in pre["players"][side]:
            for mv in (p.get("metrics") or {}).values():
                if mv.get("long") is not None and mv.get("expected") is not None and mv["expected"] < mv["long"]:
                    has_exp_shrink = True
    checks.append(_check("B1_prior_visible", has_injury or has_exp_shrink, f"injury={has_injury}, shrink={has_exp_shrink}"))
    checks.append(_check("B1_sim_appendix_policy", "sim_and_scripts_policy" in (pre.get("appendix") or {}), "ok"))

    live = build_live_brief(home_key, away_key, ht_path, offline_fixture_acceptance=True)
    checks.append(_check("B2_live_fail_count", live["validation"]["fail_count"] == 0, live["validation"]["STATUS"]))
    checks.append(_check("B2_provisional", bool((live.get("appendix") or {}).get("provisional")), str((live.get("appendix") or {}).get("provisional"))))
    checks.append(_check(
        "B2_uses_live_half",
        (live.get("appendix") or {}).get("actual_source") == "live_half_analyzer",
        str((live.get("appendix") or {}).get("actual_source")),
    ))
    actual_n = 0
    for side in ("home", "away"):
        for p in live["players"][side]:
            for mv in (p.get("metrics") or {}).values():
                if mv.get("actual") is not None:
                    actual_n += 1
    checks.append(_check("B2_actuals", actual_n >= 5, f"actual_metric_count={actual_n}"))

    post = build_post_brief(home_key, away_key, ft_path, audit_path=audit_path, offline_fixture_acceptance=True)
    checks.append(_check("B3_post_fail_count", post["validation"]["fail_count"] == 0, post["validation"]["STATUS"]))
    four = 0
    for side in ("home", "away"):
        for p in post["players"][side]:
            ok = False
            for mv in (p.get("metrics") or {}).values():
                if all(mv.get(k) is not None for k in ("long", "expected", "actual", "updated_long")):
                    ok = True
                    break
            if ok:
                four += 1
    checks.append(_check("B3_four_state", four >= 3, f"four_state_players={four}"))
    checks.append(_check("B3_correction_board", bool(post.get("updated_long_board")), f"n={len(post.get('updated_long_board') or [])}"))
    checks.append(_check("B3_audit_appendix", "audit_summary" in (post.get("appendix") or {}), "ok" if audit_path else "skipped"))
    zero_ratings = []
    for side in ("home", "away"):
        for p in post.get("players", {}).get(side, []):
            r = (p.get("metrics") or {}).get("rating_avg_15m") or {}
            if r.get("actual") == 0.0:
                zero_ratings.append(p.get("player_name"))
    checks.append(_check("B3_no_fake_zero_rating", not zero_ratings, f"zero_actuals={zero_ratings}"))
    injured_shrunk = False
    for side in ("home", "away"):
        for p in pre.get("players", {}).get(side, []):
            if p.get("current_tm_injury") in ("None", "", None):
                continue
            r = (p.get("metrics") or {}).get("rating_avg_15m") or {}
            if r.get("long") is not None and r.get("expected") is not None and r["expected"] < r["long"]:
                injured_shrunk = True
    checks.append(_check("B1_injured_expected_shrink", injured_shrunk, "Expected<Long for ≥1 injured"))

    scout_long = a1["player"]["metrics"]["rating_avg_15m"]["long"]
    pre_long = next(p["metrics"]["rating_avg_15m"]["long"] for p in pre["players"]["home"] if p["player_name"] == "Adrien Rabiot")
    checks.append(_check("B4_口径一致", scout_long == pre_long, f"scout={scout_long}, pre={pre_long}"))

    # One report must serve three readers: each phase needs evidenced findings for the fan,
    # the coach and the sporting director, plus the rendered report files a person opens.
    for phase, doc in (("pre", pre), ("live", live), ("post", post)):
        views = doc.get("audience_views") or {}
        counts = {aud: len((views.get(aud) or {}).get("items") or []) for aud in ("fan", "coach", "director")}
        checks.append(_check(f"audience_views:{phase}", all(n >= 3 for n in counts.values()), str(counts)))
        noted = len(doc.get("player_notes") or {})
        carded = len(doc["players"]["home"]) + len(doc["players"]["away"])
        checks.append(_check(f"player_notes:{phase}", noted == carded, f"notes={noted}, players={carded}"))
        arts = doc.get("coach_artifacts") or {}
        files_ok = bool(arts.get("html")) and Path(arts["html"]).exists() and Path(arts.get("markdown", "")).exists()
        checks.append(_check(f"report_files:{phase}", files_ok, str(arts)))

    # Insight kind coverage across pre/live/post
    kinds = {i["kind"] for b in (pre, live, post) for i in b.get("insights") or []}
    for required in ("injury_drag", "system_value", "delivery_gap", "team_attack", "team_defense"):
        checks.append(_check(f"insight_kind:{required}", required in kinds, f"present_kinds={sorted(kinds)}"))

    fails = [c for c in checks if not c["ok"]]
    result = {
        "STATUS": "PASS" if not fails else "FAIL",
        "fail_count": len(fails),
        "pass_count": sum(1 for c in checks if c["ok"]),
        "checks": checks,
        "fails": fails,
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "fixture": f"{home_key} vs {away_key}",
        "plan": "Framework-first Agent 定稿 V2.1",
    }
    out = OUT / f"plan_checklist_{home_key}_vs_{away_key}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["output_path"] = str(out)
    print(json.dumps({"STATUS": result["STATUS"], "fail_count": result["fail_count"], "pass_count": result["pass_count"], "output_path": str(out)}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run_plan_checklist()
