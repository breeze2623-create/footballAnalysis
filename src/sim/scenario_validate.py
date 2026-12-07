"""End-to-end scenario simulation gate: scout + pre/live/post match analysis."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.briefing.live import build_live_brief
from src.briefing.post import build_post_brief
from src.briefing.pre import build_pre_brief
from src.scout.query import scout_compare, scout_matchup_gaps, scout_player, scout_rank
from src.sim.plan_checklist import run_plan_checklist

OUT = Path("outputs/briefs")
OUT.mkdir(parents=True, exist_ok=True)


def _ok(v: Dict[str, Any]) -> bool:
    """Hard gate: only STATUS=PASS is success. NEEDS_REVIEW is not a green light."""
    if not v:
        return False
    if v.get("fail_count", 0) > 0:
        return False
    return v.get("STATUS") == "PASS"


def run_simulation(
    home_key: str = "ac_milan",
    away_key: str = "parma",
    ht_path: str = "outputs/ac_milan_vs_parma_ht_20261206.json",
    ft_path: str = "data/fixtures/match_5749770_ft.json",
    audit_path: str = "outputs/ac_milan_vs_parma_audit_20261206.json",
) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = []
    fails: List[str] = []

    # A. Scout simulation
    try:
        a1 = scout_player("Adrien Rabiot", team_key=home_key, vs_team=away_key)
        steps.append({"id": "A1_scout_player", "validation": a1["validation"], "path": a1.get("output_path")})
        if not _ok(a1["validation"]):
            fails.append("A1")
        # fatigue prior should be visible in notes/insights-like notes or expected<=long for rating
        rating = a1["player"]["metrics"].get("rating_avg_15m", {})
        if rating.get("expected") is None:
            fails.append("A1_missing_expected")
    except Exception as e:
        fails.append(f"A1_exception:{e}")
        steps.append({"id": "A1_scout_player", "error": str(e)})

    try:
        a2 = scout_compare(["Adrien Rabiot", "Ardon Jashari"], { "Adrien Rabiot": home_key, "Ardon Jashari": home_key })
        steps.append({"id": "A2_scout_compare", "validation": a2["validation"], "path": a2.get("output_path")})
        if not _ok(a2["validation"]):
            fails.append("A2")
    except Exception as e:
        fails.append(f"A2_exception:{e}")
        steps.append({"id": "A2_scout_compare", "error": str(e)})

    try:
        a3 = scout_rank(home_key, line="MID", by="progression_passes_p90", limit=8)
        steps.append({"id": "A3_scout_rank", "validation": a3["validation"], "n": len(a3.get("rows", [])), "path": a3.get("output_path")})
        if not _ok(a3["validation"]) or not a3.get("rows"):
            fails.append("A3")
    except Exception as e:
        fails.append(f"A3_exception:{e}")
        steps.append({"id": "A3_scout_rank", "error": str(e)})

    try:
        a4 = scout_matchup_gaps(home_key, away_key)
        steps.append({"id": "A4_matchup_gaps", "validation": a4["validation"], "path": a4.get("output_path")})
        if not _ok(a4["validation"]):
            fails.append("A4")
    except Exception as e:
        fails.append(f"A4_exception:{e}")
        steps.append({"id": "A4_matchup_gaps", "error": str(e)})

    # B. Match flow
    try:
        b1 = build_pre_brief(home_key, away_key, offline_fixture_acceptance=True)
        steps.append({"id": "B1_pre_brief", "validation": b1["validation"], "path": b1.get("output_path"), "insights": len(b1.get("insights", []))})
        if not _ok(b1["validation"]):
            fails.append("B1")
        # Prior visibility: fatigue OR injury OR Expected shrink (fixture may have no amber loads)
        has_fatigue = any(i.get("kind") == "fatigue_drag" for i in b1.get("insights", []))
        has_injury = any(i.get("kind") == "injury_drag" for i in b1.get("insights", []))
        has_shrink = False
        for side in ("home", "away"):
            for p in b1.get("players", {}).get(side, []):
                for mv in (p.get("metrics") or {}).values():
                    if mv.get("long") is not None and mv.get("expected") is not None and mv["expected"] < mv["long"]:
                        has_shrink = True
        steps[-1]["prior_visible"] = {"fatigue": has_fatigue, "injury": has_injury, "expected_shrink": has_shrink}
        if not (has_fatigue or has_injury or has_shrink):
            fails.append("B1_missing_prior")
        if not b1.get("manual_veto_checklist") or len(b1["manual_veto_checklist"]) < 10:
            fails.append("B1_manual_veto")
        if "1_provenance" not in (b1.get("sections") or {}):
            fails.append("B1_missing_sections")
    except Exception as e:
        fails.append(f"B1_exception:{e}")
        steps.append({"id": "B1_pre_brief", "error": str(e)})

    try:
        b2 = build_live_brief(home_key, away_key, ht_path, offline_fixture_acceptance=True)
        steps.append({"id": "B2_live_brief", "validation": b2["validation"], "path": b2.get("output_path")})
        if not _ok(b2["validation"]):
            fails.append("B2")
        # at least some actuals attached
        actual_n = 0
        for side in ("home", "away"):
            for p in b2.get("players", {}).get(side, []):
                for mv in (p.get("metrics") or {}).values():
                    if mv.get("actual") is not None:
                        actual_n += 1
        steps[-1]["actual_metric_count"] = actual_n
        if actual_n < 5:
            fails.append("B2_insufficient_actuals")
    except Exception as e:
        fails.append(f"B2_exception:{e}")
        steps.append({"id": "B2_live_brief", "error": str(e)})

    try:
        b3 = build_post_brief(home_key, away_key, ft_path, audit_path=audit_path, offline_fixture_acceptance=True)
        steps.append({"id": "B3_post_brief", "validation": b3["validation"], "path": b3.get("output_path")})
        if not _ok(b3["validation"]):
            fails.append("B3")
        updated_n = 0
        four_state_players = 0
        for side in ("home", "away"):
            for p in b3.get("players", {}).get(side, []):
                has_long = has_exp = has_act = has_upd = False
                for mv in (p.get("metrics") or {}).values():
                    has_long = has_long or mv.get("long") is not None
                    has_exp = has_exp or mv.get("expected") is not None
                    has_act = has_act or mv.get("actual") is not None
                    has_upd = has_upd or mv.get("updated_long") is not None
                    if mv.get("updated_long") is not None:
                        updated_n += 1
                if has_long and has_exp and has_act and has_upd:
                    four_state_players += 1
        steps[-1]["updated_metric_count"] = updated_n
        steps[-1]["four_state_player_count"] = four_state_players
        if four_state_players < 3:
            fails.append("B3_insufficient_four_state")
    except Exception as e:
        fails.append(f"B3_exception:{e}")
        steps.append({"id": "B3_post_brief", "error": str(e)})

    # Consistency: scout rating long == pre brief rating long for same player
    try:
        scout_rabiot = scout_player("Adrien Rabiot", team_key=home_key)
        pre = build_pre_brief(home_key, away_key, offline_fixture_acceptance=True)
        scout_long = scout_rabiot["player"]["metrics"]["rating_avg_15m"]["long"]
        pre_long = None
        for p in pre["players"]["home"]:
            if p["player_name"] == "Adrien Rabiot":
                pre_long = p["metrics"]["rating_avg_15m"]["long"]
                break
        consistent = scout_long == pre_long
        steps.append({
            "id": "B4_口径一致",
            "scout_long": scout_long,
            "pre_long": pre_long,
            "consistent": consistent,
        })
        if not consistent:
            fails.append("B4_口径分裂")
    except Exception as e:
        fails.append(f"B4_exception:{e}")
        steps.append({"id": "B4_口径一致", "error": str(e)})

    # C. Full 定稿 checklist (self-verify until Plan complete)
    try:
        plan = run_plan_checklist(home_key, away_key, ht_path=ht_path, ft_path=ft_path, audit_path=audit_path)
        steps.append({
            "id": "C1_plan_checklist",
            "STATUS": plan["STATUS"],
            "pass_count": plan["pass_count"],
            "fail_count": plan["fail_count"],
            "path": plan.get("output_path"),
            "fails": plan.get("fails"),
        })
        if plan["STATUS"] != "PASS":
            fails.append("C1_plan_checklist")
    except Exception as e:
        fails.append(f"C1_exception:{e}")
        steps.append({"id": "C1_plan_checklist", "error": str(e)})

    # D. Human-grade pytest acceptance (sporting-director bar)
    try:
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_human_accept_milan_parma.py"],
            check=False,
            capture_output=True,
            text=True,
        )
        steps.append({
            "id": "D1_human_accept",
            "STATUS": "PASS" if proc.returncode == 0 else "FAIL",
            "returncode": proc.returncode,
            "stdout_tail": (proc.stdout or "")[-1000:],
            "stderr_tail": (proc.stderr or "")[-1000:],
        })
        if proc.returncode != 0:
            fails.append("D1_human_accept")
    except Exception as e:
        fails.append(f"D1_exception:{e}")
        steps.append({"id": "D1_human_accept", "error": str(e)})

    result = {
        "STATUS": "PASS" if not fails else "FAIL",
        "fails": fails,
        "steps": steps,
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "fixture": f"{home_key} vs {away_key}",
    }
    out = OUT / f"scenario_validate_{home_key}_vs_{away_key}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["output_path"] = str(out)
    print(json.dumps({"STATUS": result["STATUS"], "fails": fails, "output_path": str(out)}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run_simulation()
