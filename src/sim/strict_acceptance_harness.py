"""Code-executed strict acceptance harness for Framework-first offline fixture.

Exits non-zero unless:
  - adversarial integrity tests PASS (false-green must be impossible)
  - human-accept suite PASS
  - simulate / scenario_validate STATUS==PASS
  - rebuilt pre/live/post briefs have fail_count==0 and phase coverage gates
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.briefing.live import build_live_brief
from src.briefing.post import build_post_brief
from src.briefing.pre import build_pre_brief
from src.sim.scenario_validate import run_simulation

HOME, AWAY = "ac_milan", "parma"
HT = "outputs/ac_milan_vs_parma_ht_20261206.json"
FT = "data/fixtures/match_5749770_ft.json"
AUDIT = "outputs/ac_milan_vs_parma_audit_20261206.json"
OUT = Path("outputs/briefs")


def _run_pytest() -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_adversarial_integrity.py",
        "tests/test_human_accept_milan_parma.py",
        "tests/test_framework.py",
        "tests/test_report_readability.py",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-1000:],
        "STATUS": "PASS" if proc.returncode == 0 else "FAIL",
    }


def _phase_stats(brief: Dict[str, Any]) -> Dict[str, Any]:
    players = list(brief.get("players", {}).get("home") or []) + list(brief.get("players", {}).get("away") or [])
    actual_rating_n = 0
    four_state_n = 0
    for p in players:
        r = (p.get("metrics") or {}).get("rating_avg_15m") or {}
        if r.get("actual") is not None:
            actual_rating_n += 1
            if all(r.get(k) is not None for k in ("long", "expected", "actual", "updated_long")):
                four_state_n += 1
    radars = (brief.get("radars") or {}).get("players") or {}
    actual_overlay_n = sum(1 for r in radars.values() if "actual" in (r.get("overlays") or {}))
    updated_overlay_n = sum(1 for r in radars.values() if "updated_long" in (r.get("overlays") or {}))
    return {
        "players": len(players),
        "insights": len(brief.get("insights") or []),
        "player_radars": len(radars),
        "team_radars": len((brief.get("radars") or {}).get("teams") or {}),
        "actual_rating_n": actual_rating_n,
        "four_state_n": four_state_n,
        "actual_overlay_n": actual_overlay_n,
        "updated_overlay_n": updated_overlay_n,
        "validation": brief.get("validation"),
        "provisional": (brief.get("appendix") or {}).get("provisional"),
    }


def main() -> int:
    fails: List[str] = []
    report: Dict[str, Any] = {"fixture": f"{HOME} vs {AWAY}"}

    pytest_res = _run_pytest()
    report["pytest"] = pytest_res
    if pytest_res["STATUS"] != "PASS":
        fails.append("pytest")

    pre = build_pre_brief(HOME, AWAY, offline_fixture_acceptance=True)
    live = build_live_brief(HOME, AWAY, HT, offline_fixture_acceptance=True)
    post = build_post_brief(HOME, AWAY, FT, audit_path=AUDIT, offline_fixture_acceptance=True)
    report["pre"] = _phase_stats(pre)
    report["live"] = _phase_stats(live)
    report["post"] = _phase_stats(post)

    for phase, brief in (("pre", pre), ("live", live), ("post", post)):
        v = brief.get("validation") or {}
        if v.get("fail_count", 1) != 0 or v.get("STATUS") == "FAIL":
            fails.append(f"{phase}_validation")
        if v.get("APPROVED") is True and v.get("STATUS") != "PASS":
            fails.append(f"{phase}_approved_without_pass")

    if (live.get("appendix") or {}).get("provisional") is not True:
        fails.append("live_not_provisional")
    if report["live"]["actual_rating_n"] < 6:
        fails.append("live_actual_coverage")
    if report["post"]["four_state_n"] < 6:
        fails.append("post_four_state_coverage")
    if report["pre"]["insights"] < 3 or report["pre"]["player_radars"] < 8:
        fails.append("pre_thin_payload")

    sim = run_simulation()
    report["simulate"] = {"STATUS": sim.get("STATUS"), "fails": sim.get("fails"), "output_path": sim.get("output_path")}
    if sim.get("STATUS") != "PASS":
        fails.append("simulate")

    report["fails"] = fails
    report["STATUS"] = "PASS" if not fails else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "strict_acceptance_harness_ac_milan_vs_parma.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["output_path"] = str(out_path)
    print(json.dumps({"STATUS": report["STATUS"], "fails": fails, "output_path": str(out_path)}, ensure_ascii=False, indent=2))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
