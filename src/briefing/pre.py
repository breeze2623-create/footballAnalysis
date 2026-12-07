"""Pre-match dual-team briefing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.briefing.common import assemble_brief, write_brief
from src.core.expectancy import build_expected_roster


def build_pre_brief(
    home_key: str,
    away_key: str,
    include_sim_appendix: bool = True,
    *,
    offline_fixture_acceptance: bool = False,
) -> Dict[str, Any]:
    home_players = build_expected_roster(home_key, away_key)
    away_players = build_expected_roster(away_key, home_key)

    appendix: Dict[str, Any] = {"role": "锦上添花附录，非能力主轴"}
    sim_path = Path(f"outputs/{home_key}_vs_{away_key}_sim.json")
    if include_sim_appendix and sim_path.exists():
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        appendix["matchup_sim_summary"] = {
            "source": str(sim_path),
            "probs_1x2_pct": sim.get("model_2_dual_engine_main", {}).get("probs_1x2_pct"),
            "top_scorelines": sim.get("model_2_dual_engine_main", {}).get("top_10_scorelines", [])[:5],
            "disclaimer": "概率附录，不替代球员能力解读",
        }

    brief = assemble_brief(
        "pre",
        home_key,
        away_key,
        home_players,
        away_players,
        extras=appendix,
        clear_manual_veto_for_offline=offline_fixture_acceptance,
    )
    path = write_brief(brief, home_key, away_key, "pre")
    brief["output_path"] = str(path)
    # also write validation sidecar
    val_path = Path("outputs/briefs") / f"_validate_pre_{home_key}_vs_{away_key}.json"
    val_path.write_text(json.dumps(brief["validation"], ensure_ascii=False, indent=2), encoding="utf-8")
    return brief
