"""Shared briefing helpers."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.crosscheck import build_crosscheck
from src.core.expectancy import build_expected_roster, team_expected_metrics
from src.core.insights import collect_brief_insights
from src.core.metric_card import TeamCard, build_team_card, load_team_report
from src.core.radar import overlay_player_radar, player_radar, team_radar
from src.core.validate import validate_brief

OUT_BRIEFS = Path("outputs/briefs")
OUT_BRIEFS.mkdir(parents=True, exist_ok=True)


def _top_players(cards, n: int = 11) -> List:
    core = [c for c in cards if c.sample_tier == "core"]
    core.sort(key=lambda c: (-c.window_mins, c.line, c.player_name))
    if len(core) >= n:
        return core[:n]
    rest = [c for c in cards if c.sample_tier != "core"]
    rest.sort(key=lambda c: (-c.window_mins, c.player_name))
    return (core + rest)[:n]


def assemble_brief(
    phase: str,
    home_key: str,
    away_key: str,
    home_players,
    away_players,
    extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    home_team = build_team_card(home_key)
    away_team = build_team_card(away_key)
    # inject team expected
    h_exp = team_expected_metrics(home_key, away_key)
    a_exp = team_expected_metrics(away_key, home_key)
    for k, mv in home_team.metrics.items():
        if k in h_exp["metrics"]:
            mv.expected = h_exp["metrics"][k].get("expected")
            mv.source_expected = h_exp["metrics"][k].get("source_expected", "")
    for k, mv in away_team.metrics.items():
        if k in a_exp["metrics"]:
            mv.expected = a_exp["metrics"][k].get("expected")
            mv.source_expected = a_exp["metrics"][k].get("source_expected", "")

    home_top = _top_players(home_players, 11)
    away_top = _top_players(away_players, 11)
    insights = collect_brief_insights(home_top, away_top, home_team, away_team, phase=phase, limit=12)
    cross = build_crosscheck(home_team, away_team, home_top, away_top)

    radars_players = {}
    for c in home_top + away_top:
        states = ["long", "expected"]
        if phase in ("live", "post"):
            states.append("actual")
        if phase == "post":
            states.append("updated_long")
        radars_players[f"{c.team_key}:{c.player_name}"] = overlay_player_radar(c, states)

    brief = {
        "phase": phase,
        "fixture": f"{home_key} vs {away_key}",
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "teams": {"home": home_team.to_dict(), "away": away_team.to_dict()},
        "players": {
            "home": [c.to_dict() for c in home_top],
            "away": [c.to_dict() for c in away_top],
        },
        "radars": {
            "teams": {
                home_key: team_radar(home_team, "long"),
                away_key: team_radar(away_team, "long"),
            },
            "players": radars_players,
        },
        "insights": insights,
        "crosscheck": cross,
        "appendix": extras or {},
        "manual_gate_reminder": "第10项人工一票否决闸门（更衣室/合同/主帅信任）严禁入模，须线下核验。",
    }
    brief["validation"] = validate_brief(brief, phase=phase)
    return brief


def write_brief(brief: Dict[str, Any], home_key: str, away_key: str, phase: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = OUT_BRIEFS / f"{phase}_{home_key}_vs_{away_key}_{stamp}.json"
    path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
