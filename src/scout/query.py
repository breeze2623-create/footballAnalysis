"""Scout query APIs built on the shared metric framework."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.crosscheck import build_crosscheck
from src.core.expectancy import apply_expected_to_card, build_expected_roster
from src.core.metric_card import (
    build_player_card,
    build_roster_cards,
    build_team_card,
    find_player_card,
    iter_player_rows,
    load_team_report,
)
from src.core.radar import overlay_player_radar, player_radar, team_radar
from src.core.validate import validate_scout_payload

OUT_SCOUT = Path("outputs/scout")
OUT_SCOUT.mkdir(parents=True, exist_ok=True)

KNOWN_TEAMS = ["ac_milan", "parma", "chelsea", "liverpool"]


def _resolve_team_for_player(player_name: str, team_key: Optional[str] = None) -> str:
    if team_key:
        return team_key
    name_l = player_name.lower()
    for tk in KNOWN_TEAMS:
        try:
            rep = load_team_report(tk)
        except FileNotFoundError:
            continue
        for row in iter_player_rows(rep):
            if name_l in str(row["player_name"]).lower():
                return tk
    raise KeyError(f"无法定位球员所属球队：{player_name}")


def scout_player(player_name: str, team_key: Optional[str] = None, vs_team: Optional[str] = None) -> Dict[str, Any]:
    tk = _resolve_team_for_player(player_name, team_key)
    report = load_team_report(tk)
    card = find_player_card(tk, player_name)
    opp = load_team_report(vs_team) if vs_team else None
    card = apply_expected_to_card(card, report, opp)
    payload = {
        "mode": "player",
        "player": card.to_dict(),
        "radar": player_radar(card, "long"),
        "radar_overlay": overlay_player_radar(card, ["long", "expected"]),
        "notes": card.notes,
    }
    payload["validation"] = validate_scout_payload(payload)
    out = OUT_SCOUT / f"player_{tk}_{card.player_name.replace(' ', '_')}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["output_path"] = str(out)
    return payload


def scout_compare(players: List[str], team_hints: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    team_hints = team_hints or {}
    cards = []
    for name in players:
        tk = _resolve_team_for_player(name, team_hints.get(name))
        report = load_team_report(tk)
        card = find_player_card(tk, name)
        card = apply_expected_to_card(card, report, None)
        cards.append(card)
    # Diff table on shared metrics
    keys = sorted(set().union(*[set(c.metrics.keys()) for c in cards]))
    diffs = []
    if len(cards) >= 2:
        a, b = cards[0], cards[1]
        for k in keys:
            va = a.metrics.get(k).long if k in a.metrics else None
            vb = b.metrics.get(k).long if k in b.metrics else None
            if va is None and vb is None:
                continue
            diffs.append({
                "metric": k,
                a.player_name: va,
                b.player_name: vb,
                "delta_a_minus_b": None if (va is None or vb is None) else round(va - vb, 4),
            })
    payload = {
        "mode": "compare",
        "players": [c.to_dict() for c in cards],
        "radars": {c.player_name: player_radar(c, "long") for c in cards},
        "diffs": diffs,
    }
    payload["validation"] = validate_scout_payload(payload)
    out = OUT_SCOUT / ("compare_" + "_vs_".join(p.replace(" ", "_") for p in players[:3]) + ".json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["output_path"] = str(out)
    return payload


def scout_rank(team_key: str, line: Optional[str] = None, by: str = "rating_avg_15m", limit: int = 10) -> Dict[str, Any]:
    cards = build_roster_cards(team_key)
    if line:
        cards = [c for c in cards if c.line == line]
    rows = []
    for c in cards:
        mv = c.metrics.get(by)
        if not mv or mv.long is None:
            continue
        rows.append({
            "player_name": c.player_name,
            "line": c.line,
            "metric": by,
            "value": mv.long,
            "window_mins": c.window_mins,
            "sample_tier": c.sample_tier,
            "load_light_14d": c.load_light_14d,
            "confidence": c.confidence,
            "source": mv.source_long,
        })
    # Higher is better by default; known risk metrics sort ascending.
    lower_better = by in ("possession_lost_p90", "dribbled_past_p90", "cards_p90", "consistency_cv")
    # Prefer core / adequate minutes so tiny samples do not own the #1 slot.
    core_rows = [r for r in rows if r["sample_tier"] == "core" or int(r.get("window_mins") or 0) >= 270]
    ranking_pool = core_rows if core_rows else rows
    ranking_pool.sort(key=lambda r: r["value"], reverse=not lower_better)
    # Percentile vs full filtered cohort BEFORE limit truncation (avoid limit-dependent scores).
    if ranking_pool:
        vals = [r["value"] for r in ranking_pool]
        lo, hi = min(vals), max(vals)
        for r in ranking_pool:
            if hi == lo:
                r["score_0_100"] = 50.0
            elif lower_better:
                r["score_0_100"] = round(100.0 * (hi - r["value"]) / (hi - lo), 1)
            else:
                r["score_0_100"] = round(100.0 * (r["value"] - lo) / (hi - lo), 1)
            r["cohort_n"] = len(ranking_pool)
            r["ranking_pool"] = "core_or_270m" if core_rows else "all_available"
    rows = ranking_pool[:limit]
    payload = {
        "mode": "rank",
        "team_key": team_key,
        "line": line,
        "by": by,
        "lower_better": lower_better,
        "min_minutes_policy": "prefer sample_tier=core or window_mins>=270",
        "rows": rows,
    }
    payload["validation"] = validate_scout_payload(payload)
    out = OUT_SCOUT / f"rank_{team_key}_{line or 'ALL'}_{by}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["output_path"] = str(out)
    return payload


def scout_matchup_gaps(home_key: str, away_key: str) -> Dict[str, Any]:
    home_team = build_team_card(home_key)
    away_team = build_team_card(away_key)
    home_players = build_expected_roster(home_key, away_key)
    away_players = build_expected_roster(away_key, home_key)
    cross = build_crosscheck(home_team, away_team, home_players, away_players)

    gaps = []
    # Attack vs defense axes
    h_att = home_team.metrics["bayesian_smoothed_npxg_pm"].long
    a_def = away_team.metrics["bayesian_smoothed_npxga_pm"].long
    if h_att is not None and a_def is not None:
        gaps.append({
            "gap": "home_attack_vs_away_defense",
            "home_value": h_att,
            "away_value": a_def,
            "edge_to": home_key if h_att > (2.64 - a_def) else away_key,
            "explanation": f"{home_key} NPxG {h_att} vs {away_key} NPxGA {a_def}",
        })
    a_att = away_team.metrics["bayesian_smoothed_npxg_pm"].long
    h_def = home_team.metrics["bayesian_smoothed_npxga_pm"].long
    if a_att is not None and h_def is not None:
        gaps.append({
            "gap": "away_attack_vs_home_defense",
            "home_value": h_def,
            "away_value": a_att,
            "edge_to": away_key if a_att > (2.64 - h_def) else home_key,
            "explanation": f"{away_key} NPxG {a_att} vs {home_key} NPxGA {h_def}",
        })

    payload = {
        "mode": "matchup_gaps",
        "home": home_team.to_dict(),
        "away": away_team.to_dict(),
        "team_radars": {
            home_key: team_radar(home_team, "long"),
            away_key: team_radar(away_team, "long"),
        },
        "gaps": gaps,
        "crosscheck": cross,
    }
    payload["validation"] = validate_scout_payload(payload)
    out = OUT_SCOUT / f"matchup_gaps_{home_key}_vs_{away_key}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["output_path"] = str(out)
    return payload
