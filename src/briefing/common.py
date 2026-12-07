"""Shared briefing helpers — Framework brief structure per 定稿 V2.1."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.crosscheck import build_crosscheck
from src.core.expectancy import team_expected_metrics
from src.core.insights import collect_brief_insights
from src.core.metric_card import build_team_card, load_team_report
from src.core.radar import overlay_player_radar, team_radar
from src.core.validate import validate_brief

OUT_BRIEFS = Path("outputs/briefs")
OUT_BRIEFS.mkdir(parents=True, exist_ok=True)

def _veto_items(status: str = "unchecked", reviewer: str = "", note: str = "") -> List[Dict[str, Any]]:
    base = [
        "更衣室化学反应 / 核心球员心态是否异常",
        "合同谈判 / 转会传闻是否影响投入度",
        "主帅信任度 / 排兵意图是否与数据画像冲突",
        "隐藏伤病体感（队医/边线信息，未入 TM）",
        "裁判尺度与红黄牌风险环境",
        "天气 / 球场 / 旅行异常（数据未覆盖）",
        "杯赛轮换政治与联赛优先级",
        "对手针对性变阵（赛前情报 vs 模型假设）",
        "点球/定位球专项人员临场变更",
        "媒体/球迷舆论压力对年轻球员的额外方差",
    ]
    return [
        {
            "id": i + 1,
            "item": text,
            "status": status,  # unchecked | cleared | vetoed
            "reviewer": reviewer,
            "notes": note,
            "timestamp_utc": None,
        }
        for i, text in enumerate(base)
    ]


MANUAL_VETO_CHECKLIST = _veto_items("unchecked")

NARRATIVE_ORDER = [
    "① 数据溯源",
    "② 长期能力差（Long）",
    "③ 对位 Expected（疲劳/伤病/对手）",
    "④ 赛中/赛后 Actual 偏离（provisional 降置信）",
    "⑤ UpdatedLong 修正（仅赛后）",
    "⑥ 洞察（须 evidence）+ 双队交叉验证",
    "⑦ 附录：sim/剧本/评分（不得压过能力主叙事）",
    "⑧ 第10项人工一票否决清单（严禁入模）",
]


def _top_players(cards, n: int = 11) -> List:
    core = [c for c in cards if c.sample_tier == "core"]
    core.sort(key=lambda c: (-c.window_mins, c.line, c.player_name))
    if len(core) >= n:
        return core[:n]
    rest = [c for c in cards if c.sample_tier != "core"]
    rest.sort(key=lambda c: (-c.window_mins, c.player_name))
    return (core + rest)[:n]


def select_match_players(cards, observed_names: List[str], n: int = 14) -> List:
    """Prefer actual match participants (HT/FT) over season-minutes defaults.

    Order follows `observed_names`. Missing observed names are skipped (cannot invent
    cards). Remaining slots filled from season core minutes so thin samples still fail
    closed rather than silently dropping below radar gates.
    """
    by_name = {c.player_name: c for c in cards}
    selected: List = []
    seen = set()
    for name in observed_names:
        card = by_name.get(name)
        if not card or name in seen:
            continue
        selected.append(card)
        seen.add(name)
        if len(selected) >= n:
            return selected
    for card in _top_players(cards, n=max(n, 11)):
        if card.player_name in seen:
            continue
        selected.append(card)
        seen.add(card.player_name)
        if len(selected) >= n:
            break
    return selected


def _provenance(home_key: str, away_key: str, home_team, away_team) -> Dict[str, Any]:
    home_rep = load_team_report(home_key)
    away_rep = load_team_report(away_key)
    return {
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "core_minutes_threshold": 270,
        "home": {
            "team": home_team.team_name,
            "report": f"outputs/{home_key}_report.json",
            "matches_with_xg": home_team.matches_with_xg,
            "imputed_cup_matches": home_team.imputed_cup_matches,
            "engine2_as_of_utc": home_rep.get("engine2", {}).get("as_of_utc"),
            "upcoming": home_rep.get("engine2", {}).get("upcoming_schedule", {}),
        },
        "away": {
            "team": away_team.team_name,
            "report": f"outputs/{away_key}_report.json",
            "matches_with_xg": away_team.matches_with_xg,
            "imputed_cup_matches": away_team.imputed_cup_matches,
            "engine2_as_of_utc": away_rep.get("engine2", {}).get("as_of_utc"),
            "upcoming": away_rep.get("engine2", {}).get("upcoming_schedule", {}),
        },
        "note": "所有数字须可反查至 report / scout / brief JSON；禁止心算编数。",
    }


def _ability_gap(home_team, away_team) -> Dict[str, Any]:
    def _m(team, key, state="long"):
        mv = team.metrics.get(key)
        return getattr(mv, state) if mv else None

    h_att_l = _m(home_team, "bayesian_smoothed_npxg_pm")
    h_att_e = _m(home_team, "bayesian_smoothed_npxg_pm", "expected")
    a_def_l = _m(away_team, "bayesian_smoothed_npxga_pm")
    a_att_l = _m(away_team, "bayesian_smoothed_npxg_pm")
    a_att_e = _m(away_team, "bayesian_smoothed_npxg_pm", "expected")
    h_def_l = _m(home_team, "bayesian_smoothed_npxga_pm")

    def _gap(a, b):
        if a is None or b is None:
            return None
        return round(a - b, 3)

    return {
        "home_attack_long": h_att_l,
        "home_attack_expected": h_att_e,
        "away_defense_long": a_def_l,
        "away_attack_long": a_att_l,
        "away_attack_expected": a_att_e,
        "home_defense_long": h_def_l,
        "home_finishing_long": _m(home_team, "finishing_xgot_minus_xg"),
        "away_finishing_long": _m(away_team, "finishing_xgot_minus_xg"),
        "signed_matchup_matrix": [
            {
                "claim": "home_attack_vs_away_defense",
                "own_strength_long": h_att_l,
                "opp_vulnerability_long": a_def_l,
                "gap_long": _gap(h_att_l, a_def_l),
                "own_strength_expected": h_att_e,
                "edge_to": home_team.team_key if (h_att_l or 0) > (2.64 - (a_def_l or 1.32)) else away_team.team_key,
            },
            {
                "claim": "away_attack_vs_home_defense",
                "own_strength_long": a_att_l,
                "opp_vulnerability_long": h_def_l,
                "gap_long": _gap(a_att_l, h_def_l),
                "own_strength_expected": a_att_e,
                "edge_to": away_team.team_key if (a_att_l or 0) > (h_def_l or 0) else home_team.team_key,
            },
        ],
        "reading_order": "先 Long 能力差，再 Expected 对位修正；勿直接跳到剧本概率。",
        "limitations": "Expected 仍为疲劳/伤病/对手启发式，非投影阵容校准模型（见 DESIGN_AMENDMENTS_V2.2）。",
    }

def _line_matchup(home_players, away_players) -> Dict[str, Any]:
    lines = ("GK", "DEF", "MID", "FWD")

    def _side(players, line):
        rows = []
        for p in players:
            if p.line != line:
                continue
            rating = p.metrics.get("rating_avg_15m")
            rows.append({
                "player_name": p.player_name,
                "window_mins": p.window_mins,
                "sample_tier": p.sample_tier,
                "load_light_14d": p.load_light_14d,
                "injury": p.current_tm_injury,
                "rating_long": rating.long if rating else None,
                "rating_expected": rating.expected if rating else None,
                "rating_actual": rating.actual if rating else None,
                "rating_updated_long": rating.updated_long if rating else None,
                "confidence": p.confidence,
            })
        rows.sort(key=lambda r: (-(r["window_mins"] or 0), r["player_name"]))
        return rows

    return {
        line: {
            "home": _side(home_players, line),
            "away": _side(away_players, line),
        }
        for line in lines
    }


def _correction_board(home_players, away_players, limit: int = 12) -> List[Dict[str, Any]]:
    rows = []
    for p in home_players + away_players:
        rating = p.metrics.get("rating_avg_15m")
        if not rating or rating.long is None or rating.updated_long is None:
            continue
        delta = round(rating.updated_long - rating.long, 4)
        if abs(delta) < 0.01:
            continue
        rows.append({
            "player_name": p.player_name,
            "team_key": p.team_key,
            "line": p.line,
            "metric": "rating_avg_15m",
            "long": rating.long,
            "updated_long": rating.updated_long,
            "delta": delta,
            "actual": rating.actual,
            "expected": rating.expected,
        })
    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return rows[:limit]


def assemble_brief(
    phase: str,
    home_key: str,
    away_key: str,
    home_players,
    away_players,
    extras: Optional[Dict[str, Any]] = None,
    *,
    clear_manual_veto_for_offline: bool = False,
    home_priority_names: Optional[List[str]] = None,
    away_priority_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    home_team = build_team_card(home_key)
    away_team = build_team_card(away_key)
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

    # Live: exact HT XI. Post: all observed FT participants on this roster (no hard 14 cap).
    if phase == "live":
        match_n = len(home_priority_names) if home_priority_names else 11
        away_n = len(away_priority_names) if away_priority_names else 11
    elif phase == "post":
        match_n = len(home_priority_names) if home_priority_names else 14
        away_n = len(away_priority_names) if away_priority_names else 14
    else:
        match_n = away_n = 11
    if home_priority_names:
        home_top = select_match_players(home_players, home_priority_names, n=match_n)
    else:
        home_top = _top_players(home_players, 11)
    if away_priority_names:
        away_top = select_match_players(away_players, away_priority_names, n=away_n)
    else:
        away_top = _top_players(away_players, 11)
    insights = collect_brief_insights(home_top, away_top, home_team, away_team, phase=phase, limit=12)
    cross = build_crosscheck(home_team, away_team, home_top, away_top)

    radars_players = {}
    for c in home_top + away_top:
        states = ["long", "expected"]
        has_observation = any(mv.actual is not None for mv in c.metrics.values())
        # Never emit Actual/UpdatedLong radar overlays without an observed Actual
        # (empty axes would false-green as “present” while conveying nothing).
        if phase in ("live", "post") and has_observation:
            states.append("actual")
        if phase == "post" and has_observation:
            states.append("updated_long")
        radars_players[f"{c.team_key}:{c.player_name}"] = overlay_player_radar(c, states)

    appendix = dict(extras or {})
    appendix.setdefault("role", "锦上添花附录，非能力主轴")
    appendix.setdefault("sim_and_scripts_policy", "Dixon-Coles / MC / 换人剧本仅附录，不得压过四态能力解读")
    appendix.setdefault("design_amendments", "docs/DESIGN_AMENDMENTS_V2.2.md")

    # Production default is unchecked. Offline fixture acceptance must opt in explicitly.
    if clear_manual_veto_for_offline:
        appendix["offline_fixture_acceptance"] = True
        veto_checklist = _veto_items(
            status="cleared",
            reviewer="offline_acceptance_bot",
            note="Offline fixture replay only; production must re-clear by a human.",
        )
        for item in veto_checklist:
            item["timestamp_utc"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    else:
        appendix["offline_fixture_acceptance"] = False
        veto_checklist = _veto_items("unchecked")

    veto_block = {
        "policy": "严禁入模；未 cleared 不得 APPROVED；vetoed 直接 FAIL",
        "checklist": veto_checklist,
    }

    brief: Dict[str, Any] = {
        "phase": phase,
        "fixture": f"{home_key} vs {away_key}",
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "narrative_order": NARRATIVE_ORDER,
        "sections": {
            "1_provenance": _provenance(home_key, away_key, home_team, away_team),
            "2_ability_gap": _ability_gap(home_team, away_team),
            "3_line_matchup": _line_matchup(home_top, away_top),
            "4_radar_wall": {
                "teams": {
                    home_key: team_radar(home_team, "long"),
                    away_key: team_radar(away_team, "long"),
                    f"{home_key}_expected": team_radar(home_team, "expected"),
                    f"{away_key}_expected": team_radar(away_team, "expected"),
                },
                "players": radars_players,
            },
            "5_insights": insights,
            "6_crosscheck": cross,
            "8_manual_veto": veto_block,
        },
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
        "appendix": appendix,
        "manual_gate_reminder": "第10项人工一票否决闸门（更衣室/合同/主帅信任等）严禁入模，须线下核验。",
        "manual_veto": veto_block,
        "manual_veto_checklist": veto_checklist,
    }
    if phase == "post":
        board = _correction_board(home_top, away_top)
        brief["sections"]["5b_updated_long_board"] = board
        brief["updated_long_board"] = board

    brief["validation"] = validate_brief(brief, phase=phase)
    return brief


def write_brief(brief: Dict[str, Any], home_key: str, away_key: str, phase: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = OUT_BRIEFS / f"{phase}_{home_key}_vs_{away_key}_{stamp}.json"
    path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    # Coach-facing surface: SVG radar wall + MetricCard tables (JSON alone is not deliverable).
    from src.briefing.render import write_coach_artifacts

    artifacts = write_coach_artifacts(brief, home_key, away_key, phase)
    brief["coach_artifacts"] = artifacts
    return path
