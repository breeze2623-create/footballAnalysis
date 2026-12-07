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

MANUAL_VETO_CHECKLIST = [
    {"id": 1, "item": "更衣室化学反应 / 核心球员心态是否异常"},
    {"id": 2, "item": "合同谈判 / 转会传闻是否影响投入度"},
    {"id": 3, "item": "主帅信任度 / 排兵意图是否与数据画像冲突"},
    {"id": 4, "item": "隐藏伤病体感（队医/边线信息，未入 TM）"},
    {"id": 5, "item": "裁判尺度与红黄牌风险环境"},
    {"id": 6, "item": "天气 / 球场 / 旅行异常（数据未覆盖）"},
    {"id": 7, "item": "杯赛轮换政治与联赛优先级"},
    {"id": 8, "item": "对手针对性变阵（赛前情报 vs 模型假设）"},
    {"id": 9, "item": "点球/定位球专项人员临场变更"},
    {"id": 10, "item": "媒体/球迷舆论压力对年轻球员的额外方差"},
]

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

    return {
        "home_attack_long": _m(home_team, "bayesian_smoothed_npxg_pm"),
        "home_attack_expected": _m(home_team, "bayesian_smoothed_npxg_pm", "expected"),
        "away_defense_long": _m(away_team, "bayesian_smoothed_npxga_pm"),
        "away_attack_long": _m(away_team, "bayesian_smoothed_npxg_pm"),
        "away_attack_expected": _m(away_team, "bayesian_smoothed_npxg_pm", "expected"),
        "home_defense_long": _m(home_team, "bayesian_smoothed_npxga_pm"),
        "home_finishing_long": _m(home_team, "finishing_xgot_minus_xg"),
        "away_finishing_long": _m(away_team, "finishing_xgot_minus_xg"),
        "reading_order": "先 Long 能力差，再 Expected 对位修正；勿直接跳到剧本概率。",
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

    appendix = dict(extras or {})
    appendix.setdefault("role", "锦上添花附录，非能力主轴")
    appendix.setdefault("sim_and_scripts_policy", "Dixon-Coles / MC / 换人剧本仅附录，不得压过四态能力解读")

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
            "8_manual_veto": {
                "policy": "严禁入模；必须线下人工核验后才可覆盖模型结论",
                "checklist": MANUAL_VETO_CHECKLIST,
            },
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
        "manual_veto_checklist": MANUAL_VETO_CHECKLIST,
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
    return path
