"""Match context that is not a MetricCard.

Where chances come from (open play / set pieces / shot channels), rest and
travel, squad depth and the small-sample fringe. Every value is read straight
from ``outputs/<team>_report.json``; a field the report lacks stays ``None``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from src.core.glossary import CHANNEL_ORDER, LINE_ORDER
from src.core.metric_card import build_player_card, load_team_report


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _team_context(team_key: str, report: Dict[str, Any]) -> Dict[str, Any]:
    e1 = (report.get("engine1") or {}).get("team_engine1") or {}
    e2 = report.get("engine2") or {}
    channels_src = e1.get("five_channels") or {}
    channels: Dict[str, Any] = {}
    for ch in CHANNEL_ORDER:
        row = channels_src.get(ch)
        if not isinstance(row, dict):
            continue
        channels[ch] = {
            "npxg_for": _num(row.get("npxg_for")),
            "npxg_against": _num(row.get("npxg_against")),
            "shots_for": row.get("shots_for"),
            "shots_against": row.get("shots_against"),
        }
    core = (report.get("engine1") or {}).get("core_players_by_9dims") or []
    small = (report.get("engine1") or {}).get("small_sample_watch") or []
    return {
        "team_key": team_key,
        "team_name": report.get("team", team_key),
        "source": f"outputs/{team_key}_report.json",
        "matches_total": e1.get("matches_total"),
        "matches_with_xg": e1.get("matches_with_xg"),
        "imputed_cup_matches": e1.get("imputed_cup_matches"),
        "open_play_xg_diff_total": _num(e1.get("open_play_xg_diff_total")),
        "set_play_xg_diff_total": _num(e1.get("set_play_xg_diff_total")),
        "gs_weighted_11v11_npxg_diff": _num(e1.get("gs_weighted_11v11_npxg_diff")),
        "five_channels": channels,
        "as_of_utc": e2.get("as_of_utc"),
        "last_match": e2.get("last_match") or {},
        "upcoming": e2.get("upcoming_schedule") or {},
        "travel_km_last_7d": _num(e2.get("travel_km_last_7d")),
        "prev_match_drain": e2.get("prev_match_drain") or {},
        "workload_board": e2.get("player_14d_workload_board") or [],
        "core_by_line": {
            line: sum(1 for p in core if str(p.get("line")) == line) for line in LINE_ORDER
        },
        "core_n": len(core),
        "small_sample_n": len(small),
    }


def _kickoff(home_ctx: Dict[str, Any], away_ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Only state a kickoff time when both teams' schedules agree on it."""
    hu, au = home_ctx.get("upcoming") or {}, away_ctx.get("upcoming") or {}
    hk, ak = hu.get("next_kickoff_utc"), au.get("next_kickoff_utc")
    if hk and ak and hk == ak and hu.get("next_is_home") is True and au.get("next_is_home") is False:
        return {
            "kickoff_utc": hk,
            "competition": hu.get("next_competition") or au.get("next_competition"),
            "confirmed_by": "both_team_schedules",
        }
    return {
        "kickoff_utc": None,
        "competition": None,
        "confirmed_by": None,
        "reason": "两队赛程中的下一场比赛对不上，不能确认本场开球时间",
    }


def build_team_context(home_key: str, away_key: str, outputs_dir: str = "outputs") -> Dict[str, Any]:
    home = _team_context(home_key, load_team_report(home_key, outputs_dir))
    away = _team_context(away_key, load_team_report(away_key, outputs_dir))
    return {"home": home, "away": away, "kickoff": _kickoff(home, away)}


def build_small_sample_watch(team_key: str, exclude_names: Set[str], outputs_dir: str = "outputs") -> List[Dict[str, Any]]:
    """Long-term rows for players under the core-minutes threshold who are not already carded."""
    report = load_team_report(team_key, outputs_dir)
    rows: List[Dict[str, Any]] = []
    for raw in (report.get("engine1") or {}).get("small_sample_watch") or []:
        if str(raw.get("player_name")) in exclude_names:
            continue
        row = dict(raw)
        row["_sample_tier"] = "small_sample"
        rows.append(build_player_card(team_key, row, report).to_dict())
    rows.sort(key=lambda r: (-(r.get("window_mins") or 0), r.get("player_name") or ""))
    return rows
