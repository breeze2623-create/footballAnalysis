"""Fixed radar-axis definitions and 0-100 normalization helpers."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from src.core.metric_card import PlayerCard, TeamCard

LINE_AXES: Dict[str, List[Dict[str, Any]]] = {
    # rating_avg_15m is first on every line so Long/Expected/Actual/UpdatedLong share identical vertices.
    "GK": [
        {"key": "rating_avg_15m", "label": "评分", "higher_better": True},
        {"key": "gk_goals_prevented", "label": "GoalsPrevented", "higher_better": True},
        {"key": "def_actions_p90", "label": "出击/防守动作", "higher_better": True},
        {"key": "progression_passes_p90", "label": "传球推进", "higher_better": True},
        {"key": "errors_proxy", "label": "失误控制", "higher_better": True, "derive": "errors_control"},
        {"key": "load_health", "label": "负荷健康", "higher_better": True, "derive": "load_health"},
    ],
    "DEF": [
        {"key": "rating_avg_15m", "label": "评分", "higher_better": True},
        {"key": "aerials_won_p90", "label": "对抗/空中", "higher_better": True},
        {"key": "def_actions_p90", "label": "防守动作", "higher_better": True},
        {"key": "dribbled_past_p90", "label": "被过控制", "higher_better": False},
        {"key": "progression_passes_p90", "label": "推进", "higher_better": True},
        {"key": "errors_proxy", "label": "失误控制", "higher_better": True, "derive": "errors_control"},
    ],
    "MID": [
        {"key": "rating_avg_15m", "label": "评分", "higher_better": True},
        {"key": "chances_created_p90", "label": "创机串联", "higher_better": True},
        {"key": "progression_passes_p90", "label": "推进", "higher_better": True},
        {"key": "def_actions_p90", "label": "防守动作", "higher_better": True},
        {"key": "possession_lost_p90", "label": "丢球控制", "higher_better": False},
        {"key": "stability", "label": "稳定性", "higher_better": True, "derive": "stability"},
    ],
    "FWD": [
        {"key": "rating_avg_15m", "label": "评分", "higher_better": True},
        {"key": "gs_weighted_xg_p90", "label": "终结xG", "higher_better": True},
        {"key": "finishing_xgot_minus_xg", "label": "射术", "higher_better": True},
        {"key": "chances_created_p90", "label": "创机", "higher_better": True},
        {"key": "dribbles_succ_p90", "label": "持球抗压", "higher_better": True},
        {"key": "fouls_drawn_p90", "label": "争顶造犯", "higher_better": True},
    ],
}

TEAM_AXES: List[Dict[str, Any]] = [
    {"key": "bayesian_smoothed_npxg_pm", "label": "创造", "higher_better": True},
    {"key": "finishing_xgot_minus_xg", "label": "射术", "higher_better": True},
    {"key": "bayesian_smoothed_npxga_pm", "label": "防守(低更好)", "higher_better": False},
    {"key": "gk_goals_prevented_total", "label": "门将", "higher_better": True},
    {"key": "avg_proxy_ppda", "label": "压迫(低更好)", "higher_better": False},
    {"key": "avg_half_pitch_tilt", "label": "控制Tilt", "higher_better": True},
]

# League-ish anchors for 0-100 mapping (transparent, deterministic).
ANCHORS: Dict[str, Dict[str, float]] = {
    "rating_avg_15m": {"lo": 6.0, "hi": 8.0},
    "gs_weighted_xg_p90": {"lo": 0.0, "hi": 0.7},
    "gs_weighted_xa_p90": {"lo": 0.0, "hi": 0.4},
    "chances_created_p90": {"lo": 0.0, "hi": 2.5},
    "progression_passes_p90": {"lo": 0.0, "hi": 20.0},
    "dribbles_succ_p90": {"lo": 0.0, "hi": 2.5},
    "possession_lost_p90": {"lo": 0.0, "hi": 3.0},
    "dribbled_past_p90": {"lo": 0.0, "hi": 2.5},
    "def_actions_p90": {"lo": 0.0, "hi": 6.0},
    "aerials_won_p90": {"lo": 0.0, "hi": 3.0},
    "fouls_drawn_p90": {"lo": 0.0, "hi": 2.5},
    "finishing_xgot_minus_xg": {"lo": -2.0, "hi": 2.0},
    "on_off_npxg_diff_p90": {"lo": -1.5, "hi": 1.5},
    "gk_goals_prevented": {"lo": -2.0, "hi": 3.0},
    "bayesian_smoothed_npxg_pm": {"lo": 0.7, "hi": 2.0},
    "bayesian_smoothed_npxga_pm": {"lo": 0.8, "hi": 2.0},
    "gk_goals_prevented_total": {"lo": -2.0, "hi": 4.0},
    "avg_proxy_ppda": {"lo": 3.0, "hi": 12.0},
    "avg_half_pitch_tilt": {"lo": 0.25, "hi": 0.7},
}


def _clamp01(x: float) -> Optional[float]:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
        return None
    return max(0.0, min(1.0, float(x)))


def normalize(value: Optional[float], key: str, higher_better: bool = True) -> Optional[float]:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        return None
    anc = ANCHORS.get(key, {"lo": 0.0, "hi": 1.0})
    lo, hi = anc["lo"], anc["hi"]
    if hi == lo:
        return 50.0
    unit = _clamp01((float(value) - lo) / (hi - lo))
    if unit is None:
        return None
    score = unit
    if not higher_better:
        score = 1.0 - score
    return round(100.0 * score, 1)


def _metric_get(card: PlayerCard, key: str, state: str) -> Optional[float]:
    if key == "load_health":
        mapping = {"GREEN_OK": 85.0, "AMBER_WATCH": 55.0, "RED_HIGH_RISK": 25.0, "UNKNOWN": 50.0}
        return mapping.get(card.load_light_14d, 50.0)
    if key == "stability":
        mv = card.metrics.get("consistency_cv")
        raw = getattr(mv, state) if mv else None
        if raw is None:
            return 55.0
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            return None
        # lower CV better; map 0.03->90, 0.15->30
        unit = _clamp01((0.15 - float(raw)) / 0.12)
        if unit is None:
            return None
        return round(100.0 * unit, 1)
    if key == "errors_proxy":
        # proxy from dribbled_past + possession_lost inverted later via normalize false keys
        dp = card.metrics.get("dribbled_past_p90")
        pl = card.metrics.get("possession_lost_p90")
        a = getattr(dp, state) if dp else None
        b = getattr(pl, state) if pl else None
        vals = []
        for v in (a, b):
            if v is None:
                continue
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                return None
            vals.append(float(v))
        if not vals:
            return None
        return sum(vals)

    mv = card.metrics.get(key)
    if not mv:
        return None
    v = getattr(mv, state)
    if v is None:
        return None
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
        return None
    return float(v)


def player_radar(card: PlayerCard, state: str = "long") -> Dict[str, Any]:
    axes_def = list(LINE_AXES.get(card.line, LINE_AXES["MID"]))
    axes = []
    for ax in axes_def:
        key = ax["key"]
        raw = _metric_get(card, key, state)
        if ax.get("derive") == "load_health":
            # Context signal from workload board — same axis key on every state.
            # On Actual/UpdatedLong keep the Long-window context value (not invented match load).
            if state in ("actual", "updated_long"):
                raw = _metric_get(card, key, "long")
            score = raw
        elif ax.get("derive") == "stability":
            if state in ("actual", "updated_long"):
                raw = _metric_get(card, key, "long")
            score = raw
        elif ax.get("derive") == "errors_control":
            score = normalize(raw, "possession_lost_p90", higher_better=False) if raw is not None else None
        else:
            score = normalize(raw, key if key in ANCHORS else "rating_avg_15m", ax["higher_better"])
        axes.append({
            "key": key,
            "label": ax["label"],
            "raw": raw,
            "score_0_100": score,
            "state": state,
        })
    return {
        "player_name": card.player_name,
        "line": card.line,
        "state": state,
        "axes": axes,
    }


def team_radar(card: TeamCard, state: str = "long") -> Dict[str, Any]:
    axes = []
    for ax in TEAM_AXES:
        mv = card.metrics.get(ax["key"])
        raw = getattr(mv, state) if mv else None
        axes.append({
            "key": ax["key"],
            "label": ax["label"],
            "raw": raw,
            "score_0_100": normalize(raw, ax["key"], ax["higher_better"]),
            "state": state,
        })
    return {"team_key": card.team_key, "team_name": card.team_name, "state": state, "axes": axes}


def overlay_player_radar(card: PlayerCard, states: Optional[List[str]] = None) -> Dict[str, Any]:
    states = states or ["long", "expected", "actual", "updated_long"]
    return {
        "player_name": card.player_name,
        "line": card.line,
        "overlays": {s: player_radar(card, s) for s in states},
    }
