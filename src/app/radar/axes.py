from __future__ import annotations

import math
from typing import Any, Dict, List

from src.common.math_utils import clamp as _clamp

# MECE 7-Axis Tactical & Match Radar Definition
MATCH_RADAR_AXES: List[Dict[str, Any]] = [
    {
        "key": "open_play_xg_for",
        "label_zh": "运动战进攻",
        "label_en": "Open-Play xG",
        "unit": "xG/场",
        "low": 0.0,
        "high": 2.4,
        "higher_is_better": True,
        "fmt": "{:.2f}",
    },
    {
        "key": "set_play_xg_diff",
        "label_zh": "定位球净威",
        "label_en": "Set-Play Diff",
        "unit": "xG差",
        "low": -0.6,
        "high": 0.6,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
    {
        "key": "finishing_edge",
        "label_zh": "纯射术质量",
        "label_en": "xGOT - xG",
        "unit": "xGOT-xG",
        "low": -1.5,
        "high": 1.5,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
    {
        "key": "half_pitch_tilt",
        "label_zh": "阵地控制",
        "label_en": "Half-Pitch Tilt",
        "unit": "占比",
        "low": 0.25,
        "high": 0.75,
        "higher_is_better": True,
        "fmt": "{:.1%}",
    },
    {
        "key": "proxy_ppda",
        "label_zh": "高位压迫",
        "label_en": "Press (inv PPDA)",
        "unit": "PPDA(低优)",
        "low": 4.0,
        "high": 18.0,
        "higher_is_better": False,
        "fmt": "{:.2f}",
    },
    {
        "key": "npxg_against",
        "label_zh": "防线抑制",
        "label_en": "Def (inv NPxGA)",
        "unit": "NPxGA(低优)",
        "low": 0.0,
        "high": 2.4,
        "higher_is_better": False,
        "fmt": "{:.2f}",
    },
    {
        "key": "gk_goals_prevented",
        "label_zh": "门将兜底",
        "label_en": "GK Prevented",
        "unit": "球",
        "low": -1.0,
        "high": 1.0,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
]

FIVE_CHANNEL_AXES: List[Dict[str, str]] = [
    {"key": "Left_Wing", "label_zh": "左路边线", "label_en": "Left Wing"},
    {"key": "Left_HalfSpace", "label_zh": "左肋部", "label_en": "Left Half-Space"},
    {"key": "Center", "label_zh": "中路腹地", "label_en": "Center"},
    {"key": "Right_HalfSpace", "label_zh": "右肋部", "label_en": "Right Half-Space"},
    {"key": "Right_Wing", "label_zh": "右路边线", "label_en": "Right Wing"},
]

OUTFIELD_PLAYER_AXES: List[Dict[str, Any]] = [
    {"key": "finishing", "label_zh": "终结效率", "label_en": "Finishing"},
    {"key": "creation", "label_zh": "机会创造", "label_en": "Creation"},
    {"key": "progression", "label_zh": "传导推进", "label_en": "Progression"},
    {"key": "off_duel", "label_zh": "进攻对抗", "label_en": "Off. Duels"},
    {"key": "def_duel", "label_zh": "防守对抗", "label_en": "Def. Duels"},
    {"key": "aerial_pivot", "label_zh": "空中支点", "label_en": "Aerial/Pivot"},
    {"key": "physical", "label_zh": "体能强度", "label_en": "Physical"},
    {"key": "health", "label_zh": "健康出勤", "label_en": "Availability"},
    {"key": "stability_impact", "label_zh": "稳定影响", "label_en": "Stability"},
]

GK_PLAYER_AXES: List[Dict[str, Any]] = [
    {"key": "gk_shot_stopping", "label_zh": "扑救兜底", "label_en": "Goals Prevented"},
    {"key": "pass_accuracy", "label_zh": "出球精度", "label_en": "Pass Acc"},
    {"key": "progression", "label_zh": "推进长传", "label_en": "Progression"},
    {"key": "health", "label_zh": "健康出勤", "label_en": "Availability"},
    {"key": "rating", "label_zh": "综合评分", "label_en": "Rating"},
    {"key": "stability", "label_zh": "发挥稳定", "label_en": "Consistency"},
]


def normalize_axis(val: float, low: float, high: float, higher_is_better: bool = True) -> float:
    if math.isclose(high, low):
        return 50.0
    ratio = (float(val) - low) / (high - low)
    if not higher_is_better:
        ratio = 1.0 - ratio
    return round(_clamp(ratio * 100.0, 0.0, 100.0), 1)


def normalize_match_vector(raw: Dict[str, float]) -> List[float]:
    return [
        normalize_axis(raw.get(ax["key"], 0.0), ax["low"], ax["high"], ax["higher_is_better"])
        for ax in MATCH_RADAR_AXES
    ]
