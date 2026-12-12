"""Immutable L1_ADDITIVE contracts for universal football tactical patterns & Net EV analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple


CHANNELS_5: Tuple[str, ...] = (
    "Left_Wing",
    "Left_HalfSpace",
    "Center",
    "Right_HalfSpace",
    "Right_Wing",
)
ZONES_4: Tuple[str, ...] = ("Build", "Mid", "Final3rd", "Box")

TACTICAL_PATTERN_PROTOCOL_VERSION = "1.0.0"


class MeasurementMode(str, Enum):
    DIRECT = "direct"
    PROXY = "proxy"
    UNAVAILABLE = "unavailable"


class PatternSide(str, Enum):
    ATTACK = "attack"
    DEFENSE = "defense"


class RecommendationCode(str, Enum):
    PRIMARY = "PRIMARY"
    CAUTIOUS = "CAUTIOUS"
    AVOID = "AVOID"


class VarianceAttributionCode(str, Enum):
    OPPONENT_COUNTERED = "OPPONENT_COUNTERED"
    EXECUTION_OR_FATIGUE_DROP = "EXECUTION_OR_FATIGUE_DROP"
    RANDOM_VARIANCE = "RANDOM_VARIANCE"


class ScoreStateBucket(str, Enum):
    LEVEL = "LEVEL"
    LEAD_1_2 = "LEAD_1_2"
    TRAIL_1_2 = "TRAIL_1_2"
    LEAD_2_PLUS = "LEAD_2_PLUS"
    TRAIL_2_PLUS = "TRAIL_2_PLUS"


def bucket_effective_goal_diff(goal_diff: int) -> ScoreStateBucket:
    """Collapse effective goal difference into risk-consistent tactical buckets."""
    if goal_diff == 0:
        return ScoreStateBucket.LEVEL
    if 1 <= goal_diff <= 2:
        return ScoreStateBucket.LEAD_1_2
    if goal_diff > 2:
        return ScoreStateBucket.LEAD_2_PLUS
    if -2 <= goal_diff <= -1:
        return ScoreStateBucket.TRAIL_1_2
    return ScoreStateBucket.TRAIL_2_PLUS


def confidence_label_from_n(sample_n: int) -> str:
    if sample_n >= 12:
        return "HIGH"
    if sample_n >= 5:
        return "MEDIUM"
    if sample_n >= 1:
        return "LOW"
    return "NONE"


@dataclass(frozen=True)
class TacticalContextSlice:
    """Shared match context slice used by both offensive and defensive pattern engines."""

    competition_format: str = "LEAGUE_SINGLE"  # LEAGUE_SINGLE | KNOCKOUT_TWO_LEG | CUP_SINGLE
    effective_goal_diff: int = 0
    score_bucket: str = ScoreStateBucket.LEVEL.value
    phase_label: str = "OPENING"  # OPENING | CONTESTED | FATIGUE_CRITICAL | CLOSING | SUB_SHIFT
    start_min: float = 0.0
    end_min: float = 90.0
    man_diff: int = 0
    is_home: bool = True
    opponent_style_code: str = "UNKNOWN"
    opp_formation_family: str = "UNKNOWN"
    weather_tag: str = "NORMAL"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "competition_format": self.competition_format,
            "effective_goal_diff": int(self.effective_goal_diff),
            "score_bucket": self.score_bucket,
            "phase_label": self.phase_label,
            "start_min": round(float(self.start_min), 1),
            "end_min": round(float(self.end_min), 1),
            "man_diff": int(self.man_diff),
            "is_home": bool(self.is_home),
            "opponent_style_code": self.opponent_style_code,
            "opp_formation_family": self.opp_formation_family,
            "weather_tag": self.weather_tag,
        }


@dataclass(frozen=True)
class PatternRoleSlot:
    """Pure-engine role binding slot (IDs & geometry only; names resolved in app layer)."""

    role_key: str
    role_label: str
    is_rest_role: bool = False
    player_id: int | None = None
    slot_code: str = ""
    pos_x: float = 0.0
    pos_y: float = 0.0
    contribution_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role_key": self.role_key,
            "role_label": self.role_label,
            "is_rest_role": bool(self.is_rest_role),
            "player_id": int(self.player_id) if self.player_id is not None else None,
            "slot_code": self.slot_code,
            "pos_x": round(float(self.pos_x), 3),
            "pos_y": round(float(self.pos_y), 3),
            "contribution_score": round(float(self.contribution_score), 3),
        }


@dataclass(frozen=True)
class PatternNetEV:
    """Net expected value for a single pattern (symmetric coupling between attack & defense)."""

    expected_gain: float
    expected_risk: float
    net_ev: float
    weight: float
    recommendation: str = RecommendationCode.CAUTIOUS.value
    rest_coupling_code: str = ""
    rest_coupling_risk: float = 0.0
    measurement_mode: str = MeasurementMode.PROXY.value

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expected_gain": round(float(self.expected_gain), 4),
            "expected_risk": round(float(self.expected_risk), 4),
            "net_ev": round(float(self.net_ev), 4),
            "weight": round(float(self.weight), 4),
            "recommendation": self.recommendation,
            "rest_coupling_code": self.rest_coupling_code,
            "rest_coupling_risk": round(float(self.rest_coupling_risk), 4),
            "measurement_mode": self.measurement_mode,
        }


@dataclass(frozen=True)
class TacticalPatternRecord:
    """One consolidated offensive or defensive tactical pattern (3-5 per side)."""

    pattern_id: str
    side: str  # attack | defense
    scenario_key: str
    label_zh: str
    sub_phase: str
    trigger_codes: Tuple[str, ...] = ()
    spatial_chain: Tuple[str, ...] = ()  # e.g. ("Build:Center", "Mid:Left_HalfSpace", "Box:Left_HalfSpace")
    covered_scenarios: Tuple[str, ...] = ()
    frequency_rate: float = 0.0
    frequency_share: float = 0.0
    sample_n: int = 0
    confidence_tier: str = "NONE"
    measurement_mode: str = MeasurementMode.PROXY.value
    roles: Tuple[PatternRoleSlot, ...] = ()
    metrics: Dict[str, Any] = field(default_factory=dict)
    metric_modes: Dict[str, str] = field(default_factory=dict)
    net_ev: PatternNetEV | None = None
    data_sources: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "side": self.side,
            "scenario_key": self.scenario_key,
            "label_zh": self.label_zh,
            "sub_phase": self.sub_phase,
            "trigger_codes": list(self.trigger_codes),
            "spatial_chain": list(self.spatial_chain),
            "covered_scenarios": list(self.covered_scenarios),
            "frequency_rate": round(float(self.frequency_rate), 4),
            "frequency_share": round(float(self.frequency_share), 4),
            "sample_n": int(self.sample_n),
            "confidence_tier": self.confidence_tier,
            "measurement_mode": self.measurement_mode,
            "roles": [r.to_dict() for r in self.roles],
            "metrics": dict(self.metrics),
            "metric_modes": dict(self.metric_modes),
            "net_ev": self.net_ev.to_dict() if self.net_ev is not None else None,
            "data_sources": list(self.data_sources),
        }


@dataclass(frozen=True)
class PatternDualTrackAudit:
    """Post-match dual-track audit comparing process vs result for a pattern."""

    pattern_id: str
    side: str
    label_zh: str
    expected_net_ev: float
    actual_process_value: float
    actual_result_value: float
    process_delta: float
    result_delta: float
    process_hit: bool
    result_hit: bool
    sample_n: int
    attribution_code: str = VarianceAttributionCode.RANDOM_VARIANCE.value
    measurement_mode: str = MeasurementMode.PROXY.value
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "side": self.side,
            "label_zh": self.label_zh,
            "expected_net_ev": round(float(self.expected_net_ev), 4),
            "actual_process_value": round(float(self.actual_process_value), 4),
            "actual_result_value": round(float(self.actual_result_value), 4),
            "process_delta": round(float(self.process_delta), 4),
            "result_delta": round(float(self.result_delta), 4),
            "process_hit": bool(self.process_hit),
            "result_hit": bool(self.result_hit),
            "sample_n": int(self.sample_n),
            "attribution_code": self.attribution_code,
            "measurement_mode": self.measurement_mode,
            "notes": list(self.notes),
        }
