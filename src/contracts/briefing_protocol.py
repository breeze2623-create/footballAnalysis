"""Immutable L1_ADDITIVE contracts for Pre-Match Broadcast Desk & Post-Match Prediction Scorecard.

Architectural invariants:
  - Strictly neutral contracts layer (zero upward dependencies, zero CJK UI prose).
  - Verified external/media intel carries `model_injected=False` invariant (never enters scoring).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple


BRIEFING_PROTOCOL_VERSION = "1.0.0"


class IntelCategory(str, Enum):
    INJURY_CONFIRMED = "INJURY_CONFIRMED"
    LINEUP_SIGNAL = "LINEUP_SIGNAL"
    DRESSING_ROOM = "DRESSING_ROOM"
    TRANSFER_CONTRACT = "TRANSFER_CONTRACT"
    TACTICAL_LEAK = "TACTICAL_LEAK"
    OTHER = "OTHER"


class IntelConfidence(str, Enum):
    CONFIRMED = "CONFIRMED"
    CREDIBLE = "CREDIBLE"


class WatchlistScope(str, Enum):
    TEAM = "TEAM"
    PLAYER = "PLAYER"


class ThresholdComparator(str, Enum):
    GE = "GE"
    LE = "LE"
    BETWEEN = "BETWEEN"


class VerdictStatus(str, Enum):
    HIT = "HIT"
    PARTIAL = "PARTIAL"
    MISS = "MISS"
    UNAVAILABLE = "UNAVAILABLE"


class ErrorCauseCode(str, Enum):
    LINEUP_ROTATION_MISS = "LINEUP_ROTATION_MISS"
    TACTICAL_MODIFIER_BIAS = "TACTICAL_MODIFIER_BIAS"
    PLAYER_EXECUTION_SWING = "PLAYER_EXECUTION_SWING"
    FINISHING_GK_VARIANCE = "FINISHING_GK_VARIANCE"
    SCHEDULE_CONTEXT_SHIFT = "SCHEDULE_CONTEXT_SHIFT"


@dataclass(frozen=True)
class VerifiedIntelNote:
    """Verified external/media note shown on broadcast desk ONLY (strictly excluded from model scoring)."""

    summary: str
    source: str = "VERIFIED_PRESS"
    category: str = IntelCategory.OTHER.value
    confidence: str = IntelConfidence.CREDIBLE.value
    verified_utc: Optional[str] = None
    affected_player_ids: Tuple[int, ...] = ()
    impact_direction: str = "NEUTRAL"  # OUR_ATT_UP | OUR_DEF_RISK | OPP_ROTATION | OPP_MORALE_RISK | HIGH_INTENSITY_OPENING | NEUTRAL
    affected_metrics: Tuple[str, ...] = ()
    model_injected: bool = False  # Hard Gate-10 invariant: NEVER injected into model math

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": str(self.summary),
            "source": str(self.source),
            "category": str(self.category),
            "confidence": str(self.confidence),
            "verified_utc": self.verified_utc,
            "affected_player_ids": [int(x) for x in self.affected_player_ids],
            "impact_direction": str(self.impact_direction),
            "affected_metrics": list(self.affected_metrics),
            "model_injected": False,
        }


@dataclass(frozen=True)
class WatchlistMetricSpec:
    """Quantified pre-match watch target evaluated deterministically after full-time."""

    metric_id: str
    scope: str  # TEAM | PLAYER
    target_name: str
    metric_key: str
    comparator: str  # GE | LE | BETWEEN
    threshold_low: Optional[float] = None
    threshold_high: Optional[float] = None
    unit: str = ""
    rationale_code: str = ""
    measurement_mode: str = "direct"  # direct | proxy
    player_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "scope": self.scope,
            "target_name": self.target_name,
            "metric_key": self.metric_key,
            "comparator": self.comparator,
            "threshold_low": round(float(self.threshold_low), 3) if self.threshold_low is not None else None,
            "threshold_high": round(float(self.threshold_high), 3) if self.threshold_high is not None else None,
            "unit": self.unit,
            "rationale_code": self.rationale_code,
            "measurement_mode": self.measurement_mode,
            "player_id": int(self.player_id) if self.player_id is not None else None,
        }


@dataclass(frozen=True)
class PreMatchPredictionLedger:
    """Frozen pre-match prediction record audited item-by-item after the match."""

    protocol_version: str = BRIEFING_PROTOCOL_VERSION
    match_id: Optional[int] = None
    opponent_id: Optional[int] = None
    opponent_name: str = ""
    competition: str = ""
    kickoff_utc: Optional[str] = None
    is_home: bool = True
    rotation_propensity: float = 0.0
    strategic_posture: str = "FULL_STRENGTH"
    our_formation: str = ""
    opp_formation: str = ""
    clash_code: str = "BALANCED_TACTICAL_CLASH"
    projected_xi_ids: Tuple[int, ...] = ()
    projected_xi_names: Tuple[str, ...] = ()
    full_strength_xi_ids: Tuple[int, ...] = ()
    full_strength_xi_names: Tuple[str, ...] = ()
    expected_npxg_for: float = 0.0
    expected_npxg_against: float = 0.0
    win_prob: float = 0.0
    draw_prob: float = 0.0
    loss_prob: float = 0.0
    favorite_outcome: str = "D"
    top_attack_pattern_id: str = ""
    top_defense_risk_pattern_id: str = ""
    overall_net_ev: float = 0.0
    watchlist: Tuple[WatchlistMetricSpec, ...] = ()
    verified_intel: Tuple[VerifiedIntelNote, ...] = ()
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "match_id": int(self.match_id) if self.match_id is not None else None,
            "opponent_id": int(self.opponent_id) if self.opponent_id is not None else None,
            "opponent_name": self.opponent_name,
            "competition": self.competition,
            "kickoff_utc": self.kickoff_utc,
            "is_home": bool(self.is_home),
            "rotation_propensity": round(float(self.rotation_propensity), 3),
            "strategic_posture": self.strategic_posture,
            "our_formation": self.our_formation,
            "opp_formation": self.opp_formation,
            "clash_code": self.clash_code,
            "projected_xi_ids": [int(x) for x in self.projected_xi_ids],
            "projected_xi_names": list(self.projected_xi_names),
            "full_strength_xi_ids": [int(x) for x in self.full_strength_xi_ids],
            "full_strength_xi_names": list(self.full_strength_xi_names),
            "expected_npxg_for": round(float(self.expected_npxg_for), 3),
            "expected_npxg_against": round(float(self.expected_npxg_against), 3),
            "win_prob": round(float(self.win_prob), 4),
            "draw_prob": round(float(self.draw_prob), 4),
            "loss_prob": round(float(self.loss_prob), 4),
            "favorite_outcome": self.favorite_outcome,
            "top_attack_pattern_id": self.top_attack_pattern_id,
            "top_defense_risk_pattern_id": self.top_defense_risk_pattern_id,
            "overall_net_ev": round(float(self.overall_net_ev), 4),
            "watchlist": [w.to_dict() for w in self.watchlist],
            "verified_intel": [n.to_dict() for n in self.verified_intel],
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class ScorecardDimensionResult:
    """Single audited dimension in the 6-dimension post-match prediction scorecard."""

    dimension_key: str
    status: str = VerdictStatus.UNAVAILABLE.value
    score_pct: Optional[float] = None
    predicted_summary_code: str = ""
    actual_summary_code: str = ""
    primary_cause_code: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension_key": self.dimension_key,
            "status": self.status,
            "score_pct": round(float(self.score_pct), 1) if self.score_pct is not None else None,
            "predicted_summary_code": self.predicted_summary_code,
            "actual_summary_code": self.actual_summary_code,
            "primary_cause_code": self.primary_cause_code,
            "details": dict(self.details),
        }
