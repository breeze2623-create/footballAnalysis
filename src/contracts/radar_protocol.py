from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Mapping, Tuple

from src.contracts.engine_protocol import freeze_payload, unfreeze_payload

RADAR_PROTOCOL_VERSION = "6.0.0"

# Pure ASCII single-match player radar axis contracts (localized labels live strictly in src/app/rendering/theme.py)
SINGLE_MATCH_OUTFIELD_AXES: Tuple[str, ...] = (
    "finishing",
    "creation",
    "progression",
    "off_duel",
    "def_duel",
    "aerial_pivot",
    "physical",
    "ball_security",
)

SINGLE_MATCH_GK_AXES: Tuple[str, ...] = (
    "gk_shot_stopping",
    "gk_sweeping_claims",
    "pass_accuracy",
    "progression",
    "ball_security",
)

# 7 fine-grained tactical outfield role profiles (strictly additive over 6-tier physiological roles)
FINE_TACTICAL_ROLES: Tuple[str, ...] = (
    "CB",
    "FB_4BACK",
    "WB_3BACK",
    "DM_ANCHOR",
    "CM_B2B",
    "AM_W",
    "ST",
)

# Primary core-duty weights (sum = 1.0) & cross-role extension weights (sum = 1.0) per fine tactical role
ROLE_PRIMARY_WEIGHTS: Mapping[str, Mapping[str, float]] = freeze_payload({
    "CB": {"def_duel": 0.36, "aerial_pivot": 0.22, "ball_security": 0.24, "progression": 0.18},
    "FB_4BACK": {"def_duel": 0.30, "ball_security": 0.20, "physical": 0.20, "progression": 0.16, "creation": 0.14},
    "WB_3BACK": {"physical": 0.24, "def_duel": 0.22, "creation": 0.22, "off_duel": 0.16, "ball_security": 0.16},
    "DM_ANCHOR": {"ball_security": 0.28, "def_duel": 0.28, "progression": 0.24, "physical": 0.20},
    "CM_B2B": {"physical": 0.24, "progression": 0.22, "creation": 0.20, "def_duel": 0.18, "ball_security": 0.16},
    "AM_W": {"creation": 0.28, "finishing": 0.24, "off_duel": 0.20, "physical": 0.16, "progression": 0.12},
    "ST": {"finishing": 0.40, "off_duel": 0.18, "creation": 0.16, "physical": 0.14, "aerial_pivot": 0.12},
    "GK": {"gk_shot_stopping": 0.42, "gk_sweeping_claims": 0.22, "pass_accuracy": 0.16, "ball_security": 0.20},
})

ROLE_CROSS_WEIGHTS: Mapping[str, Mapping[str, float]] = freeze_payload({
    "CB": {"finishing": 0.25, "creation": 0.25, "off_duel": 0.20, "physical": 0.30},
    "FB_4BACK": {"finishing": 0.45, "off_duel": 0.35, "aerial_pivot": 0.20},
    "WB_3BACK": {"finishing": 0.45, "progression": 0.35, "aerial_pivot": 0.20},
    "DM_ANCHOR": {"finishing": 0.35, "creation": 0.40, "off_duel": 0.15, "aerial_pivot": 0.10},
    "CM_B2B": {"finishing": 0.50, "off_duel": 0.30, "aerial_pivot": 0.20},
    "AM_W": {"def_duel": 0.45, "ball_security": 0.35, "aerial_pivot": 0.20},
    "ST": {"def_duel": 0.45, "ball_security": 0.35, "progression": 0.20},
    "GK": {"progression": 1.00},
})

# Lockdown simplex target weights when protecting a lead (w_lead2+, late +1, or man-down)
LOCKDOWN_OUTFIELD_WEIGHTS: Mapping[str, float] = freeze_payload({
    "def_duel": 0.34,
    "ball_security": 0.32,
    "physical": 0.18,
    "aerial_pivot": 0.10,
    "progression": 0.06,
})

# Semantic divergence codes (pure ASCII; localized in app theme.py)
DIVERGENCE_CODES: Tuple[str, ...] = (
    "PRIMARY_SOLID_MATCH",
    "PRIMARY_OVERPERFORM",
    "PRIMARY_UNDERPERFORM",
    "CROSS_ROLE_BOOST_PRIMARY_SLIP",
    "CROSS_ROLE_BOOST_PRIMARY_SOLID",
    "CONTEXT_CONSERVED_ON_PLAN",
    "UNRATED_CAMEO",
)


@dataclass(frozen=True)
class PlayerRadarExpectationPayload:
    """Immutable single-match player multi-dimensional radar contract (season vs context-expected vs actual)."""

    player_id: int
    player_name: str
    fine_role: str
    is_gk: bool
    axes: Tuple[str, ...]
    season_baseline_scores: Mapping[str, float]
    context_expected_scores: Mapping[str, float]
    actual_scores: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    delta_scores: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    primary_role_delta: float = 0.0
    cross_role_delta: float = 0.0
    role_divergence_code: str = "PRIMARY_SOLID_MATCH"
    baseline_maturity_tier: str = "CORE_ESTABLISHED"
    sample_reliability: str = "HIGH"
    effort_channel: str = "EVENT_LOCOMOTOR_PROXY"
    matched_subfeatures: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        for attr in (
            "season_baseline_scores",
            "context_expected_scores",
            "actual_scores",
            "delta_scores",
            "matched_subfeatures",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                object.__setattr__(self, attr, freeze_payload(dict(val or {})))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_version": RADAR_PROTOCOL_VERSION,
            "player_id": int(self.player_id),
            "player_name": self.player_name,
            "fine_role": self.fine_role,
            "is_gk": bool(self.is_gk),
            "axes": list(self.axes),
            "season_baseline_scores": unfreeze_payload(self.season_baseline_scores),
            "context_expected_scores": unfreeze_payload(self.context_expected_scores),
            "actual_scores": unfreeze_payload(self.actual_scores),
            "delta_scores": unfreeze_payload(self.delta_scores),
            "primary_role_delta": round(float(self.primary_role_delta), 2),
            "cross_role_delta": round(float(self.cross_role_delta), 2),
            "role_divergence_code": self.role_divergence_code,
            "baseline_maturity_tier": self.baseline_maturity_tier,
            "sample_reliability": self.sample_reliability,
            "effort_channel": self.effort_channel,
            "matched_subfeatures": unfreeze_payload(self.matched_subfeatures),
        }
