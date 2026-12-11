from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple


ENGINE_PROTOCOL_VERSION = "3.2.0"


class EngineStage(str, Enum):
    """Strict 3-Pass Acyclic DAG stages enforced by EngineCoordinator."""

    PASS_0_PRIOR = "PASS_0_PRIOR"
    PASS_1_TACTICAL = "PASS_1_TACTICAL"
    PASS_2_PROJECTION = "PASS_2_PROJECTION"


class FactorDomain(str, Enum):
    """Neutral semantic domains for orthogonal engine factor contributions."""

    TALENT = "talent"
    SCHEDULE = "schedule"
    PHYSICAL = "physical"
    TACTICAL = "tactical"
    COACH = "coach"
    ENVIRONMENT = "environment"
    GOALKEEPER = "goalkeeper"


class ConfidenceTier(str, Enum):
    """Sample-size confidence grades shared across engines."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNAVAILABLE = "UNAVAILABLE"


def freeze_payload(obj: Any) -> Any:
    """Recursively convert mutable dict/list/set structures into read-only views."""
    if isinstance(obj, MappingProxyType):
        return obj
    if isinstance(obj, dict):
        return MappingProxyType({k: freeze_payload(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(freeze_payload(v) for v in obj)
    if isinstance(obj, set):
        return frozenset(freeze_payload(v) for v in obj)
    return obj


def unfreeze_payload(obj: Any) -> Any:
    """Convert frozen MappingProxyType / tuple / frozenset structures back into plain JSON-serializable copies."""
    if isinstance(obj, (dict, MappingProxyType)):
        return {k: unfreeze_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [unfreeze_payload(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(unfreeze_payload(v) for v in obj)
    return obj


@dataclass(frozen=True)
class EngineManifest:
    """Self-describing engine registration metadata for topological execution & auto-discovery."""

    engine_id: str
    version: str
    stage: EngineStage
    provides: FrozenSet[str] = field(default_factory=frozenset)
    requires: FrozenSet[str] = field(default_factory=frozenset)
    exported_modifiers: FrozenSet[str] = field(default_factory=frozenset)
    param_space_version: str = "1.0.0"
    active_param_pack_hash: str = ""
    output_contract_version: str = "3.2.0"
    strategy_id: str = "default"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "version": self.version,
            "stage": self.stage.value,
            "provides": sorted(self.provides),
            "requires": sorted(self.requires),
            "exported_modifiers": sorted(self.exported_modifiers),
            "param_space_version": self.param_space_version,
            "active_param_pack_hash": self.active_param_pack_hash,
            "output_contract_version": self.output_contract_version,
            "strategy_id": self.strategy_id,
        }


@dataclass(frozen=True)
class FactorContribution:
    """Standardized orthogonal modifier/signal published by any engine onto the factor bus."""

    engine_id: str
    factor_code: str
    domain: FactorDomain
    target_metric: str
    value: float
    mode: str = "multiplier"  # "multiplier" | "delta" | "propensity" | "signal"
    confidence: ConfidenceTier = ConfidenceTier.MEDIUM
    sample_n: int = 0
    unit: str = "ratio"
    higher_is_better: bool = True
    evidence: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, MappingProxyType):
            object.__setattr__(self, "evidence", freeze_payload(dict(self.evidence or {})))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "factor_code": self.factor_code,
            "domain": self.domain.value,
            "target_metric": self.target_metric,
            "value": round(float(self.value), 4),
            "mode": self.mode,
            "confidence": self.confidence.value,
            "sample_n": int(self.sample_n),
            "unit": self.unit,
            "higher_is_better": bool(self.higher_is_better),
            "evidence": unfreeze_payload(self.evidence),
        }


@dataclass(frozen=True)
class TacticalOverrides:
    """Optional counterfactual overrides for Pass 1/2 What-If tactical/rotation simulation."""

    formation: Optional[str] = None
    rest_players: Tuple[str, ...] = ()
    intensity_override: Optional[float] = None
    label_code: str = "CUSTOM_WHAT_IF"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formation": self.formation,
            "rest_players": list(self.rest_players),
            "intensity_override": self.intensity_override,
            "label_code": self.label_code,
        }


@dataclass(frozen=True)
class EngineRequest:
    """Declarative request submitted by Application Layer to QuantEngineFacade."""

    team_key: str
    scenario: str = "full_suite"  # "full_suite" | "pre_match" | "post_match" | "backtest"
    opponent_id: Optional[int] = None
    opponent_name: Optional[str] = None
    is_home: Optional[bool] = None
    match_id: Optional[int] = None
    competition_id: Optional[int] = None
    competition_name: Optional[str] = None
    target_kickoff_utc: Optional[datetime] = None
    ref_utc: Optional[datetime] = None
    cutoff_utc: Optional[datetime] = None
    include_backtest: bool = False
    tactical_overrides: Optional[TacticalOverrides] = None
    require_online_corpus: bool = False
    param_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None


@dataclass(frozen=True)
class EngineRunSnapshot:
    """
    Immutable in-memory domain snapshot returned by QuantEngineFacade.
    Distinct from disk-persisted PreMatchForecastSnapshot archives.
    Strictly contains pure domain numbers, semantic codes, manifests, capabilities, and evidence.
    """

    protocol_version: str
    team_key: str
    scenario: str
    as_of_utc: str
    cutoff_utc: Optional[str]
    engine_version_fingerprint: str
    engine_manifests: Mapping[str, Mapping[str, Any]]
    capabilities: FrozenSet[str]
    factor_ledger: Tuple[FactorContribution, ...]
    engine1: Mapping[str, Any]
    engine2: Mapping[str, Any]
    engine2_ml: Mapping[str, Any]
    physical_audit: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    engine3_tactical: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    match_simulation: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    what_if_scenarios: Tuple[Mapping[str, Any], ...] = ()
    param_lineage: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.param_lineage, MappingProxyType):
            object.__setattr__(self, "param_lineage", freeze_payload(dict(self.param_lineage or {})))

    def has_capability(self, cap: str) -> bool:
        return cap in self.capabilities

    def to_mutable_dict(self) -> Dict[str, Any]:
        """Return a defensive deep copy suitable for JSON export or app-layer ViewModel derivation."""
        return {
            "protocol_version": self.protocol_version,
            "team_key": self.team_key,
            "scenario": self.scenario,
            "as_of_utc": self.as_of_utc,
            "cutoff_utc": self.cutoff_utc,
            "engine_version_fingerprint": self.engine_version_fingerprint,
            "engine_manifests": unfreeze_payload(self.engine_manifests),
            "capabilities": sorted(self.capabilities),
            "factor_ledger": [f.to_dict() for f in self.factor_ledger],
            "engine1": unfreeze_payload(self.engine1),
            "engine2": unfreeze_payload(self.engine2),
            "engine2_ml": unfreeze_payload(self.engine2_ml),
            "physical_audit": unfreeze_payload(self.physical_audit),
            "engine3_tactical": unfreeze_payload(self.engine3_tactical),
            "match_simulation": unfreeze_payload(self.match_simulation),
            "what_if_scenarios": [unfreeze_payload(w) for w in self.what_if_scenarios],
            "param_lineage": unfreeze_payload(self.param_lineage),
        }
