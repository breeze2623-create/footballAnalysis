from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from src.contracts.engine_protocol import freeze_payload, unfreeze_payload


PARAM_PROTOCOL_VERSION = "4.0.0"


class OptimizationStage(str, Enum):
    """Hierarchical optimization stages aligned with EngineCoordinator Pass 0 -> 1 -> 2 DAG."""

    STAGE_A_PRIOR = "STAGE_A_PRIOR"
    STAGE_B_RESIDUAL = "STAGE_B_RESIDUAL"
    STAGE_C_PROJECTION = "STAGE_C_PROJECTION"
    STAGE_D_PLAYER_CONTEXT = "STAGE_D_PLAYER_CONTEXT"
    STAGE_E_PHYSICAL_RL = "STAGE_E_PHYSICAL_RL"


class BreakingChangeLevel(str, Enum):
    """Semantic compatibility grading for any engine parameter or code release."""

    L0_PARAM = "L0_PARAM"
    L1_ADDITIVE = "L1_ADDITIVE"
    L2_BREAKING = "L2_BREAKING"


@dataclass(frozen=True)
class ParamSpec:
    """Self-declared metadata, physical bounds, and Bayesian prior anchor for a single engine parameter."""

    name: str
    engine_id: str
    stage: OptimizationStage
    dtype: str  # "float" | "int"
    default: float
    low: float
    high: float
    prior_mean: float
    prior_std: float
    monotonic_sign: int = 0  # -1 | 0 | +1
    tunable: bool = True
    step: Optional[float] = None
    unit: str = "ratio"
    description: str = ""

    def clamp_value(self, value: float) -> Any:
        clamped = min(max(float(value), float(self.low)), float(self.high))
        if self.dtype == "int":
            return int(round(clamped))
        return round(clamped, 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "engine_id": self.engine_id,
            "stage": self.stage.value,
            "dtype": self.dtype,
            "default": int(self.default) if self.dtype == "int" else float(self.default),
            "low": int(self.low) if self.dtype == "int" else float(self.low),
            "high": int(self.high) if self.dtype == "int" else float(self.high),
            "prior_mean": float(self.prior_mean),
            "prior_std": float(self.prior_std),
            "monotonic_sign": int(self.monotonic_sign),
            "tunable": bool(self.tunable),
            "step": self.step,
            "unit": self.unit,
            "description": self.description,
        }


@dataclass(frozen=True)
class ParamSpace:
    """Complete immutable tunable parameter space declared by an engine."""

    engine_id: str
    schema_version: str
    specs: Tuple[ParamSpec, ...]

    def spec_map(self) -> Dict[str, ParamSpec]:
        return {s.name: s for s in self.specs}

    def defaults(self) -> Dict[str, Any]:
        return {
            s.name: (int(s.default) if s.dtype == "int" else float(s.default))
            for s in self.specs
        }

    def tunable_specs(self) -> Tuple[ParamSpec, ...]:
        return tuple(s for s in self.specs if s.tunable)

    def validate_and_clamp(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        out = self.defaults()
        smap = self.spec_map()
        for k, v in (values or {}).items():
            if k in smap and v is not None:
                out[k] = smap[k].clamp_value(float(v))
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "schema_version": self.schema_version,
            "specs": [s.to_dict() for s in self.specs],
        }


def compute_param_values_hash(values: Mapping[str, Any]) -> str:
    raw = json.dumps(unfreeze_payload(values), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class ParamPack:
    """Versioned immutable parameter artifact stored under database/reference/params/."""

    engine_id: str
    scope: str  # "global" | "league:<slug>" | "team:<team_key>"
    version: str
    schema_version: str
    values: Mapping[str, Any]
    created_utc: str
    parent_version: Optional[str] = None
    corpus_fingerprint: str = ""
    dataset_summary: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    validation_metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    instruction_summary: str = ""
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.values, MappingProxyType):
            object.__setattr__(self, "values", freeze_payload(dict(self.values or {})))
        if not isinstance(self.dataset_summary, MappingProxyType):
            object.__setattr__(self, "dataset_summary", freeze_payload(dict(self.dataset_summary or {})))
        if not isinstance(self.validation_metrics, MappingProxyType):
            object.__setattr__(self, "validation_metrics", freeze_payload(dict(self.validation_metrics or {})))
        if not self.content_hash:
            object.__setattr__(self, "content_hash", compute_param_values_hash(self.values))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_version": PARAM_PROTOCOL_VERSION,
            "engine_id": self.engine_id,
            "scope": self.scope,
            "version": self.version,
            "schema_version": self.schema_version,
            "content_hash": self.content_hash,
            "created_utc": self.created_utc,
            "parent_version": self.parent_version,
            "corpus_fingerprint": self.corpus_fingerprint,
            "instruction_summary": self.instruction_summary,
            "values": unfreeze_payload(self.values),
            "dataset_summary": unfreeze_payload(self.dataset_summary),
            "validation_metrics": unfreeze_payload(self.validation_metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParamPack":
        return cls(
            engine_id=str(data["engine_id"]),
            scope=str(data.get("scope") or "global"),
            version=str(data.get("version") or "1.0.0"),
            schema_version=str(data.get("schema_version") or "1.0.0"),
            values=dict(data.get("values") or {}),
            created_utc=str(data.get("created_utc") or ""),
            parent_version=data.get("parent_version"),
            corpus_fingerprint=str(data.get("corpus_fingerprint") or ""),
            dataset_summary=dict(data.get("dataset_summary") or {}),
            validation_metrics=dict(data.get("validation_metrics") or {}),
            instruction_summary=str(data.get("instruction_summary") or ""),
            content_hash=str(data.get("content_hash") or ""),
        )


@dataclass(frozen=True)
class ResolvedParamBundle:
    """
    Effective merged parameter values across all engines after 4-tier scope resolution:
      Code Default -> Global Pack -> League Pack -> Optional Team Override
    """

    league_slug: str
    team_key: Optional[str]
    params_by_engine: Mapping[str, Mapping[str, Any]]
    lineage_by_engine: Mapping[str, Mapping[str, Any]]
    bundle_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.params_by_engine, MappingProxyType):
            object.__setattr__(self, "params_by_engine", freeze_payload(dict(self.params_by_engine or {})))
        if not isinstance(self.lineage_by_engine, MappingProxyType):
            object.__setattr__(self, "lineage_by_engine", freeze_payload(dict(self.lineage_by_engine or {})))

    def for_engine(self, engine_id: str) -> Dict[str, Any]:
        return unfreeze_payload(self.params_by_engine.get(engine_id, {}))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "league_slug": self.league_slug,
            "team_key": self.team_key,
            "bundle_fingerprint": self.bundle_fingerprint,
            "params_by_engine": unfreeze_payload(self.params_by_engine),
            "lineage_by_engine": unfreeze_payload(self.lineage_by_engine),
        }


@dataclass(frozen=True)
class DatasetScopeSpec:
    """Declarative specification of the historical training dataset requested for ML optimization."""

    league_id: int
    league_slug: str
    competition_only: bool = True  # True: only matches in `league_id`; False: all competitions for league teams
    season_only: bool = True       # True: current season matches; False: last N matches across seasons
    teams_limit: int = 20
    matches_per_team: Optional[int] = None
    season_start_utc: Optional[str] = None
    min_valid_matches: int = 40

    def to_dict(self) -> Dict[str, Any]:
        return {
            "league_id": int(self.league_id),
            "league_slug": self.league_slug,
            "competition_only": bool(self.competition_only),
            "season_only": bool(self.season_only),
            "teams_limit": int(self.teams_limit),
            "matches_per_team": self.matches_per_team,
            "season_start_utc": self.season_start_utc,
            "min_valid_matches": int(self.min_valid_matches),
        }


@dataclass(frozen=True)
class OptimizationRequest:
    """Declarative request submitted to Engine 4 (Calibration Kernel) via QuantEngineFacade."""

    request_id: str
    dataset_scope: DatasetScopeSpec
    target_engines: Tuple[str, ...]
    param_scope: str  # e.g. "league:serie_a" or "global"
    n_trials_per_stage: int = 40
    n_outer_folds: int = 5
    embargo_days: int = 3
    prior_anchor_strength: float = 0.08
    random_seed: int = 42
    min_rps_improvement: float = 0.002
    min_ml_mae_improvement: float = 0.005
    max_slice_degradation_rps: float = 0.015
    max_slice_degradation_mae: float = 0.025
    bootstrap_samples: int = 800
    study_storage_url: Optional[str] = None
    instruction_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "dataset_scope": self.dataset_scope.to_dict(),
            "target_engines": list(self.target_engines),
            "param_scope": self.param_scope,
            "n_trials_per_stage": int(self.n_trials_per_stage),
            "n_outer_folds": int(self.n_outer_folds),
            "embargo_days": int(self.embargo_days),
            "prior_anchor_strength": float(self.prior_anchor_strength),
            "random_seed": int(self.random_seed),
            "min_rps_improvement": float(self.min_rps_improvement),
            "min_ml_mae_improvement": float(self.min_ml_mae_improvement),
            "max_slice_degradation_rps": float(self.max_slice_degradation_rps),
            "max_slice_degradation_mae": float(self.max_slice_degradation_mae),
            "bootstrap_samples": int(self.bootstrap_samples),
            "instruction_summary": self.instruction_summary,
        }


@dataclass(frozen=True)
class CompatibilityIssue:
    """Single compatibility finding detected between baseline and candidate contracts."""

    level: BreakingChangeLevel
    code: str
    component: str
    detail: str
    affected_app_modules: Tuple[str, ...] = ()
    mitigation_hint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level.value,
            "code": self.code,
            "component": self.component,
            "detail": self.detail,
            "affected_app_modules": list(self.affected_app_modules),
            "mitigation_hint": self.mitigation_hint,
        }


@dataclass(frozen=True)
class CompatibilityReport:
    """Output of the Pre-Flight Contract Compatibility Gate."""

    status: str  # "PASS" | "PASS_WITH_ADDITIONS" | "NEEDS_USER_APPROVAL"
    max_level: BreakingChangeLevel
    requires_user_confirmation: bool
    baseline_version: str
    candidate_fingerprint: str
    issues: Tuple[CompatibilityIssue, ...] = ()
    summary: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.summary, MappingProxyType):
            object.__setattr__(self, "summary", freeze_payload(dict(self.summary or {})))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "max_level": self.max_level.value,
            "requires_user_confirmation": bool(self.requires_user_confirmation),
            "baseline_version": self.baseline_version,
            "candidate_fingerprint": self.candidate_fingerprint,
            "issues": [i.to_dict() for i in self.issues],
            "summary": unfreeze_payload(self.summary),
        }


@dataclass(frozen=True)
class AcceptancePillarResult:
    """Independent verdict for one of the 4 acceptance pillars."""

    pillar: str  # "accuracy" | "report_quality" | "performance" | "architecture_stability"
    passed: bool
    score: float  # 0.0 - 100.0
    checks_passed: int
    checks_total: int
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    failures: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, MappingProxyType):
            object.__setattr__(self, "metrics", freeze_payload(dict(self.metrics or {})))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pillar": self.pillar,
            "passed": bool(self.passed),
            "score": round(float(self.score), 2),
            "checks_passed": int(self.checks_passed),
            "checks_total": int(self.checks_total),
            "metrics": unfreeze_payload(self.metrics),
            "failures": list(self.failures),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AcceptanceScorecard:
    """Four-pillar independent acceptance verdict required before any engine/param release."""

    overall_passed: bool
    generated_utc: str
    team_key: str
    baseline_fingerprint: str
    candidate_fingerprint: str
    pillars: Mapping[str, AcceptancePillarResult]
    golden_report_diffs: Tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.pillars, MappingProxyType):
            object.__setattr__(self, "pillars", MappingProxyType(dict(self.pillars or {})))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_passed": bool(self.overall_passed),
            "generated_utc": self.generated_utc,
            "team_key": self.team_key,
            "baseline_fingerprint": self.baseline_fingerprint,
            "candidate_fingerprint": self.candidate_fingerprint,
            "pillars": {k: v.to_dict() for k, v in self.pillars.items()},
            "golden_report_diffs": [unfreeze_payload(d) for d in self.golden_report_diffs],
        }
