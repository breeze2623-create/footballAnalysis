from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


INTENT_PROTOCOL_VERSION = "5.0.0"


class ExecutionMode(str, Enum):
    """Explicit execution contract distinguishing strict live verification from offline deterministic CI."""

    LIVE_STRICT = "LIVE_STRICT"
    OFFLINE_DETERMINISTIC = "OFFLINE_DETERMINISTIC"
    CAUSAL_REPLAY = "CAUSAL_REPLAY"


class AvailabilityStatus(str, Enum):
    """Unified multi-source player availability truth state."""

    AVAILABLE = "AVAILABLE"
    UNAVAILABLE_INJURED = "UNAVAILABLE_INJURED"
    UNAVAILABLE_SUSPENDED = "UNAVAILABLE_SUSPENDED"
    UNAVAILABLE_INTERNATIONAL = "UNAVAILABLE_INTERNATIONAL"
    DOUBTFUL_INJURY_SUB = "DOUBTFUL_INJURY_SUB"
    DOUBTFUL_TRAINING = "DOUBTFUL_TRAINING"
    CUSTOM_RESTED = "CUSTOM_RESTED"

    @property
    def is_hard_excluded(self) -> bool:
        return self in (
            AvailabilityStatus.UNAVAILABLE_INJURED,
            AvailabilityStatus.UNAVAILABLE_SUSPENDED,
            AvailabilityStatus.UNAVAILABLE_INTERNATIONAL,
            AvailabilityStatus.DOUBTFUL_INJURY_SUB,
            AvailabilityStatus.CUSTOM_RESTED,
        )


@dataclass(frozen=True)
class DataRequirement:
    """Declarative data prerequisite emitted by any Engine, Report, or Acceptance gate."""

    requirement_id: str
    entity_type: str  # "league" | "team_all_comps" | "opponent" | "availability" | "competition_table"
    entity_id: Optional[int] = None
    entity_name: str = ""
    slug: str = ""
    min_matches: int = 5
    include_all_comps: bool = False
    include_availability: bool = True
    include_league_table: bool = False
    seasons: Tuple[str, ...] = ()
    mandatory: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requirement_id": self.requirement_id,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "entity_name": self.entity_name,
            "slug": self.slug,
            "min_matches": int(self.min_matches),
            "include_all_comps": bool(self.include_all_comps),
            "include_availability": bool(self.include_availability),
            "include_league_table": bool(self.include_league_table),
            "seasons": list(self.seasons),
            "mandatory": bool(self.mandatory),
        }


@dataclass(frozen=True)
class AcquisitionSpec:
    """
    Flexible downstream Agent data-acquisition directive (zero hardcoded target lock-in).
    Supports arbitrary leagues, teams, seasons, competition filters, opponents, and availability sync.
    """

    spec_id: str = "acq_auto"
    league_ids: Tuple[int, ...] = ()
    league_slugs: Tuple[str, ...] = ()
    team_ids: Tuple[int, ...] = ()
    team_slugs: Tuple[str, ...] = ()
    match_ids: Tuple[int, ...] = ()
    seasons: Tuple[str, ...] = ()
    teams_limit: int = 20
    matches_per_team: Optional[int] = None
    competition_only: bool = True
    season_only: bool = True
    include_primary_all_comps: bool = True
    include_availability: bool = True
    include_tm_injuries: bool = True
    include_opponent_league_tables: bool = True
    allow_network: bool = True
    max_new_fetches: int = 250
    instruction_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "league_ids": list(self.league_ids),
            "league_slugs": list(self.league_slugs),
            "team_ids": list(self.team_ids),
            "team_slugs": list(self.team_slugs),
            "match_ids": list(self.match_ids),
            "seasons": list(self.seasons),
            "teams_limit": int(self.teams_limit),
            "matches_per_team": self.matches_per_team,
            "competition_only": bool(self.competition_only),
            "season_only": bool(self.season_only),
            "include_primary_all_comps": bool(self.include_primary_all_comps),
            "include_availability": bool(self.include_availability),
            "include_tm_injuries": bool(self.include_tm_injuries),
            "include_opponent_league_tables": bool(self.include_opponent_league_tables),
            "allow_network": bool(self.allow_network),
            "max_new_fetches": int(self.max_new_fetches),
            "instruction_summary": self.instruction_summary,
        }


@dataclass(frozen=True)
class ModelIterationSpec:
    """Declarative directive enabling downstream Agents to drive parameter, feature, or strategy iteration."""

    spec_id: str = "iter_auto"
    acquisition: Optional[AcquisitionSpec] = None
    target_engines: Tuple[str, ...] = ()
    iteration_mode: str = "full_evolution"  # "param_tune" | "feature_ablation" | "strategy_compare" | "full_evolution"
    feature_tiers: Tuple[int, ...] = (1, 2, 3)
    enable_nested_cv: bool = True
    enable_market_benchmark: bool = True
    param_scope: Optional[str] = None
    n_trials: int = 40
    n_outer_folds: int = 5
    embargo_days: int = 3
    random_seed: int = 42
    execution_mode: ExecutionMode = ExecutionMode.LIVE_STRICT
    create_pr: bool = False
    instruction_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "acquisition": self.acquisition.to_dict() if self.acquisition else None,
            "target_engines": list(self.target_engines),
            "iteration_mode": self.iteration_mode,
            "feature_tiers": list(self.feature_tiers),
            "enable_nested_cv": bool(self.enable_nested_cv),
            "enable_market_benchmark": bool(self.enable_market_benchmark),
            "param_scope": self.param_scope,
            "n_trials": int(self.n_trials),
            "n_outer_folds": int(self.n_outer_folds),
            "embargo_days": int(self.embargo_days),
            "random_seed": int(self.random_seed),
            "execution_mode": self.execution_mode.value,
            "create_pr": bool(self.create_pr),
            "instruction_summary": self.instruction_summary,
        }


@dataclass(frozen=True)
class ReportSpec:
    """Declarative downstream Agent report directive with automatic gap detection & resolution."""

    report_type: str = "preview"  # "preview" | "review" | "full" | "availability"
    team_key: str = ""
    team_id: Optional[int] = None
    opponent_id: Optional[int] = None
    opponent_name: Optional[str] = None
    is_home: Optional[bool] = None
    match_id: Optional[int] = None
    formation_override: Optional[str] = None
    rest_players: Tuple[str, ...] = ()
    execution_mode: ExecutionMode = ExecutionMode.LIVE_STRICT
    auto_resolve_gaps: bool = True
    fmt: str = "all"
    render_charts: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_type": self.report_type,
            "team_key": self.team_key,
            "team_id": self.team_id,
            "opponent_id": self.opponent_id,
            "opponent_name": self.opponent_name,
            "is_home": self.is_home,
            "match_id": self.match_id,
            "formation_override": self.formation_override,
            "rest_players": list(self.rest_players),
            "execution_mode": self.execution_mode.value,
            "auto_resolve_gaps": bool(self.auto_resolve_gaps),
            "fmt": self.fmt,
            "render_charts": bool(self.render_charts),
        }


@dataclass(frozen=True)
class DataGapReport:
    """Machine-readable audit of detected prerequisites, auto-acquisitions, and unresolved blockers."""

    satisfied: bool
    execution_mode: ExecutionMode
    requirements_checked: Tuple[Dict[str, Any], ...] = ()
    auto_acquired: Tuple[Dict[str, Any], ...] = ()
    unresolved_blockers: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "satisfied": bool(self.satisfied),
            "execution_mode": self.execution_mode.value,
            "requirements_checked": list(self.requirements_checked),
            "auto_acquired": list(self.auto_acquired),
            "unresolved_blockers": list(self.unresolved_blockers),
            "warnings": list(self.warnings),
        }
