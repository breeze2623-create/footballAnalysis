from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


SCHEMA_VERSION = "3.0-layered-mece-ml-readiness"


class HomeStadiumContract(TypedDict):
    name: str
    lat: float
    lon: float


class TeamConfigContract(TypedDict, total=False):
    team_key: str
    team_name: str
    fotmob_team_id: int
    fotmob_team_slug: str
    fotmob_league_id: int
    fotmob_league_slug: str
    transfermarkt_club_id: int
    transfermarkt_slug: str
    home_stadium: HomeStadiumContract
    bayesian_k: int
    league_prior_npxg: float
    league_prior_npxga: float
    min_player_minutes: int
    sliding_window_minutes: int
    stadium_coords: Dict[str, List[float]]
    default_replay_players: List[str]


class OrthogonalDeltasContract(TypedDict):
    ml_attack_delta: float
    ml_defense_delta: float
    ml_press_delta: float
    ml_gk_delta: float
    ml_net_delta: float


class SquadReadinessBridgeContract(TypedDict, total=False):
    available: bool
    reason: str
    core_outfield_readiness: float
    core_outfield_freshness: float
    core_outfield_trend: float
    gk_readiness: float
    line_readiness: Dict[str, Dict[str, Any]]
    orthogonal_deltas: OrthogonalDeltasContract
    ml_reasons: List[str]
    rotation_plan: Dict[str, List[Dict[str, Any]]]
    manual_gate_10_triggers: List[str]


class Engine1ResultContract(TypedDict, total=False):
    error: str
    team_engine1: Dict[str, Any]
    core_players_by_9dims: List[Dict[str, Any]]
    small_sample_watch: List[Dict[str, Any]]


class Engine2ResultContract(TypedDict, total=False):
    error: str
    as_of_utc: str
    last_match: Dict[str, Any]
    upcoming_schedule: Dict[str, Any]
    travel_km_last_7d: float
    prev_match_drain: Dict[str, Any]
    player_14d_workload_board: List[Dict[str, Any]]


class Engine2MLResultContract(TypedDict, total=False):
    available: bool
    reason: str
    model_version: str
    as_of_utc: str
    target_kickoff_utc: str
    target_opponent: str
    train_source: str
    train_outfield_rows: int
    train_gk_rows: int
    champion_model: str
    conformal_q80_sigma: float
    outfield_ridge_weights: Dict[str, float]
    summary_counts: Dict[str, Any]
    walk_forward_backtest: Dict[str, Any]
    players: List[Dict[str, Any]]
    squad_readiness_bridge: SquadReadinessBridgeContract


class MatchPhysicalAuditContract(TypedDict, total=False):
    available: bool
    reason: str
    match_id: int
    kickoff_utc: str
    opponent: str
    pre_match_squad_bridge: SquadReadinessBridgeContract
    post_match_squad_bridge: SquadReadinessBridgeContract
    summary: Dict[str, Any]
    player_audit_rows: List[Dict[str, Any]]


class ReportBundleContract(TypedDict, total=False):
    team: str
    meta: Dict[str, Any]
    engine1: Engine1ResultContract
    engine2: Engine2ResultContract
    engine2_ml_readiness: Engine2MLResultContract
    radar_profiles: Dict[str, Any]
    match_preview: Dict[str, Any]
    match_review: Dict[str, Any]
    manual_gate_reminder: str
    artifacts: Dict[str, Dict[str, Any]]
