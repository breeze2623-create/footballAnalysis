from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.logging_setup import get_logger
from src.contracts.engine_protocol import EngineRequest, EngineRunSnapshot, TacticalOverrides
from src.engine.context import (
    compute_fixture_importance,
    compute_injury_excluded_start_share,
    compute_optical_effort_z,
    compute_player_conservation_elasticity,
    compute_pure_locomotor_proxy_raw,
    compute_schedule_conservation,
    infer_competition_tier_weight,
    integrate_mc_player_context,
    integrate_player_timeline,
    integrate_team_timeline,
    rebuild_causal_standings_and_strength,
)
from src.engine.coordinator import EngineCoordinator
from src.engine.ml_readiness.audit import build_causal_match_physical_audit
from src.engine.ml_readiness.backtest import replay_team_player_trajectories
from src.engine.ml_readiness.bridge import summarize_squad_readiness_for_match
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.ml_readiness.effort_model import (
    build_team_effort_and_rl_pass0,
    compute_single_match_effort_audit_row,
)
from src.engine.ml_readiness.pipeline import _resolve_cache_cutoff, run_engine2_ml_readiness
from src.engine.ml_readiness.rl_policy import (
    ACTION_NOMINAL_MINS,
    RL_ACTIONS,
    evaluate_banister_mdp_q_base,
    simulate_counterfactual_freshness,
)
from src.engine.params import (
    ParamRegistry,
    ParamStore,
    apply_engine1_prior_to_cfg,
    get_default_param_registry,
    resolve_engine_params,
)
from src.engine.registry import EngineRegistry, get_default_engine_registry
from src.engine.simulation.expectation import (
    compute_baseline_from_matches,
    compute_fatigue_multipliers,
    compute_match_expectation,
    compute_post_match_denoised,
    compute_rest_diff_adjustment,
)
from src.engine.simulation.player_budget import (
    TACTICAL_ROLE_PRIORS,
    allocate_990m_five_sub_minutes,
    compute_player_eb_rates_and_consistency,
    conserve_team_xg_xa_budget,
    estimate_causal_xa_to_npxg_ratio,
    resolve_budget_role,
)
from src.engine.simulation.player_expectation_context import (
    compute_context_expected_rating,
    compute_context_multipliers,
    compute_postmatch_player_context,
    compute_prematch_mc_player_context,
)
from src.engine.simulation.player_radar_expectation import (
    classify_fine_tactical_role,
    compute_player_multidim_radar,
)
from src.engine.simulation.scoreline import (
    compute_mc_timeline_15m,
    compute_poisson_scoreline_matrix,
    dixon_coles_tau,
    poisson_pmf,
)
from src.engine.v21.engine1_talent import run_engine1
from src.engine.v21.engine2_fatigue import run_engine2
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore

logger = get_logger("engine.facade")


def get_engine_registry() -> EngineRegistry:
    """Public single-entrypoint accessor for the self-describing EngineRegistry."""
    return get_default_engine_registry()


def get_param_registry() -> ParamRegistry:
    """Public single-entrypoint accessor for all engine ParamSpaces."""
    return get_default_param_registry()


def get_param_store(params_dir=None) -> ParamStore:
    """Public single-entrypoint accessor for L0 versioned ParamPack store."""
    return ParamStore(params_dir=params_dir)


def get_engine_health_contracts() -> Dict[str, Any]:
    """Return engine registry summary, param registry summary, and callable contract status for `doctor`."""
    reg = get_default_engine_registry()
    preg = get_default_param_registry()
    core_callables = (
        run_engine1,
        run_engine2,
        run_engine2_ml_readiness,
        build_causal_match_physical_audit,
        summarize_squad_readiness_for_match,
        compute_baseline_from_matches,
        compute_match_expectation,
        compute_poisson_scoreline_matrix,
        compute_mc_timeline_15m,
    )
    return {
        "contracts_callable": all(callable(fn) for fn in core_callables),
        "registry": reg.summary(),
        "param_registry": {
            "engine_domains": preg.engine_ids(),
            "total_tunable_params": sum(len(sp.tunable_specs()) for sp in preg.all_spaces().values()),
            "schema_fingerprint": preg.schema_fingerprint(),
        },
    }


class QuantEngineFacade:
    """
    Unified SINGLE public Engine Layer Facade consumed by the Application Layer.
    Coordinates V2.1 Engine 1, V2.1 Engine 2, Engine 2.5 ML Readiness, Engine 3 Tactical/Coach/Env,
    Engine 4 Optuna Calibration, and Simulation kernels via `EngineCoordinator` while sharing
    single-pass causal panels and version×param-fingerprinted L3/L4 persistent caches.

    Supports per-request `opponent_conn` injection so `src/engine/` remains 100% ingestion-free.
    """

    def __init__(
        self,
        conn,
        cfg: Dict[str, Any],
        corpus_conn=None,
        use_cache: bool = True,
        feature_cache: Optional[FeatureCacheStore] = None,
        model_cache: Optional[ModelCacheStore] = None,
        registry: Optional[EngineRegistry] = None,
        params_dir=None,
        param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.conn = conn
        self.cfg = cfg
        self.corpus_conn = corpus_conn
        self.use_cache = use_cache
        self.feature_cache = feature_cache if feature_cache is not None else (FeatureCacheStore() if use_cache else None)
        self.model_cache = model_cache if model_cache is not None else (ModelCacheStore() if use_cache else None)
        self.registry = registry or get_default_engine_registry()
        self.params_dir = params_dir
        self.param_overrides = param_overrides
        self._team_key = str(cfg.get("team_key") or f"team_{cfg['fotmob_team_id']}")
        self._league_slug = str(cfg.get("fotmob_league_slug") or "league")
        self._coordinator = EngineCoordinator(
            conn=conn,
            cfg=cfg,
            corpus_conn=corpus_conn,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
            registry=self.registry,
            params_dir=params_dir,
            param_overrides=param_overrides,
        )

    def _get_corpus_panel(self, cutoff_utc: Optional[datetime] = None) -> Optional[pd.DataFrame]:
        return self._coordinator.get_corpus_panel(cutoff_utc=cutoff_utc)

    def _get_latest_team_bundle(self, ref_utc: Optional[datetime] = None) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]:
        return self._coordinator.get_team_bundle(ref_utc=ref_utc)

    # === V3.2 Declarative Immutable Snapshot Entrypoints ===
    def execute_request(
        self,
        request: EngineRequest,
        opponent_conn=None,
        review_opponent_conn=None,
    ) -> EngineRunSnapshot:
        """Execute a declarative EngineRequest through the 3-Pass Coordinator and return an immutable snapshot."""
        return self._coordinator.execute(
            request=request,
            opponent_conn=opponent_conn,
            review_opponent_conn=review_opponent_conn,
        )

    def run_preview_snapshot(
        self,
        opponent_id: Optional[int] = None,
        opponent_name: Optional[str] = None,
        is_home: Optional[bool] = None,
        competition_id: Optional[int] = None,
        competition_name: Optional[str] = None,
        target_kickoff_utc: Optional[datetime] = None,
        ref_utc: Optional[datetime] = None,
        cutoff_utc: Optional[datetime] = None,
        opponent_conn=None,
        tactical_overrides: Optional[TacticalOverrides] = None,
    ) -> EngineRunSnapshot:
        req = EngineRequest(
            team_key=self._team_key,
            scenario="pre_match",
            opponent_id=opponent_id,
            opponent_name=opponent_name,
            is_home=is_home,
            competition_id=competition_id,
            competition_name=competition_name,
            target_kickoff_utc=target_kickoff_utc,
            ref_utc=ref_utc,
            cutoff_utc=cutoff_utc,
            include_backtest=True,
            tactical_overrides=tactical_overrides,
        )
        return self._coordinator.execute(req, opponent_conn=opponent_conn)

    def run_review_snapshot(
        self,
        match_id: Optional[int] = None,
        opponent_id: Optional[int] = None,
        opponent_name: Optional[str] = None,
        ref_utc: Optional[datetime] = None,
        opponent_conn=None,
    ) -> EngineRunSnapshot:
        req = EngineRequest(
            team_key=self._team_key,
            scenario="post_match",
            match_id=match_id,
            opponent_id=opponent_id,
            opponent_name=opponent_name,
            ref_utc=ref_utc,
            include_backtest=False,
        )
        return self._coordinator.execute(req, review_opponent_conn=opponent_conn, opponent_conn=opponent_conn)

    # === Backward-Compatible Suite Methods (preserving 100% V3.0/V3.1 return shape + additive snapshot) ===
    def run_full_suite(
        self,
        review_match_id: Optional[int] = None,
        ref_utc: Optional[datetime] = None,
        include_backtest: bool = True,
        preview_opponent_conn=None,
        review_opponent_conn=None,
        preview_opponent_id: Optional[int] = None,
        preview_opponent_name: Optional[str] = None,
        preview_is_home: Optional[bool] = None,
        tactical_overrides: Optional[TacticalOverrides] = None,
    ) -> Dict[str, Any]:
        """Run full quant suite with shared panels, versioned caches, and optional dual opponent connections."""
        logger.info("Running full quant engine suite for %s", self._team_key)
        req = EngineRequest(
            team_key=self._team_key,
            scenario="full_suite",
            match_id=review_match_id,
            opponent_id=preview_opponent_id,
            opponent_name=preview_opponent_name,
            is_home=preview_is_home,
            ref_utc=ref_utc,
            include_backtest=include_backtest,
            tactical_overrides=tactical_overrides,
        )
        snap = self._coordinator.execute(
            req,
            opponent_conn=preview_opponent_conn,
            review_opponent_conn=review_opponent_conn,
        )
        d = snap.to_mutable_dict()
        return {
            "engine1": d["engine1"],
            "engine2": d["engine2"],
            "engine2_ml": d["engine2_ml"],
            "physical_audit": d["physical_audit"],
            "engine3_tactical": d["engine3_tactical"],
            "match_simulation": d["match_simulation"],
            "what_if_scenarios": d["what_if_scenarios"],
            "engine_snapshot": snap,
        }

    def run_preview_engines(
        self,
        ref_utc: Optional[datetime] = None,
        cutoff_utc: Optional[datetime] = None,
        opponent_conn=None,
        opponent_id: Optional[int] = None,
        opponent_name: Optional[str] = None,
        is_home: Optional[bool] = None,
        competition_id: Optional[int] = None,
        competition_name: Optional[str] = None,
        target_kickoff_utc: Optional[datetime] = None,
        tactical_overrides: Optional[TacticalOverrides] = None,
    ) -> Dict[str, Any]:
        snap = self.run_preview_snapshot(
            opponent_id=opponent_id,
            opponent_name=opponent_name,
            is_home=is_home,
            competition_id=competition_id,
            competition_name=competition_name,
            target_kickoff_utc=target_kickoff_utc,
            ref_utc=ref_utc,
            cutoff_utc=cutoff_utc,
            opponent_conn=opponent_conn,
            tactical_overrides=tactical_overrides,
        )
        d = snap.to_mutable_dict()
        return {
            "engine1": d["engine1"],
            "engine2": d["engine2"],
            "engine2_ml": d["engine2_ml"],
            "engine3_tactical": d["engine3_tactical"],
            "match_simulation": d["match_simulation"],
            "what_if_scenarios": d["what_if_scenarios"],
            "engine_snapshot": snap,
        }

    def run_review_audit(self, match_id: Optional[int] = None) -> Dict[str, Any]:
        corpus_panel = self._get_corpus_panel(cutoff_utc=None)
        ml_params = self._coordinator._param_bundle.for_engine("engine2_ml_readiness")
        player_ctx_params = self._coordinator._param_bundle.for_engine("engine_player_context")
        phys_rl_params = self._coordinator._param_bundle.for_engine("engine2_physical_rl")
        return build_causal_match_physical_audit(
            self.conn,
            self.cfg,
            target_match_id=match_id,
            corpus_conn=self.corpus_conn,
            precomputed_corpus_panel=corpus_panel,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
            ml_params=ml_params,
            player_ctx_params=player_ctx_params,
            phys_rl_params=phys_rl_params,
        )

    def run_review_engines(
        self,
        match_id: Optional[int] = None,
        ref_utc: Optional[datetime] = None,
        opponent_conn=None,
        opponent_id: Optional[int] = None,
        opponent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Full post-match engine bundle sharing single-pass causal panels for broadcaster review & data updates."""
        snap = self.run_review_snapshot(
            match_id=match_id,
            opponent_id=opponent_id,
            opponent_name=opponent_name,
            ref_utc=ref_utc,
            opponent_conn=opponent_conn,
        )
        d = snap.to_mutable_dict()
        return {
            "engine1": d["engine1"],
            "engine2": d["engine2"],
            "engine2_ml": d["engine2_ml"],
            "physical_audit": d["physical_audit"],
            "engine3_tactical": d["engine3_tactical"],
            "engine_snapshot": snap,
        }

    def run_fatigue_backtest(
        self,
        replay_players: Optional[List[str]] = None,
        ref_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        team_bundle = self._get_latest_team_bundle(ref_utc=now_utc)
        corpus_panel = self._get_corpus_panel(cutoff_utc=now_utc)
        ml_params = self._coordinator._param_bundle.for_engine("engine2_ml_readiness")
        player_ctx_params = self._coordinator._param_bundle.for_engine("engine_player_context")
        phys_rl_params = self._coordinator._param_bundle.for_engine("engine2_physical_rl")

        ml_res = run_engine2_ml_readiness(
            self.conn,
            self.cfg,
            corpus_conn=self.corpus_conn,
            ref_utc=now_utc,
            include_backtest=True,
            precomputed_corpus_panel=corpus_panel,
            precomputed_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
            ml_params=ml_params,
            player_ctx_params=player_ctx_params,
            phys_rl_params=phys_rl_params,
        )
        players_target = replay_players if replay_players is not None else self.cfg.get("default_replay_players")
        replays = replay_team_player_trajectories(
            self.conn,
            self.cfg,
            player_names=players_target,
            corpus_conn=self.corpus_conn,
            precomputed_team_panel=team_bundle[0],
            precomputed_corpus_panel=corpus_panel,
        )
        return {"ml_result": ml_res, "player_replays": replays}

    def run_tactical_backtest(
        self,
        min_prior_matches: int = 4,
        max_eval_matches: int = 120,
    ) -> Dict[str, Any]:
        from src.engine.tactical import run_tactical_walk_forward_backtest

        eff_cfg = apply_engine1_prior_to_cfg(self.cfg, self._coordinator._param_bundle)
        return run_tactical_walk_forward_backtest(
            self.conn,
            eff_cfg,
            corpus_conn=self.corpus_conn,
            min_prior_matches=min_prior_matches,
            max_eval_matches=max_eval_matches,
        )

    def run_parameter_optimization(
        self,
        request,
        lake_conn=None,
        training_cache=None,
        *,
        feature_tiers=(1, 2, 3),
        enable_nested_cv: bool = True,
        enable_market_benchmark: bool = True,
        iteration_mode: str = "full_evolution",
    ) -> Dict[str, Any]:
        """Single-entrypoint invocation of Engine 4 (Optuna Meta-Calibration Kernel)."""
        from src.engine.calibration import run_engine4_calibration
        from src.storage.cache_store import TrainingSetCacheStore

        eval_conn = lake_conn if lake_conn is not None else (self.corpus_conn if self.corpus_conn is not None else self.conn)
        t_cache = training_cache if training_cache is not None else (TrainingSetCacheStore() if self.use_cache else None)
        return run_engine4_calibration(
            lake_conn=eval_conn,
            cfg=self.cfg,
            request=request,
            params_dir=self.params_dir,
            feature_cache=self.feature_cache,
            training_cache=t_cache,
            feature_tiers=tuple(feature_tiers),
            enable_nested_cv=bool(enable_nested_cv),
            enable_market_benchmark=bool(enable_market_benchmark),
            iteration_mode=str(iteration_mode),
        )


def decompose_player_two_stage_delta(
    season_baseline_metric: float,
    tactical_env_conditional_expected: float,
    actual_metric: float,
) -> Dict[str, float]:
    from src.engine.tactical import decompose_player_two_stage_delta as _impl

    return _impl(season_baseline_metric, tactical_env_conditional_expected, actual_metric)


__all__ = [
    "QuantEngineFacade",
    "get_engine_registry",
    "get_param_registry",
    "get_param_store",
    "resolve_engine_params",
    "apply_engine1_prior_to_cfg",
    "get_engine_health_contracts",
    "summarize_squad_readiness_for_match",
    "build_team_effort_and_rl_pass0",
    "compute_single_match_effort_audit_row",
    "RL_ACTIONS",
    "ACTION_NOMINAL_MINS",
    "evaluate_banister_mdp_q_base",
    "simulate_counterfactual_freshness",
    "compute_baseline_from_matches",
    "compute_fatigue_multipliers",
    "compute_rest_diff_adjustment",
    "compute_match_expectation",
    "compute_post_match_denoised",
    "compute_poisson_scoreline_matrix",
    "compute_mc_timeline_15m",
    "decompose_player_two_stage_delta",
    "poisson_pmf",
    "dixon_coles_tau",
    "TACTICAL_ROLE_PRIORS",
    "resolve_budget_role",
    "compute_player_eb_rates_and_consistency",
    "estimate_causal_xa_to_npxg_ratio",
    "allocate_990m_five_sub_minutes",
    "conserve_team_xg_xa_budget",
    # V6.0 Stage-0 context & Pass-2 player context / multi-dim radar
    "compute_fixture_importance",
    "compute_injury_excluded_start_share",
    "compute_optical_effort_z",
    "compute_player_conservation_elasticity",
    "compute_pure_locomotor_proxy_raw",
    "compute_schedule_conservation",
    "infer_competition_tier_weight",
    "integrate_mc_player_context",
    "integrate_player_timeline",
    "integrate_team_timeline",
    "rebuild_causal_standings_and_strength",
    "compute_context_multipliers",
    "compute_context_expected_rating",
    "compute_prematch_mc_player_context",
    "compute_postmatch_player_context",
    "classify_fine_tactical_role",
    "compute_player_multidim_radar",
]
