from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.logging_setup import get_logger
from src.engine.ml_readiness.audit import build_causal_match_physical_audit
from src.engine.ml_readiness.backtest import replay_team_player_trajectories
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.ml_readiness.pipeline import _resolve_cache_cutoff, run_engine2_ml_readiness
from src.engine.v21.engine1_talent import run_engine1
from src.engine.v21.engine2_fatigue import run_engine2
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore

logger = get_logger("engine.facade")


class QuantEngineFacade:
    """
    Unified Engine Layer Facade consumed by the Application Layer.
    Coordinates V2.1 Engine 1, V2.1 Engine 2, and Engine 2.5 ML Readiness while sharing
    single-pass causal panels and L3/L4 persistent caches to avoid redundant recomputations.
    """

    def __init__(
        self,
        conn,
        cfg: Dict[str, Any],
        corpus_conn=None,
        use_cache: bool = True,
        feature_cache: Optional[FeatureCacheStore] = None,
        model_cache: Optional[ModelCacheStore] = None,
    ):
        self.conn = conn
        self.cfg = cfg
        self.corpus_conn = corpus_conn
        self.use_cache = use_cache
        self.feature_cache = feature_cache if feature_cache is not None else (FeatureCacheStore() if use_cache else None)
        self.model_cache = model_cache if model_cache is not None else (ModelCacheStore() if use_cache else None)
        self._team_key = str(cfg.get("team_key") or f"team_{cfg['fotmob_team_id']}")
        self._league_slug = str(cfg.get("fotmob_league_slug") or "league")
        self._corpus_panel_mem: Optional[pd.DataFrame] = None
        self._team_bundle_mem: Optional[Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]] = None

    def _get_corpus_panel(self, cutoff_utc: Optional[datetime] = None) -> Optional[pd.DataFrame]:
        if self.corpus_conn is None:
            return None
        c_cut = _resolve_cache_cutoff(self.corpus_conn, cutoff_utc)
        if c_cut is None and self._corpus_panel_mem is not None:
            return self._corpus_panel_mem
        panel, _, _ = build_causal_feature_panel_bundle(
            self.corpus_conn,
            self.cfg,
            cutoff_utc=cutoff_utc if c_cut is not None else None,
            feature_cache=self.feature_cache,
            cache_scope=f"corpus_{self._league_slug}",
        )
        if c_cut is None:
            self._corpus_panel_mem = panel
        return panel

    def _get_latest_team_bundle(self, ref_utc: Optional[datetime] = None) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]:
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        t_cut = _resolve_cache_cutoff(self.conn, now_utc)
        if t_cut is None and self._team_bundle_mem is not None:
            return self._team_bundle_mem
        bundle = build_causal_feature_panel_bundle(
            self.conn,
            self.cfg,
            cutoff_utc=now_utc if t_cut is not None else None,
            feature_cache=self.feature_cache,
            cache_scope=f"team_{self._team_key}",
        )
        if t_cut is None:
            self._team_bundle_mem = bundle
        return bundle

    def run_full_suite(
        self,
        review_match_id: Optional[int] = None,
        ref_utc: Optional[datetime] = None,
        include_backtest: bool = True,
    ) -> Dict[str, Any]:
        """Run Engine 1 + Engine 2 + Engine 2.5 + Post-Match Physical Audit with shared panels & caching."""
        logger.info("Running full quant engine suite for %s", self._team_key)
        engine1 = run_engine1(self.conn, self.cfg)
        engine2 = run_engine2(self.conn, self.cfg, ref_utc=ref_utc)

        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        team_bundle = self._get_latest_team_bundle(ref_utc=now_utc)
        corpus_panel = self._get_corpus_panel(cutoff_utc=now_utc)

        engine2_ml = run_engine2_ml_readiness(
            self.conn,
            self.cfg,
            corpus_conn=self.corpus_conn,
            ref_utc=now_utc,
            include_backtest=include_backtest,
            precomputed_corpus_panel=corpus_panel,
            precomputed_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )
        physical_audit = build_causal_match_physical_audit(
            self.conn,
            self.cfg,
            target_match_id=review_match_id,
            corpus_conn=self.corpus_conn,
            precomputed_corpus_panel=corpus_panel,
            precomputed_latest_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )
        return {
            "engine1": engine1,
            "engine2": engine2,
            "engine2_ml": engine2_ml,
            "physical_audit": physical_audit,
        }

    def run_preview_engines(self, ref_utc: Optional[datetime] = None) -> Dict[str, Any]:
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        engine1 = run_engine1(self.conn, self.cfg)
        engine2 = run_engine2(self.conn, self.cfg, ref_utc=now_utc)
        team_bundle = self._get_latest_team_bundle(ref_utc=now_utc)
        corpus_panel = self._get_corpus_panel(cutoff_utc=now_utc)
        engine2_ml = run_engine2_ml_readiness(
            self.conn,
            self.cfg,
            corpus_conn=self.corpus_conn,
            ref_utc=now_utc,
            include_backtest=False,
            precomputed_corpus_panel=corpus_panel,
            precomputed_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )
        return {"engine1": engine1, "engine2": engine2, "engine2_ml": engine2_ml}

    def run_review_audit(self, match_id: Optional[int] = None) -> Dict[str, Any]:
        corpus_panel = self._get_corpus_panel(cutoff_utc=None)
        return build_causal_match_physical_audit(
            self.conn,
            self.cfg,
            target_match_id=match_id,
            corpus_conn=self.corpus_conn,
            precomputed_corpus_panel=corpus_panel,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )

    def run_review_engines(
        self,
        match_id: Optional[int] = None,
        ref_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Full post-match engine bundle sharing single-pass causal panels for broadcaster review & data updates."""
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        engine1 = run_engine1(self.conn, self.cfg)
        engine2 = run_engine2(self.conn, self.cfg, ref_utc=now_utc)
        team_bundle = self._get_latest_team_bundle(ref_utc=now_utc)
        corpus_panel = self._get_corpus_panel(cutoff_utc=now_utc)
        engine2_ml = run_engine2_ml_readiness(
            self.conn,
            self.cfg,
            corpus_conn=self.corpus_conn,
            ref_utc=now_utc,
            include_backtest=False,
            precomputed_corpus_panel=corpus_panel,
            precomputed_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )
        physical_audit = build_causal_match_physical_audit(
            self.conn,
            self.cfg,
            target_match_id=match_id,
            corpus_conn=self.corpus_conn,
            precomputed_corpus_panel=corpus_panel,
            precomputed_latest_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
        )
        return {
            "engine1": engine1,
            "engine2": engine2,
            "engine2_ml": engine2_ml,
            "physical_audit": physical_audit,
        }

    def run_fatigue_backtest(
        self,
        replay_players: Optional[List[str]] = None,
        ref_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        team_bundle = self._get_latest_team_bundle(ref_utc=now_utc)
        corpus_panel = self._get_corpus_panel(cutoff_utc=now_utc)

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
