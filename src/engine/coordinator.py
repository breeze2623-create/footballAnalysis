from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.common.logging_setup import get_logger
from src.contracts.engine_protocol import (
    ConfidenceTier,
    ENGINE_PROTOCOL_VERSION,
    EngineRequest,
    EngineRunSnapshot,
    FactorContribution,
    FactorDomain,
    TacticalOverrides,
    freeze_payload,
)
from src.engine.ml_readiness.audit import build_causal_match_physical_audit
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.ml_readiness.pipeline import _resolve_cache_cutoff, run_engine2_ml_readiness
from src.engine.params import apply_engine1_prior_to_cfg, resolve_engine_params
from src.engine.registry import EngineRegistry, get_default_engine_registry
from src.engine.simulation.expectation import (
    compute_baseline_from_matches,
    compute_fatigue_multipliers,
    compute_match_expectation,
)
from src.engine.simulation.scoreline import (
    compute_mc_timeline_15m,
    compute_poisson_scoreline_matrix,
)
from src.engine.v21.engine1_talent import run_engine1
from src.engine.v21.engine2_fatigue import run_engine2
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.duckdb_client import compute_db_fingerprint
from src.storage.repositories import StorageFacade

logger = get_logger("engine.coordinator")


def _compute_schedule_fatigue_from_engine2(
    engine2: Dict[str, Any],
    schedule_params: Optional[Dict[str, Any]] = None,
    ml_bridge: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Single-Source-of-Truth schedule fatigue adapter reading exact V2.1 engine2_fatigue keys."""
    up = engine2.get("upcoming_schedule") or {}
    rest_h = up.get("rest_hours_before_next_match", up.get("rest_hours_since_last_match", up.get("rest_hours")))
    rest_diff = up.get("rest_diff_vs_opponent_hours", up.get("rest_diff_hours"))
    opp_rest_h = up.get("opp_rest_hours_before_next_match", up.get("opp_rest_hours"))
    prev_drain = engine2.get("prev_match_drain") or {}
    return compute_fatigue_multipliers(
        rest_hours=float(rest_h) if rest_h is not None else None,
        rest_diff_hours=float(rest_diff) if rest_diff is not None else None,
        travel_km_7d=float(engine2.get("travel_km_last_7d") or 0.0),
        prev_et=bool(prev_drain.get("extra_time_120m", prev_drain.get("prev_extra_time", False))),
        prev_red_mins=int(
            prev_drain.get(
                "played_down_a_man_mins",
                prev_drain.get("prev_red_card_mins", prev_drain.get("red_card_mins_for", prev_drain.get("red_card_mins", 0))),
            )
            or 0
        ),
        prev_low_poss=bool(
            prev_drain.get(
                "low_possession_exhaustion",
                prev_drain.get("prev_low_possession_drain", prev_drain.get("low_possession_chase", prev_drain.get("low_poss", False))),
            )
        ),
        ml_bridge=ml_bridge,
        schedule_params=schedule_params,
        opp_rest_hours=float(opp_rest_h) if opp_rest_h is not None else None,
    )


def _extract_schedule_and_ml_factors(
    engine2: Dict[str, Any],
    engine2_ml: Dict[str, Any],
    schedule_params: Optional[Dict[str, Any]] = None,
) -> List[FactorContribution]:
    """Convert Engine 2 schedule signals (SSoT via _compute_schedule_fatigue_from_engine2) and Engine 2.5 orthogonal deltas onto the unified factor bus."""
    factors: List[FactorContribution] = []
    fat_ssot = _compute_schedule_fatigue_from_engine2(engine2, schedule_params=schedule_params, ml_bridge=None)
    for rc in (fat_ssot.get("v21_reason_codes") or []):
        code = str(rc.get("code") or "")
        val = float(rc.get("delta") or 0.0)
        raw_v = rc.get("value")
        is_travel = code.startswith("SCHEDULE_TRAVEL_")
        factors.append(
            FactorContribution(
                engine_id="engine2_fatigue",
                factor_code="SCHEDULE_TRAVEL_LOAD" if is_travel else code,
                domain=FactorDomain.SCHEDULE,
                target_metric="attack_defense_net",
                value=round(val, 4),
                mode="delta",
                confidence=ConfidenceTier.HIGH,
                sample_n=1,
                unit="km" if is_travel else "ratio",
                higher_is_better=not is_travel,
                evidence={"code": code, "raw_value": raw_v, "delta": round(val, 4)},
            )
        )

    bridge = (engine2_ml or {}).get("squad_readiness_bridge") or {}
    if bridge.get("available"):
        od = bridge.get("orthogonal_deltas") or {}
        for key, code, target, flip_sign, hib in (
            ("ml_attack_delta", "ML_SQUAD_ATTACK_READINESS", "expected_npxg_for", False, True),
            ("ml_defense_delta", "ML_SQUAD_DEFENSE_READINESS", "expected_npxg_against", True, False),
            ("ml_press_delta", "ML_SQUAD_PRESS_READINESS", "proxy_ppda", False, True),
            ("ml_gk_delta", "ML_GK_READINESS_DELTA", "gk_goals_prevented", False, True),
        ):
            raw_val = float(od.get(key, 0.0))
            val = -raw_val if flip_sign else raw_val
            if abs(val) >= 0.002:
                factors.append(
                    FactorContribution(
                        engine_id="engine2_ml_readiness",
                        factor_code=code,
                        domain=FactorDomain.GOALKEEPER if "GK" in code else FactorDomain.PHYSICAL,
                        target_metric=target,
                        value=round(val, 4),
                        mode="delta",
                        confidence=ConfidenceTier.HIGH,
                        sample_n=int(engine2_ml.get("train_outfield_rows", 0)),
                        unit="ratio",
                        higher_is_better=hib,
                        evidence={
                            "core_outfield_readiness": bridge.get("core_outfield_readiness"),
                            "gk_readiness": bridge.get("gk_readiness"),
                        },
                    )
                )
    return factors


def _load_tactical_runner() -> Optional[Callable[..., Dict[str, Any]]]:
    """Lazily resolve Engine 3 tactical runner when `src.engine.tactical` is installed (Phase 3)."""
    try:
        from src.engine.tactical import run_engine3_tactical  # type: ignore

        return run_engine3_tactical
    except ImportError:
        return None


class EngineCoordinator:
    """
    3-Pass Acyclic DAG Coordinator:
      - Pass 0: Independent Priors (Engine 1 V2.1, Engine 2 V2.1, Engine 2.5 ML)
      - Pass 1: Personnel + Environment -> Tactical Field State (Engine 3)
      - Pass 2: Tactical Field State -> Match Simulation + What-If Projections
    Guarantees zero circular imports, unified `cutoff_utc` anti-leakage propagation,
    and version-fingerprinted L3/L4 cache keys.
    """

    def __init__(
        self,
        conn,
        cfg: Dict[str, Any],
        corpus_conn=None,
        feature_cache: Optional[FeatureCacheStore] = None,
        model_cache: Optional[ModelCacheStore] = None,
        registry: Optional[EngineRegistry] = None,
        params_dir=None,
        param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.conn = conn
        self.cfg = cfg
        self.corpus_conn = corpus_conn
        self.feature_cache = feature_cache
        self.model_cache = model_cache
        self.registry = registry or get_default_engine_registry()
        self.params_dir = params_dir
        self._default_param_overrides = param_overrides
        self._team_key = str(cfg.get("team_key") or f"team_{cfg['fotmob_team_id']}")
        self._league_slug = str(cfg.get("fotmob_league_slug") or "league")
        self._param_bundle = resolve_engine_params(cfg, overrides=param_overrides, params_dir=params_dir)
        self._ver_fp = self.registry.version_fingerprint(param_fingerprint=self._param_bundle.bundle_fingerprint)
        self._corpus_panel_mem: Optional[pd.DataFrame] = None
        self._team_bundle_mem: Optional[Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]] = None
        self._engine1_mem: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _run_engine1_cached(self, eff_cfg: Dict[str, Any], ver_fp: str) -> Dict[str, Any]:
        """Cache pure deterministic V2.1 Engine 1 output by (team, ver_fp, db_fingerprint) with zero drift."""
        db_fp = compute_db_fingerprint(self.conn)
        e1_scope = f"e1_{self._team_key}_{int(eff_cfg.get('fotmob_team_id', 0))}_{ver_fp}"
        mem_key = (e1_scope, db_fp)
        cached = self._engine1_mem.get(mem_key)
        if cached is not None:
            return cached
        if self.model_cache is not None:
            disk_hit = self.model_cache.load_json_artifact(e1_scope, db_fp)
            if disk_hit is not None:
                self._engine1_mem[mem_key] = disk_hit
                return disk_hit
        result = run_engine1(self.conn, eff_cfg)
        if isinstance(result, dict) and not result.get("error"):
            self._engine1_mem[mem_key] = result
            if self.model_cache is not None:
                self.model_cache.save_json_artifact(e1_scope, db_fp, result)
        return result

    def get_corpus_panel(
        self,
        cutoff_utc: Optional[datetime] = None,
        eff_cfg: Optional[Dict[str, Any]] = None,
        ver_fp: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        if self.corpus_conn is None:
            return None
        use_ver = ver_fp or self._ver_fp
        use_cfg = eff_cfg if eff_cfg is not None else self.cfg
        c_cut = _resolve_cache_cutoff(self.corpus_conn, cutoff_utc)
        if c_cut is None and use_ver == self._ver_fp and self._corpus_panel_mem is not None:
            return self._corpus_panel_mem
        panel, _, _ = build_causal_feature_panel_bundle(
            self.corpus_conn,
            use_cfg,
            cutoff_utc=cutoff_utc if c_cut is not None else None,
            feature_cache=self.feature_cache,
            cache_scope=f"corpus_{self._league_slug}_{use_ver}",
        )
        if c_cut is None and use_ver == self._ver_fp:
            self._corpus_panel_mem = panel
        return panel

    def get_team_bundle(
        self,
        ref_utc: Optional[datetime] = None,
        eff_cfg: Optional[Dict[str, Any]] = None,
        ver_fp: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]:
        now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        use_ver = ver_fp or self._ver_fp
        use_cfg = eff_cfg if eff_cfg is not None else self.cfg
        t_cut = _resolve_cache_cutoff(self.conn, now_utc)
        if t_cut is None and use_ver == self._ver_fp and self._team_bundle_mem is not None:
            return self._team_bundle_mem
        bundle = build_causal_feature_panel_bundle(
            self.conn,
            use_cfg,
            cutoff_utc=now_utc if t_cut is not None else None,
            feature_cache=self.feature_cache,
            cache_scope=f"team_{self._team_key}_{use_ver}",
        )
        if t_cut is None and use_ver == self._ver_fp:
            self._team_bundle_mem = bundle
        return bundle

    def execute(
        self,
        request: EngineRequest,
        opponent_conn=None,
        review_opponent_conn=None,
    ) -> EngineRunSnapshot:
        """Execute Pass 0 -> Pass 1 -> Pass 2 deterministically and return an immutable EngineRunSnapshot."""
        # Validate DAG topology (raises ValueError on any cycle or stage inversion)
        ordered = self.registry.ordered_nodes()
        now_utc = (request.ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
        cutoff_utc = request.cutoff_utc.replace(tzinfo=None) if request.cutoff_utc is not None else None

        # Resolve per-request effective parameter bundle (4-tier scope + optional runtime shadow overrides)
        if request.param_overrides is not None:
            eff_bundle = resolve_engine_params(self.cfg, overrides=request.param_overrides, params_dir=self.params_dir)
        else:
            eff_bundle = self._param_bundle
        eff_ver_fp = self.registry.version_fingerprint(param_fingerprint=eff_bundle.bundle_fingerprint)
        eff_cfg = apply_engine1_prior_to_cfg(self.cfg, eff_bundle)
        sched_params = eff_bundle.for_engine("engine2_schedule_mod")
        ml_params = eff_bundle.for_engine("engine2_ml_readiness")
        player_ctx_params = eff_bundle.for_engine("engine_player_context")
        phys_rl_params = eff_bundle.for_engine("engine2_physical_rl")
        tact_params = eff_bundle.for_engine("engine3_tactical")
        sim_params = eff_bundle.for_engine("engine_simulation")

        active_caps: Set[str] = set()
        factors: List[FactorContribution] = []

        # === PASS 0: Independent Priors ===
        engine1 = self._run_engine1_cached(eff_cfg, eff_ver_fp)
        if isinstance(engine1, dict) and not engine1.get("error"):
            active_caps.update({"team.talent_v21", "players.nine_dims_v21", "team.five_channels_v21"})

        engine2 = run_engine2(self.conn, eff_cfg, ref_utc=now_utc)
        if isinstance(engine2, dict) and not engine2.get("error"):
            active_caps.update({"schedule.fatigue_v21", "players.workload_14d_v21"})

        team_bundle = self.get_team_bundle(ref_utc=cutoff_utc or now_utc, eff_cfg=eff_cfg, ver_fp=eff_ver_fp)
        corpus_panel = self.get_corpus_panel(cutoff_utc=cutoff_utc or now_utc, eff_cfg=eff_cfg, ver_fp=eff_ver_fp)

        engine2_ml = run_engine2_ml_readiness(
            self.conn,
            eff_cfg,
            corpus_conn=self.corpus_conn,
            ref_utc=cutoff_utc or now_utc,
            include_backtest=request.include_backtest,
            precomputed_corpus_panel=corpus_panel,
            precomputed_team_bundle=team_bundle,
            feature_cache=self.feature_cache,
            model_cache=self.model_cache,
            ml_params=ml_params,
            player_ctx_params=player_ctx_params,
            phys_rl_params=phys_rl_params,
        )
        if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
            active_caps.add("players.ml_readiness")
            if (engine2_ml.get("squad_readiness_bridge") or {}).get("available"):
                active_caps.add("squad.readiness_bridge")
            if (engine2_ml.get("effort_rl_summary") or {}).get("available"):
                active_caps.add("players.effort_model")
                active_caps.add("players.physical_rl_qbase")
                active_caps.add("players.counterfactual_freshness")

        physical_audit: Dict[str, Any] = {}
        if request.scenario in ("full_suite", "post_match"):
            physical_audit = build_causal_match_physical_audit(
                self.conn,
                eff_cfg,
                target_match_id=request.match_id,
                corpus_conn=self.corpus_conn,
                precomputed_corpus_panel=corpus_panel,
                precomputed_latest_team_bundle=team_bundle,
                feature_cache=self.feature_cache,
                model_cache=self.model_cache,
                ml_params=ml_params,
                player_ctx_params=player_ctx_params,
                phys_rl_params=phys_rl_params,
            )
            if isinstance(physical_audit, dict) and physical_audit.get("available"):
                active_caps.add("match.physical_audit")

        factors.extend(_extract_schedule_and_ml_factors(engine2, engine2_ml, schedule_params=sched_params))

        # === PASS 1: Personnel + Environment -> Tactical Field State (Engine 3) ===
        engine3_tactical: Dict[str, Any] = {"available": False, "reason": "engine3_not_loaded"}
        tactical_runner = _load_tactical_runner()
        if tactical_runner is not None:
            tact_res = tactical_runner(
                conn=self.conn,
                cfg=eff_cfg,
                request=request,
                engine1=engine1,
                engine2=engine2,
                engine2_ml=engine2_ml,
                opponent_conn=opponent_conn,
                review_opponent_conn=review_opponent_conn,
                corpus_conn=self.corpus_conn,
                tactical_params=tact_params,
            )
            if isinstance(tact_res, dict):
                engine3_tactical = tact_res.get("payload", tact_res)
                for cap in tact_res.get("capabilities", ()):
                    active_caps.add(str(cap))
                if ((engine3_tactical.get("projected_lineup") or {}).get("rl_rotation_governance") or {}).get("available"):
                    active_caps.add("tactical.rl_rotation_governance")
                for f_item in tact_res.get("factors", ()):
                    if isinstance(f_item, FactorContribution):
                        factors.append(f_item)

        # === PASS 2: Tactical Field State -> Match Simulation & What-If ===
        match_simulation: Dict[str, Any] = {}
        what_if_list: List[Dict[str, Any]] = []
        if request.scenario in ("full_suite", "pre_match"):
            match_simulation, sim_caps, sim_factors, what_if_list = self._run_pass2_simulation(
                request=request,
                engine1=engine1,
                engine2=engine2,
                engine2_ml=engine2_ml,
                engine3_tactical=engine3_tactical,
                cutoff_utc=cutoff_utc,
                eff_cfg=eff_cfg,
                schedule_params=sched_params,
                sim_params=sim_params,
                opponent_conn=opponent_conn,
            )
            active_caps.update(sim_caps)
            factors.extend(sim_factors)

        logger.info(
            "Coordinator finished scenario=%s team=%s engines=%d caps=%d factors=%d ver_fp=%s",
            request.scenario,
            self._team_key,
            len(ordered),
            len(active_caps),
            len(factors),
            eff_ver_fp,
        )

        # Attach active parameter pack hashes onto manifest metadata for full reproducibility
        m_map = self.registry.manifest_map()
        param_lineage = eff_bundle.lineage_by_engine
        for eid_m, m_dict in m_map.items():
            if eid_m in param_lineage:
                m_dict["active_param_pack_hash"] = str((param_lineage.get(eid_m) or {}).get("active_hash") or "")

        return EngineRunSnapshot(
            protocol_version=ENGINE_PROTOCOL_VERSION,
            team_key=self._team_key,
            scenario=request.scenario,
            as_of_utc=now_utc.isoformat() + "Z",
            cutoff_utc=(cutoff_utc.isoformat() + "Z") if cutoff_utc is not None else None,
            engine_version_fingerprint=eff_ver_fp,
            engine_manifests=freeze_payload(m_map),
            capabilities=frozenset(active_caps),
            factor_ledger=tuple(factors),
            engine1=freeze_payload(engine1),
            engine2=freeze_payload(engine2),
            engine2_ml=freeze_payload(engine2_ml),
            physical_audit=freeze_payload(physical_audit),
            engine3_tactical=freeze_payload(engine3_tactical),
            match_simulation=freeze_payload(match_simulation),
            what_if_scenarios=tuple(freeze_payload(w) for w in what_if_list),
            param_lineage=freeze_payload(param_lineage),
        )

    def _run_pass2_simulation(
        self,
        request: EngineRequest,
        engine1: Dict[str, Any],
        engine2: Dict[str, Any],
        engine2_ml: Dict[str, Any],
        engine3_tactical: Dict[str, Any],
        cutoff_utc: Optional[datetime],
        eff_cfg: Optional[Dict[str, Any]] = None,
        schedule_params: Optional[Dict[str, Any]] = None,
        sim_params: Optional[Dict[str, Any]] = None,
        opponent_conn=None,
    ) -> Tuple[Dict[str, Any], Set[str], List[FactorContribution], List[Dict[str, Any]]]:
        """Pure numeric Pass 2 projection combining E1 + E2/E2.5 + E3 into expectation, Poisson, MC15m, and What-If."""
        caps: Set[str] = set()
        sim_factors: List[FactorContribution] = []
        what_ifs: List[Dict[str, Any]] = []

        use_cfg = eff_cfg if eff_cfg is not None else self.cfg
        tid = int(use_cfg["fotmob_team_id"])
        store = StorageFacade(self.conn)
        df_m = (
            store.matches.get_team_matches_before(tid, cutoff_utc, ascending=True)
            if cutoff_utc is not None
            else store.matches.get_team_matches(tid, ascending=True)
        )
        valid_m = df_m[df_m["imputed_flag"] == 0].copy() if not df_m.empty else pd.DataFrame()
        baseline = compute_baseline_from_matches(valid_m, use_cfg)

        up = engine2.get("upcoming_schedule") or {}
        df_up = store.matches.get_upcoming_fixture(tid)
        up_row = df_up.iloc[0] if not df_up.empty else None
        up_opp_id = int(up_row["next_opponent_id"]) if (up_row is not None and pd.notna(up_row.get("next_opponent_id"))) else None

        # Merge baselines across team_conn, opponent_conn (cross-league!), and corpus_conn
        opp_map = store.baselines.get_opponent_map()
        for extra_conn in (opponent_conn, self.corpus_conn):
            if extra_conn is None or extra_conn is self.conn:
                continue
            try:
                for k_oid, v_info in StorageFacade(extra_conn).baselines.get_opponent_map().items():
                    opp_map.setdefault(int(k_oid), v_info)
            except Exception:
                pass

        if request.opponent_id is not None:
            opp_id = int(request.opponent_id)
        elif request.opponent_name:
            opp_id = None
            low_t = str(request.opponent_name).strip().lower()
            for oid_c, oinfo in opp_map.items():
                tn = str(oinfo.get("team_name") or "").strip().lower()
                if tn == low_t or low_t in tn:
                    opp_id = int(oid_c)
                    break
            if opp_id is None and up_row is not None and str(up_row.get("next_opponent_name") or "").strip().lower() == low_t:
                opp_id = up_opp_id
        else:
            opp_id = up_opp_id

        is_home = (
            bool(request.is_home)
            if request.is_home is not None
            else bool(up.get("next_is_home", up_row["next_is_home"] if up_row is not None else True))
        )
        opp_info = opp_map.get(int(opp_id)) if opp_id is not None else None

        ml_bridge = (engine2_ml or {}).get("squad_readiness_bridge")
        fatigue = _compute_schedule_fatigue_from_engine2(
            engine2,
            schedule_params=schedule_params,
            ml_bridge=ml_bridge,
        )

        tact_field = (engine3_tactical.get("tactical_field") or {}) if isinstance(engine3_tactical, dict) else {}
        tact_deltas = tact_field.get("tactical_deltas") or None
        env_ctx = (engine3_tactical.get("environment") or {}) if isinstance(engine3_tactical, dict) else {}
        env_deltas = env_ctx.get("environment_deltas") or None

        expectation = compute_match_expectation(
            baseline=baseline,
            opp_info=opp_info,
            is_home=bool(is_home),
            fatigue=fatigue,
            cfg=use_cfg,
            tactical_deltas=tact_deltas,
            env_deltas=env_deltas,
            sim_params=sim_params,
        )
        caps.add("simulation.match_expectation")

        # Resolve unified symmetric starting-GK shot-stopping p90
        gk_info = (tact_field.get("starting_goalkeepers") or {}) if isinstance(tact_field, dict) else {}
        our_gk_p90 = gk_info.get("our_gk_goals_prevented_p90")
        opp_gk_p90 = gk_info.get("opp_gk_goals_prevented_p90")
        ml_gk_delta = float(fatigue.get("ml_orthogonal_deltas", {}).get("ml_gk_delta", 0.0))

        hl = expectation["headline"]
        raw = expectation["raw_metrics"]
        scoreline = compute_poisson_scoreline_matrix(
            expected_npxg_for=float(hl["expected_npxg_for"]),
            expected_npxg_against=float(hl["expected_npxg_against"]),
            expected_finishing_edge=float(raw["finishing_edge"]),
            expected_gk_prevented=None if our_gk_p90 is not None else float(raw["gk_goals_prevented"]),
            our_gk_goals_prevented_p90=our_gk_p90,
            our_gk_ml_delta=ml_gk_delta,
            opp_gk_goals_prevented_p90=opp_gk_p90,
            sim_params=sim_params,
        )
        caps.add("simulation.scoreline_poisson")

        gk_audit = scoreline.get("gk_adjustment_audit") or {}
        if abs(float(gk_audit.get("opp_gk_lambda_delta", 0.0))) >= 0.01:
            sim_factors.append(
                FactorContribution(
                    engine_id="engine_simulation",
                    factor_code="OPP_STARTING_GK_SHOT_STOPPING",
                    domain=FactorDomain.GOALKEEPER,
                    target_metric="lambda_goals_for",
                    value=float(gk_audit["opp_gk_lambda_delta"]),
                    mode="delta",
                    confidence=ConfidenceTier.MEDIUM,
                    sample_n=int(gk_info.get("opp_gk_matches", 0)),
                    unit="goals",
                    higher_is_better=True,
                    evidence={
                        "opp_gk_name": gk_info.get("opp_gk_name"),
                        "opp_gk_goals_prevented_p90": opp_gk_p90,
                    },
                )
            )

        tempo_for = tact_field.get("our_tempo_weights_15m")
        tempo_ag = tact_field.get("opp_tempo_weights_15m")
        mc_15m = compute_mc_timeline_15m(
            lam_for=float(scoreline["lambda_goals_for"]),
            lam_ag=float(scoreline["lambda_goals_against"]),
            our_tempo_weights=tempo_for,
            opp_tempo_weights=tempo_ag,
        )
        caps.add("simulation.mc_timeline_15m")

        # Automatic + custom What-If scenarios reusing Pass 0 priors cleanly
        what_if_specs: List[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        if isinstance(engine3_tactical, dict) and engine3_tactical.get("what_if_candidates"):
            for cand in engine3_tactical["what_if_candidates"]:
                what_if_specs.append(
                    (
                        str(cand.get("scenario_code", "ALT_SCENARIO")),
                        cand.get("tactical_deltas") or (tact_deltas or {}),
                        cand.get("env_deltas") or (env_deltas or {}),
                        cand.get("meta") or {},
                    )
                )
        if request.tactical_overrides is not None:
            ov: TacticalOverrides = request.tactical_overrides
            ov_tact = dict(tact_deltas or {})
            ov_env = dict(env_deltas or {})
            if ov.formation:
                proj_form = str(((engine3_tactical or {}).get("tactical_field") or {}).get("projected_our_formation") or "").strip()
                ov_f = str(ov.formation).strip()
                if ov_f and proj_form and ov_f != proj_form:
                    proj_lead = proj_form.split("-")[0]
                    ov_lead = ov_f.split("-")[0]
                    shift = 0.03 if proj_lead != ov_lead else 0.015
                    ov_tact["attack_mod"] = round(min(1.12, max(0.88, float(ov_tact.get("attack_mod", 1.0)) + shift)), 4)
                    ov_tact["defense_mod"] = round(min(1.12, max(0.88, float(ov_tact.get("defense_mod", 1.0)) + shift)), 4)
            if ov.intensity_override is not None:
                ov_env["intensity_mod"] = float(ov.intensity_override)
                if "our_residual_intensity_mod" in ov_env:
                    ov_env["our_residual_intensity_mod"] = float(ov.intensity_override)
            elif ov.rest_players:
                has_lineup_proj = bool(((engine3_tactical or {}).get("projected_lineup") or {}).get("available"))
                if not has_lineup_proj:
                    # Fallback only when lineup_projector did not already apply exact replacement counterfactual
                    ov_env["intensity_mod"] = max(0.90, float(ov_env.get("intensity_mod", 1.0)) - 0.025 * len(ov.rest_players))
            what_if_specs.insert(
                0,
                (
                    ov.label_code,
                    ov_tact,
                    ov_env,
                    {"formation": ov.formation, "rest_players": list(ov.rest_players), "custom": True},
                ),
            )

        base_win = float(scoreline["outcome_probs"]["win_pct"])
        base_xgf = float(hl["expected_npxg_for"])
        base_xga = float(hl["expected_npxg_against"])
        for sc_code, w_td, w_ed, w_meta in what_if_specs:
            w_exp = compute_match_expectation(
                baseline=baseline,
                opp_info=opp_info,
                is_home=bool(is_home),
                fatigue=fatigue,
                cfg=use_cfg,
                tactical_deltas=w_td,
                env_deltas=w_ed,
                sim_params=sim_params,
            )
            w_hl = w_exp["headline"]
            w_raw = w_exp["raw_metrics"]
            w_sc = compute_poisson_scoreline_matrix(
                expected_npxg_for=float(w_hl["expected_npxg_for"]),
                expected_npxg_against=float(w_hl["expected_npxg_against"]),
                expected_finishing_edge=float(w_raw["finishing_edge"]),
                expected_gk_prevented=None if our_gk_p90 is not None else float(w_raw["gk_goals_prevented"]),
                our_gk_goals_prevented_p90=our_gk_p90,
                our_gk_ml_delta=ml_gk_delta,
                opp_gk_goals_prevented_p90=opp_gk_p90,
                sim_params=sim_params,
            )
            what_ifs.append(
                {
                    "scenario_code": sc_code,
                    "meta": w_meta,
                    "expected_npxg_for": w_hl["expected_npxg_for"],
                    "expected_npxg_against": w_hl["expected_npxg_against"],
                    "delta_npxg_for": round(float(w_hl["expected_npxg_for"]) - base_xgf, 2),
                    "delta_npxg_against": round(float(w_hl["expected_npxg_against"]) - base_xga, 2),
                    "win_pct": w_sc["outcome_probs"]["win_pct"],
                    "draw_pct": w_sc["outcome_probs"]["draw_pct"],
                    "loss_pct": w_sc["outcome_probs"]["loss_pct"],
                    "delta_win_pct": round(float(w_sc["outcome_probs"]["win_pct"]) - base_win, 1),
                    "top_scoreline": w_sc["top_scorelines"][0]["score"] if w_sc.get("top_scorelines") else "1-1",
                }
            )
        if what_ifs:
            caps.add("simulation.what_if")

        sim_payload = {
            "baseline": baseline,
            "expectation": expectation,
            "scoreline": scoreline,
            "mc_timeline_15m": mc_15m,
        }
        return sim_payload, caps, sim_factors, what_ifs
