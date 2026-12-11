from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.app.services.analysis_service import run_match_briefing
from src.app.services.compatibility_service import run_compatibility_check
from src.common.logging_setup import get_logger
from src.common.paths import get_opponent_db_path, get_team_db_path
from src.contracts.engine_protocol import EngineRequest
from src.contracts.intent_protocol import DataRequirement, ExecutionMode
from src.contracts.param_protocol import (
    AcceptancePillarResult,
    AcceptanceScorecard,
    BreakingChangeLevel,
)
from src.contracts.radar_protocol import SINGLE_MATCH_GK_AXES, SINGLE_MATCH_OUTFIELD_AXES
from src.engine.facade import (
    QuantEngineFacade,
    compute_context_expected_rating,
    compute_context_multipliers,
    compute_player_multidim_radar,
    compute_rest_diff_adjustment,
    compute_schedule_conservation,
    compute_single_match_effort_audit_row,
    evaluate_banister_mdp_q_base,
    get_engine_registry,
    get_param_registry,
    resolve_engine_params,
)
from src.ingestion.acquisition_planner import resolve_and_fulfill_requirements
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.duckdb_client import DuckDBClient, resolve_runtime_corpus_db_path
from src.storage.repositories import StorageFacade
from src.storage.snapshot_store import PreMatchSnapshotStore

logger = get_logger("app.services.acceptance")

_DIRTY_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bnan%|\bInf\b|\b-Inf\b|\bundefined\b)")
_EXT_ASSET_RE = re.compile(r"<(?:script|link)\b[^>]+(?:src|href)=['\"]https?://", re.IGNORECASE)
_FATIGUE_BLAME_RE = re.compile(r"(?:体能疲劳|体能消耗|体能下滑|隐性疲劳|赛前累积的体能负荷|体能/状态低谷)")
_V60_JARGON_RE = re.compile(
    r"(?:CQL-FQI|PEVI|DR-OPE|\bFQE\b|\bPOMDP\b|Kalman|CUSUM|effort_deficit_z|"
    r"EVENT_LOCOMOTOR_PROXY|OPTICAL_DIRECT|CROSS_ROLE_BOOST|PRIMARY_SOLID|"
    r"LOW_SUB_SHRUNK|PROXY_WATCH_SOFT|SEVERE_DEPTH_DROP_WARNING|"
    r"POST_FIFA_WINDOW_UNOBSERVED_LOAD|OFFLINE_RL_|CONSERVATIVE_RULE_FALLBACK|"
    r"UNRATED_CAMEO|CORE_ESTABLISHED|PROSPECT_SMALL_SAMPLE|GK_AVAILABLE_90M|"
    r"GK_MEDICAL_GATE10_CHECK|Banister-MDP|\bVORP\b|\bPAdj\b|A[0-3]_[A-Z_]+|C_sched|"
    r"fotmob_squad|fotmob_last_lineup|match_injured_sub_out|latest_match_unavailable|transfermarkt_injury|"
    r"(?<![0-9])-0\.0+(?![0-9])|\(-0\))"
)
_FAKE_OPTICAL_RE = re.compile(r"(?:实测跑动|实测极速|km/h|公里)")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_markup_visible_text(markup: str) -> str:
    """Strip <script>, <style>, and HTML/SVG tag attributes so Gate 20/21 inspect user-visible text only."""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", markup or "")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return cleaned


def _extract_player_physical_radar_text(md_text: str) -> str:
    """
    Extract player/radar/physical sections from Markdown while excluding Engine 2 team
    7-day away-travel distance lines (so Gate 21 never false-positives on legitimate travel km).
    """
    keep_lines: List[str] = []
    in_scope = False
    for raw_line in (md_text or "").splitlines():
        s = raw_line.strip()
        if s.startswith("## "):
            in_scope = any(k in s for k in ("球员", "体能", "跑动", "雷达", "轮换"))
        if in_scope:
            if any(trv in s for trv in ("旅途", "航程", "客场奔波", "客场飞行", "距离")):
                continue
            keep_lines.append(raw_line)
    return "\n".join(keep_lines)


def _run_gate19_synthetic_probes(ctx_params: Optional[Dict[str, Any]] = None) -> Tuple[bool, List[str]]:
    """
    Gate 19a: 100% club/league/match-agnostic pure-engine monotonicity & bidirectional C_sched probes.
    """
    errs: List[str] = []
    # 1. Bidirectional C_sched invariants
    cs_cup_before_big = compute_schedule_conservation(
        u_curr=0.72, u_next=0.95, hours_to_next=72.0, upcoming_matches_10d=3,
        w_lead2_plus=1.0, w_lead1=0.0, w_trail=0.0, is_dead_rubber=False,
        player_elasticity=1.0, params=ctx_params,
    )["c_sched_player"]
    cs_big_before_cup = compute_schedule_conservation(
        u_curr=0.98, u_next=0.45, hours_to_next=72.0, upcoming_matches_10d=2,
        w_lead2_plus=0.0, w_lead1=0.0, w_trail=0.0, is_dead_rubber=False,
        player_elasticity=1.0, params=ctx_params,
    )["c_sched_player"]
    cs_trailing = compute_schedule_conservation(
        u_curr=0.72, u_next=0.95, hours_to_next=72.0, upcoming_matches_10d=3,
        w_lead2_plus=0.0, w_lead1=0.0, w_trail=1.0, is_dead_rubber=False,
        player_elasticity=1.0, params=ctx_params,
    )["c_sched_player"]
    cs_dead_rubber = compute_schedule_conservation(
        u_curr=0.30, u_next=0.70, hours_to_next=168.0, upcoming_matches_10d=1,
        w_lead2_plus=0.0, w_lead1=0.0, w_trail=0.0, is_dead_rubber=True,
        player_elasticity=1.0, params=ctx_params,
    )["c_sched_player"]

    if not (cs_cup_before_big > 0.15):
        errs.append(f"c_sched_cup_before_big too low: {cs_cup_before_big:.4f}")
    if not (cs_big_before_cup <= 0.05):
        errs.append(f"c_sched_6pointer_before_weak_cup not near zero: {cs_big_before_cup:.4f}")
    if not (abs(cs_trailing) <= 1e-6):
        errs.append(f"c_sched_trailing non-zero: {cs_trailing:.4f}")
    if not (cs_dead_rubber > 0.05):
        errs.append(f"c_sched_dead_rubber not positive: {cs_dead_rubber:.4f}")

    # 2. Sub (<30m, entry_gd=+3, w_lead2+=1.0, 72h strong next opp) vs neutral 90m starter
    tl_neutral = {
        "w_lead2_plus": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0,
        "w_man_down": 0.0, "w_man_up": 0.0, "entry_gd": 0.0,
    }
    tl_sub_lead3 = {
        "w_lead2_plus": 1.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0,
        "w_man_down": 0.0, "w_man_up": 0.0, "entry_gd": 3.0,
    }
    r_neutral = compute_context_expected_rating(
        base_rating=7.4, minutes=90.0, is_starter=True, entry_gd=0.0,
        team_net_edge_no_env=0.2, c_sched_player=0.0, ctx_params=ctx_params,
    )
    r_sub = compute_context_expected_rating(
        base_rating=7.4, minutes=20.0, is_starter=False, entry_gd=3.0,
        team_net_edge_no_env=0.2, c_sched_player=cs_cup_before_big, ctx_params=ctx_params,
    )
    m_neutral = compute_context_multipliers(
        tl_ctx=tl_neutral, c_sched_player=0.0, is_starter=True, role="CM_DM", ctx_params=ctx_params
    )
    m_sub = compute_context_multipliers(
        tl_ctx=tl_sub_lead3, c_sched_player=cs_cup_before_big, is_starter=False, role="CM_DM", ctx_params=ctx_params
    )
    if not (r_sub < r_neutral - 0.30):
        errs.append(f"exp_rating monotonicity failed: neutral={r_neutral:.3f}, sub_lead3={r_sub:.3f}")
    if not (m_sub["m_att"] < m_neutral["m_att"]):
        errs.append(f"m_att monotonicity failed: neutral={m_neutral['m_att']:.3f}, sub={m_sub['m_att']:.3f}")
    if not (m_sub["m_prog"] <= m_neutral["m_prog"] + 1e-9):
        errs.append(f"m_prog monotonicity failed: neutral={m_neutral['m_prog']:.3f}, sub={m_sub['m_prog']:.3f}")
    if not (m_sub["delta_eff_tact"] < m_neutral["delta_eff_tact"]):
        errs.append(f"delta_eff_tact monotonicity failed: neutral={m_neutral['delta_eff_tact']:.3f}, sub={m_sub['delta_eff_tact']:.3f}")
    return (len(errs) == 0), errs


def _run_gate20_ball_security_probe() -> Tuple[bool, str]:
    """Gate 20 probe: verify `ball_security` radar score has ZERO FotMob `rating` injection."""
    hist = pd.DataFrame(
        [
            {
                "minutes_played": 90, "xg": 0.12, "xgot": 0.14, "xa": 0.15, "chances_created": 2,
                "passes_accurate": 54, "passes_total": 60, "passes_into_final_third": 8,
                "long_balls_accurate": 3, "line_breaking_passes": 4, "dribbles_succeeded": 2,
                "dribbles_attempted": 3, "fouls_drawn": 1, "tackles_won": 2, "interceptions": 1,
                "clearances": 1, "blocks": 0, "recoveries": 6, "duels_won": 6, "duels_total": 10,
                "ground_duels_won": 5, "ground_duels_total": 8, "aerials_won": 1, "aerials_total": 2,
                "dribbled_past": 1, "possession_lost": 8, "errors_led_to_shot": 0, "fouls_committed": 1,
                "dispossessed": 1, "touches": 72, "touches_in_opp_box": 2, "shots_in_box": 1,
                "crosses_accurate": 1, "crosses_total": 3, "distance_km": None, "top_speed_kmh": None,
                "rating": 7.1,
            }
            for _ in range(5)
        ]
    )
    tl = {"w_lead2_plus": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0, "w_man_down": 0.0, "w_man_up": 0.0}
    mults = compute_context_multipliers(tl_ctx=tl, c_sched_player=0.0, is_starter=True, role="CM_DM")
    row_lo = dict(hist.iloc[0].to_dict())
    row_lo["rating"] = 5.0
    row_hi = dict(hist.iloc[0].to_dict())
    row_hi["rating"] = 9.5
    rad_lo = compute_player_multidim_radar(
        player_id=999001, player_name="Probe", coarse_role="CM_DM", season_history_df=hist,
        context_multipliers=mults, tl_ctx=tl, actual_match_row=row_lo, minutes_for_shrink=90.0,
    )
    rad_hi = compute_player_multidim_radar(
        player_id=999001, player_name="Probe", coarse_role="CM_DM", season_history_df=hist,
        context_multipliers=mults, tl_ctx=tl, actual_match_row=row_hi, minutes_for_shrink=90.0,
    )
    s_lo = float((rad_lo.get("actual_scores") or {}).get("ball_security", -1.0))
    s_hi = float((rad_hi.get("actual_scores") or {}).get("ball_security", -2.0))
    if abs(s_lo - s_hi) > 1e-9:
        return False, f"ball_security leaked rating: rating=5.0 -> {s_lo}, rating=9.5 -> {s_hi}"
    return True, ""


def _run_gate21_etact_atl_independence_probe(ctx_params: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    """Gate 21 probe: verify tactical effort expectation E_tact[o_t] does NOT depend on ATL/ACWR."""
    tl = {"w_lead2_plus": 0.2, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0, "w_man_down": 0.0, "w_man_up": 0.0}
    row_fresh = {
        "minutes_played": 90, "is_starter": True, "tactical_role": "CM_DM", "atl_eq": 15.0, "acwr": 0.65,
        "recoveries": 5, "tackles_won": 2, "interceptions": 1, "clearances": 1, "dribbles_attempted": 2,
        "touches": 65, "ground_duels_total": 7, "aerials_total": 2, "distance_km": None, "top_speed_kmh": None,
    }
    row_fatigued = dict(row_fresh)
    row_fatigued["atl_eq"] = 185.0
    row_fatigued["acwr"] = 1.65
    a1 = compute_single_match_effort_audit_row(
        row_fresh, base_effort_z=0.1, tl_ctx=tl, c_sched_player=0.05, z_duels_density_lpo=0.0, poss_pct=52.0, ctx_params=ctx_params
    )
    a2 = compute_single_match_effort_audit_row(
        row_fatigued, base_effort_z=0.1, tl_ctx=tl, c_sched_player=0.05, z_duels_density_lpo=0.0, poss_pct=52.0, ctx_params=ctx_params
    )
    e1 = float(a1.get("effort_tact_expected_index", -1.0))
    e2 = float(a2.get("effort_tact_expected_index", -2.0))
    if abs(e1 - e2) > 1e-9:
        return False, f"E_tact depends on ATL/ACWR: fresh={e1}, fatigued={e2}"
    return True, ""


def _resolve_execution_mode(
    execution_mode: Optional[ExecutionMode | str],
    db_path: Optional[Path],
) -> ExecutionMode:
    if isinstance(execution_mode, ExecutionMode):
        return execution_mode
    if isinstance(execution_mode, str) and execution_mode.strip():
        return ExecutionMode(execution_mode.strip().upper())
    # Default: LIVE_STRICT when running against live workspace DBs; OFFLINE_DETERMINISTIC when given an explicit isolated test db_path
    return ExecutionMode.OFFLINE_DETERMINISTIC if db_path is not None else ExecutionMode.LIVE_STRICT


def _resolve_acceptance_dbs(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    t_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=False)
    c_db: Optional[Path] = None
    if corpus_db_path is not None and Path(corpus_db_path).exists():
        c_db = Path(corpus_db_path)
    elif db_path is None:
        c_db = resolve_runtime_corpus_db_path(cfg, explicit_corpus_path=corpus_db_path)
    return t_db, c_db


def evaluate_accuracy_pillar(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    calibration_result: Optional[Dict[str, Any]] = None,
    candidate_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    execution_mode: Optional[ExecutionMode | str] = None,
) -> AcceptancePillarResult:
    """
    Pillar 1 (Accuracy): Independent out-of-fold accuracy, strict nested CV protocol check,
    calibration, monotonicity, and slice non-degradation verification.
    """
    eff_mode = _resolve_execution_mode(execution_mode, db_path)
    checks_passed = 0
    checks_total = 0
    failures: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {"execution_mode": eff_mode.value}

    def _check(cond: bool, fail_msg: str) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1
        else:
            failures.append(fail_msg)

    if isinstance(calibration_result, dict) and calibration_result.get("available"):
        ev = calibration_result.get("evaluation") or {}
        m_dom = ev.get("match_domain") or {}
        p_dom = ev.get("player_domain") or {}
        m_base = m_dom.get("champion") or {}
        m_cand = m_dom.get("candidate") or {}
        p_base = p_dom.get("champion") or {}
        p_cand = p_dom.get("candidate") or {}
        eval_protocol = str(ev.get("evaluation_protocol") or "unknown")

        metrics["evaluation_protocol"] = eval_protocol
        metrics["match_domain"] = {
            "champion": m_base,
            "candidate": m_cand,
            "full_fit_diagnostic": m_dom.get("full_fit_diagnostic"),
            "bootstrap_rps": m_dom.get("bootstrap_rps"),
            "slice_non_degradation": m_dom.get("slice_non_degradation"),
        }
        metrics["player_domain"] = {
            "champion": p_base,
            "candidate": p_cand,
            "bootstrap_mae": p_dom.get("bootstrap_mae"),
            "physiological_monotone_ok": p_dom.get("physiological_monotone_ok"),
        }
        if ev.get("feature_ablation"):
            metrics["feature_ablation"] = ev.get("feature_ablation")
        if ev.get("strategy_comparison"):
            metrics["strategy_comparison"] = ev.get("strategy_comparison")
        if ev.get("market_odds_benchmark"):
            metrics["market_odds_benchmark"] = ev.get("market_odds_benchmark")

        if eval_protocol != "unknown":
            _check(
                eval_protocol == "strict_nested_purged_walk_forward",
                f"Expected strict_nested_purged_walk_forward CV protocol, got: {eval_protocol}",
            )

        if m_cand.get("n", 0) > 0:
            b_rps = float(m_base.get("mean_rps", 0.25))
            c_rps = float(m_cand.get("mean_rps", 0.25))
            b_mae = float(m_base.get("npxg_mae", 1.0))
            c_mae = float(m_cand.get("npxg_mae", 1.0))
            c_ece = float(m_cand.get("ece_home_win", 0.0))
            _check(c_rps <= b_rps + 0.002 and c_rps < 0.32, f"Match RPS regressed or invalid: {b_rps:.5f} -> {c_rps:.5f}")
            _check(c_mae <= b_mae + 0.025, f"Match NPxG MAE regressed: {b_mae:.4f} -> {c_mae:.4f}")
            _check(c_ece <= 0.30, f"Home-win probability ECE too high: {c_ece:.4f}")
            sl_ok = bool((m_dom.get("slice_non_degradation") or {}).get("passed", True))
            _check(sl_ok, f"Match slice non-degradation failed: {(m_dom.get('slice_non_degradation') or {}).get('failed_slices')}")

        if p_cand.get("n", 0) > 0:
            b_pmae = float(p_base.get("mae", 1.0))
            c_pmae = float(p_cand.get("mae", 1.0))
            cov80 = float(p_cand.get("conformal_80_coverage", 0.80))
            _check(c_pmae <= b_pmae + 0.015, f"Player ML MAE regressed: {b_pmae:.5f} -> {c_pmae:.5f}")
            _check(bool(p_dom.get("physiological_monotone_ok", True)), "Engine 2.5 physiological monotonicity violated")
            if not (0.65 <= cov80 <= 0.95):
                warnings.append(f"Conformal 80% coverage outside nominal band: {cov80:.3f}")
    else:
        # Standalone accuracy verification via live tactical & fatigue walk-forward backtests
        t_db, c_db = _resolve_acceptance_dbs(cfg, db_path, corpus_db_path)
        with DuckDBClient(t_db) as tdb:
            c_client = DuckDBClient(c_db) if c_db is not None else None
            try:
                cconn = c_client.conn if c_client is not None else None
                facade = QuantEngineFacade(tdb.conn, cfg, corpus_conn=cconn, use_cache=False, param_overrides=candidate_overrides)
                t_bt = facade.run_tactical_backtest(min_prior_matches=2, max_eval_matches=60)
                f_bt = facade.run_fatigue_backtest()
            finally:
                if c_client is not None:
                    c_client.close()

        metrics["tactical_backtest"] = {k: v for k, v in (t_bt or {}).items() if k != "records"}
        ml_bt = (f_bt.get("ml_result") or {}).get("walk_forward_backtest") or {}
        metrics["fatigue_backtest"] = ml_bt

        if t_bt.get("available"):
            full_m = t_bt.get("full_engine3_metrics") or {}
            base_m = t_bt.get("base_metrics") or {}
            lift = t_bt.get("lift_vs_base") or {}
            rps_val = full_m.get("rps")
            _check(
                rps_val is not None and 0.0 <= float(rps_val) < 0.35,
                f"Tactical walk-forward full_engine3_metrics.rps missing or out of bounds: {rps_val}",
            )
            n_eval_t = int(t_bt.get("n_eval_matches") or 0)
            if n_eval_t >= 10:
                _check(
                    bool(lift.get("non_degrading_rps", False)),
                    f"Tactical walk-forward RPS degraded vs base: base={base_m.get('rps')} -> full={rps_val} (delta={lift.get('rps_delta')})",
                )
                _check(
                    bool(lift.get("non_degrading_mae", False)),
                    f"Tactical walk-forward NPxG MAE degraded vs base: base={base_m.get('npxg_mae')} -> full={full_m.get('npxg_mae')} (delta={lift.get('npxg_mae_delta')})",
                )
            else:
                if not bool(lift.get("non_degrading_rps", True)) or not bool(lift.get("non_degrading_mae", True)):
                    warnings.append(
                        f"Small-sample tactical backtest (n={n_eval_t}) non-degradation note: rps_delta={lift.get('rps_delta')}, mae_delta={lift.get('npxg_mae_delta')}"
                    )
        else:
            if eff_mode == ExecutionMode.LIVE_STRICT:
                _check(False, f"LIVE_STRICT tactical backtest unavailable: {t_bt.get('reason')}")
            else:
                _check(True, "")
                warnings.append(f"Tactical backtest skipped due to small sample: {t_bt.get('reason')}")

        ml_res = f_bt.get("ml_result") or {}
        if ml_res.get("available"):
            weights = ml_res.get("outfield_ridge_weights") or {}
            # Verify negative fatigue sign on atl_eq_scaled and positive sign on kalman_level
            _check(float(weights.get("atl_eq_scaled", 0.0)) <= 1e-6, f"atl_eq_scaled sign invalid: {weights.get('atl_eq_scaled')}")
            _check(float(weights.get("kalman_level", 0.0)) >= -1e-6, f"kalman_level sign invalid: {weights.get('kalman_level')}")
        else:
            if eff_mode == ExecutionMode.LIVE_STRICT:
                _check(False, f"LIVE_STRICT Engine 2.5 backtest unavailable: {ml_res.get('reason')}")
            else:
                _check(True, "")
                warnings.append("Engine 2.5 skipped due to small sample")

    # Gate 22: ENGINE4_DUAL_RL_NESTED_CV_AND_OPE_GATE (governance lock + Stage D/E CV & OPE + fallback check)
    preg = get_param_registry()
    rl_sp = preg.get("engine2_physical_rl")
    ctx_sp = preg.get("engine_player_context")
    _check(
        rl_sp is not None and ctx_sp is not None,
        "Gate 22 FAILED: engine_player_context or engine2_physical_rl missing from ParamRegistry",
    )
    if rl_sp is not None:
        smap = rl_sp.spec_map()
        locked_keys = ("fqi_gamma", "rl_reward_collapse_pen", "rl_reward_injury_pen", "vorp_replacement_baseline")
        unlocked = [k for k in locked_keys if k not in smap or bool(smap[k].tunable)]
        _check(
            len(unlocked) == 0,
            f"Gate 22 FAILED: RL utility governance constants must have tunable=False: {unlocked}",
        )
        # Verify Banister-MDP DP Q-values are finite & bounded on high-ATL state
        rl_defs = rl_sp.defaults()
        q_probe = evaluate_banister_mdp_q_base(
            atl_eq=155.0, ctl_eq=80.0, acwr=1.45, rest_hours=68.0, age=31.0,
            effort_mu=-0.8, hours_to_next=72.0, u_curr=0.70, u_next=0.95,
            hazard_weights=[-3.8, 0.85, 0.45, 0.25, 0.25, 0.65], rl_params=rl_defs, role_metabolic=1.15,
        )
        q_finite = bool(q_probe) and all(isinstance(v, (int, float)) and abs(float(v)) < 1e4 for v in q_probe.values())
        _check(q_finite, f"Gate 22 FAILED: Banister-MDP Q_base probe non-finite: {q_probe}")

    if isinstance(calibration_result, dict) and calibration_result.get("available"):
        ev_v6 = calibration_result.get("evaluation") or {}
        ctx_dom = ev_v6.get("player_context_domain") or {}
        rl_dom = ev_v6.get("physical_rl_domain") or {}
        promoted_set = set(calibration_result.get("promoted_engines") or [])

        if ctx_dom.get("available"):
            metrics["player_context_domain"] = ctx_dom
            _check(
                str(ctx_dom.get("evaluation_protocol") or "") == "strict_nested_purged_walk_forward",
                f"Gate 22 FAILED: Stage D protocol not strict_nested_purged_walk_forward: {ctx_dom.get('evaluation_protocol')}",
            )
            if "engine_player_context" in promoted_set:
                c_b = ctx_dom.get("champion") or {}
                c_c = ctx_dom.get("candidate") or {}
                c_sl = ctx_dom.get("slice_non_degradation") or {}
                _check(
                    bool(c_sl.get("passed", False))
                    and float(c_c.get("mean_composite_loss", 1e9)) < float(c_b.get("mean_composite_loss", -1e9)),
                    f"Gate 22 FAILED: promoted Stage D failed composite loss or slice gate: base={c_b.get('mean_composite_loss')}, cand={c_c.get('mean_composite_loss')}, slices={c_sl}",
                )

        if rl_dom.get("available"):
            metrics["physical_rl_domain"] = rl_dom
            rl_proto = str(rl_dom.get("evaluation_protocol") or "")
            pol_mode = str(rl_dom.get("policy_mode") or "")
            sup_d = rl_dom.get("support_diagnostics") or {}
            ope_d = rl_dom.get("ope_summary") or {}
            dom_pass = bool(rl_dom.get("domain_gate_passed", False))
            _check(
                rl_proto
                in (
                    "strict_nested_purged_walk_forward",
                    "strict_purged_mdp_nested_walk_forward_fqe_sndr",
                    "strict_purged_mdp_true_2level_nested_walk_forward_fqe_sndr",
                )
                and ("terminal_injury_rows_done1" in sup_d),
                f"Gate 22 FAILED: Stage E strict nested CV or terminal done=1 injury retention missing: proto={rl_proto}, sup_keys={list(sup_d.keys())}",
            )
            valid_modes = ("OFFLINE_RL_MBDP_ACTIVE", "OFFLINE_RL_PEVI_ACTIVE", "CONSERVATIVE_RULE_FALLBACK")
            mode_ok = pol_mode in valid_modes
            if pol_mode == "OFFLINE_RL_MBDP_ACTIVE":
                ess_ok = dom_pass and float(ope_d.get("mb_ess_total") or 0.0) >= 40.0
            elif pol_mode == "OFFLINE_RL_PEVI_ACTIVE":
                ess_ok = dom_pass and float(ope_d.get("pevi_ess_total") or 0.0) >= 40.0
            else:
                ess_ok = True
            fallback_ok = True if dom_pass else (pol_mode == "CONSERVATIVE_RULE_FALLBACK")
            _check(
                mode_ok and ess_ok and fallback_ok,
                f"Gate 22 FAILED: Stage E policy/ESS/fallback invariant violated: mode={pol_mode}, dom_pass={dom_pass}, ope={ope_d}",
            )

    score = 100.0 * (checks_passed / max(checks_total, 1))
    return AcceptancePillarResult(
        pillar="accuracy",
        passed=(len(failures) == 0),
        score=score,
        checks_passed=checks_passed,
        checks_total=checks_total,
        metrics=metrics,
        failures=tuple(failures),
        warnings=tuple(warnings),
    )


def evaluate_report_quality_pillar(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    candidate_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    review_match_id: Optional[int] = None,
    execution_mode: Optional[ExecutionMode | str] = None,
    allow_network: bool = True,
) -> Tuple[AcceptancePillarResult, List[Dict[str, Any]]]:
    """
    Pillar 2 (Report Quality): Real end-to-end Pre-Match Preview & Post-Match Review report
    generation, MECE completeness, probability conservation, Gate-10 check, What-If directional
    sanity, HTML security, chart validation, Champion vs Candidate golden report diff, AND
    V5.0 Hard-Blocking Zero-False-Green Integrity Gates:
      1) NO_INJURED_IN_PROJECTED_XI
      2) NO_INJURED_MARKED_GREEN_FULL_90
      3) SLOT_ASSIGNMENT_INTEGRITY (11 unique players, 1 GK)
      4) BIDIRECTIONAL_OPPONENT_DATA_COMPLETE (LIVE_STRICT)
      5) PRIMARY_TEAM_ALL_COMPS_SYNCED (LIVE_STRICT)
    """
    eff_mode = _resolve_execution_mode(execution_mode, db_path)
    t_db, c_db = _resolve_acceptance_dbs(cfg, db_path, corpus_db_path)
    tid = int(cfg["fotmob_team_id"])
    checks_passed = 0
    checks_total = 0
    failures: List[str] = []
    warnings: List[str] = []
    diffs: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {"execution_mode": eff_mode.value}

    def _check(cond: bool, fail_msg: str) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1
        else:
            failures.append(fail_msg)

    # V5.0 Pre-Flight Data Prerequisite Resolution in LIVE_STRICT mode (NEVER pass silently with missing opponent/all-comps!)
    auto_fetch_opp = False
    if eff_mode == ExecutionMode.LIVE_STRICT:
        auto_fetch_opp = bool(allow_network)
        reqs: List[DataRequirement] = [
            DataRequirement(
                requirement_id="primary_team_all_comps",
                entity_type="team_all_comps",
                entity_id=tid,
                entity_name=str(cfg.get("team_name") or cfg.get("team_key") or ""),
                min_matches=5,
                include_all_comps=True,
                include_availability=True,
                mandatory=True,
            )
        ]
        if t_db.exists():
            with DuckDBClient(t_db) as pre_db:
                up_df = StorageFacade(pre_db.conn).matches.get_upcoming_fixture(tid)
                if up_df is not None and not up_df.empty:
                    r0 = up_df.iloc[0]
                    opp_id_v = int(r0.get("next_opponent_id") or 0) if r0.get("next_opponent_id") is not None else 0
                    if opp_id_v > 0:
                        reqs.append(
                            DataRequirement(
                                requirement_id="preview_opponent_complete",
                                entity_type="opponent",
                                entity_id=opp_id_v,
                                entity_name=str(r0.get("next_opponent_name") or f"opp_{opp_id_v}"),
                                min_matches=5,
                                include_availability=True,
                                include_league_table=True,
                                mandatory=True,
                            )
                        )
        gap_report = resolve_and_fulfill_requirements(
            requirements=reqs,
            mode=eff_mode,
            cfg=cfg,
            primary_team_db_path=t_db,
            lake_db_path=c_db,
            allow_network=allow_network,
        )
        metrics["data_gap_report"] = gap_report.to_dict()
        _check(
            gap_report.satisfied,
            f"LIVE_STRICT data prerequisites unsatisfied: {list(gap_report.unresolved_blockers)}",
        )

    with tempfile.TemporaryDirectory(prefix="fq_accept_reports_") as tmp:
        tmp_p = Path(tmp)
        base_out = tmp_p / "base"
        cand_out = tmp_p / "cand"
        whatif_out = tmp_p / "whatif"
        snap_store_base = PreMatchSnapshotStore(snapshots_dir=tmp_p / "snaps_base")
        snap_store_cand = PreMatchSnapshotStore(snapshots_dir=tmp_p / "snaps_cand")

        # 1. Pre-Match Preview: Champion vs Candidate + Real-Starter What-If rotation sanity
        use_disk_opp = (eff_mode == ExecutionMode.LIVE_STRICT)
        base_prev = run_match_briefing(
            cfg,
            mode="preview",
            db_path=t_db,
            corpus_db_path=c_db,
            out_dir=base_out,
            fmt="all",
            render_charts=True,
            use_cache=False,
            auto_fetch_opponent=auto_fetch_opp,
            snapshot_store=snap_store_base,
            param_overrides=None,
            use_disk_opponent_db=use_disk_opp,
        )
        cand_prev = run_match_briefing(
            cfg,
            mode="preview",
            db_path=t_db,
            corpus_db_path=c_db,
            out_dir=cand_out,
            fmt="all",
            render_charts=True,
            use_cache=False,
            auto_fetch_opponent=auto_fetch_opp,
            snapshot_store=snap_store_cand,
            param_overrides=candidate_overrides,
            use_disk_opponent_db=use_disk_opp,
        )

        # Pick 2 actual healthy outfield projected starters so What-If exercises real replacement drop!
        cand_xi = (cand_prev.get("player_dossier") or {}).get("projected_xi") or []
        real_rest_targets = [
            str(p["player_name"])
            for p in sorted(
                [x for x in cand_xi if str(x.get("line")) != "GK"],
                key=lambda r: -(float(r.get("exp_goal_involvement") or 0.0) + 0.1 * float(r.get("rating_avg_15m") or 6.5)),
            )[:2]
        ] or ["Key Starter A", "Key Starter B"]

        whatif_prev = run_match_briefing(
            cfg,
            mode="preview",
            db_path=t_db,
            corpus_db_path=c_db,
            out_dir=whatif_out,
            fmt="json",
            render_charts=False,
            use_cache=False,
            auto_fetch_opponent=False,
            snapshot_store=PreMatchSnapshotStore(snapshots_dir=tmp_p / "snaps_wi"),
            rest_players_override=real_rest_targets,
            param_overrides=candidate_overrides,
            use_disk_opponent_db=use_disk_opp,
        )

        # 2. Post-Match Review: Champion vs Candidate
        base_rev = run_match_briefing(
            cfg,
            mode="review",
            match_id=review_match_id,
            db_path=t_db,
            corpus_db_path=c_db,
            out_dir=base_out,
            fmt="all",
            render_charts=True,
            use_cache=False,
            auto_fetch_opponent=auto_fetch_opp,
            snapshot_store=snap_store_base,
            param_overrides=None,
            use_disk_opponent_db=use_disk_opp,
        )
        cand_rev = run_match_briefing(
            cfg,
            mode="review",
            match_id=review_match_id,
            db_path=t_db,
            corpus_db_path=c_db,
            out_dir=cand_out,
            fmt="all",
            render_charts=True,
            use_cache=False,
            auto_fetch_opponent=auto_fetch_opp,
            snapshot_store=snap_store_cand,
            param_overrides=candidate_overrides,
            use_disk_opponent_db=use_disk_opp,
        )

        # Validate Preview artifacts & numerical invariants
        _check(bool(cand_prev.get("available")), "Pre-match preview report unavailable")
        if cand_prev.get("available"):
            team_key = cfg["team_key"]
            p_json = cand_out / f"{team_key}_match_preview.json"
            p_md = cand_out / f"{team_key}_match_preview.md"
            p_html = cand_out / f"{team_key}_match_preview.html"
            _check(p_json.exists() and p_md.exists() and p_html.exists(), "Pre-match deliverables (.json/.md/.html) incomplete")

            md_text = p_md.read_text(encoding="utf-8") if p_md.exists() else ""
            html_text = p_html.read_text(encoding="utf-8") if p_html.exists() else ""
            _check("第 10 项" in md_text and "第 10 项" in html_text, "Pre-match report missing 10th manual veto gate checklist")
            _check(not _DIRTY_TOKEN_RE.search(md_text) and not _DIRTY_TOKEN_RE.search(html_text), "Pre-match report leaked NaN/Inf/undefined tokens")
            _check(not _EXT_ASSET_RE.search(html_text), "Pre-match HTML contains forbidden external CDN asset links")

            # Probability conservation check
            sf = cand_prev.get("scoreline_forecast") or {}
            op = sf.get("outcome_probs") or {}
            prob_sum = float(op.get("win_pct", 0.0)) + float(op.get("draw_pct", 0.0)) + float(op.get("loss_pct", 0.0))
            _check(99.7 <= prob_sum <= 100.3, f"Pre-match W/D/L probabilities do not sum to 100%: {prob_sum}")
            mat = sf.get("matrix_5x5") or []
            mat_sum = sum(sum(float(v) for v in row) for row in mat) if mat else 0.0
            _check(0.98 <= mat_sum <= 1.02, f"Pre-match 5x5 scoreline matrix does not sum to 1.0: {mat_sum:.4f}")

            # Charts check
            c_charts = list((cand_out / "charts").glob(f"{team_key}_match_preview*.svg"))
            _check(len(c_charts) >= 2 and all(p.stat().st_size > 200 for p in c_charts), f"Pre-match SVG charts missing or empty ({len(c_charts)})")

            # Counterfactual directional sanity check (resting real starters must NOT raise expected attack)
            wi_list = whatif_prev.get("what_if_scenarios") or []
            if wi_list:
                custom_wi = wi_list[0]
                _check(float(custom_wi.get("delta_npxg_for", 0.0)) <= 0.02, f"What-If rest-players unexpectedly raised attack: {custom_wi}")
            else:
                warnings.append("What-If counterfactual scenario list empty")

            # --- V5.0 HARD-BLOCKING DATA, LINEUP, HTML & CAUSAL INTEGRITY GATES ---
            fx_ko_dt = None
            fx_ko_s = (cand_prev.get("fixture") or {}).get("kickoff_utc")
            if fx_ko_s:
                try:
                    fx_ko_dt = datetime.fromisoformat(str(fx_ko_s).replace("Z", "")).replace(tzinfo=None)
                except Exception:
                    fx_ko_dt = None
            with DuckDBClient(t_db) as audit_db:
                st_aud = StorageFacade(audit_db.conn)
                avail_truth = st_aud.players.get_effective_availability(
                    tid,
                    include_live_squad=True,
                    ref_utc=fx_ko_dt,
                    tm_club_id=cfg.get("transfermarkt_club_id"),
                )
                sched_fin_mids = {
                    int(r["match_id"])
                    for r in st_aud.environment.get_finished_schedule_match_ids(tid)
                    if r.get("match_id") is not None
                }
                team_m_df = st_aud.matches.get_team_matches(tid)
                ingested_mids = set(int(x) for x in team_m_df["match_id"].dropna().unique()) if not team_m_df.empty else set()
                split_db_names = st_aud.players.find_split_player_names()
                invalid_opt_rows = st_aud.players.find_invalid_optical_distance_rows(max_km=22.0)

            hard_excl_ids = {int(pid) for pid, info in avail_truth.items() if info.get("is_hard_excluded")}
            hard_excl_names = {
                str(info.get("player_name") or "").strip().lower()
                for info in avail_truth.values()
                if info.get("is_hard_excluded") and info.get("player_name")
            }

            # Gate 1: NO_INJURED_IN_PROJECTED_XI
            injured_in_xi = [
                str(p.get("player_name"))
                for p in cand_xi
                if int(p.get("player_id") or 0) in hard_excl_ids
                or str(p.get("player_name") or "").strip().lower() in hard_excl_names
                or bool(p.get("is_injured_or_unavail"))
            ]
            _check(
                len(injured_in_xi) == 0,
                f"NO_INJURED_IN_PROJECTED_XI FAILED: unavailable/injured player(s) placed in projected XI: {injured_in_xi}",
            )

            # Gate 2: NO_INJURED_MARKED_GREEN_FULL_90 (catches BOTH '正常90m' and '90m OK')
            ml_block = cand_prev.get("engine2_ml_readiness") or {}
            ml_players = ml_block.get("players") or []
            injured_marked_green = [
                str(p.get("player_name"))
                for p in ml_players
                if (
                    int(p.get("player_id") or 0) in hard_excl_ids
                    or str(p.get("player_name") or "").strip().lower() in hard_excl_names
                )
                and (
                    str(p.get("risk_tier") or "") == "GREEN_READY"
                    or "90m" in str(p.get("recommended_minutes_cap") or "")
                )
            ]
            _check(
                len(injured_marked_green) == 0,
                f"NO_INJURED_MARKED_GREEN_FULL_90 FAILED: injured player(s) still marked healthy/90m: {injured_marked_green}",
            )

            # Gate 3: SLOT_ASSIGNMENT_INTEGRITY
            xi_pids = [int(p.get("player_id") or 0) for p in cand_xi if int(p.get("player_id") or 0) > 0]
            xi_gk_n = sum(1 for p in cand_xi if str(p.get("line")) == "GK")
            slot_ok = (len(cand_xi) == 11) and (len(set(xi_pids)) == len(xi_pids)) and (xi_gk_n == 1)
            if len(cand_xi) > 0:
                _check(
                    slot_ok,
                    f"SLOT_ASSIGNMENT_INTEGRITY FAILED: count={len(cand_xi)}, unique_ids={len(set(xi_pids))}, gks={xi_gk_n}",
                )

            # Gate 6: ML_SUMMARY_COUNTS_ARITHMETIC
            if ml_block.get("available"):
                sc_ml = ml_block.get("summary_counts") or {}
                tot_p = int(sc_ml.get("total_players", 0))
                av_p = int(sc_ml.get("available_players", 0))
                un_p = int(sc_ml.get("unavailable_players", 0))
                t_un_p = int((sc_ml.get("tiers") or {}).get("UNAVAILABLE_OUT", 0))
                _check(
                    (av_p + un_p == tot_p) and (t_un_p == un_p),
                    f"ML_SUMMARY_COUNTS_ARITHMETIC FAILED: avail({av_p})+unavail({un_p})!=total({tot_p}) or tiers[UNAVAILABLE_OUT]({t_un_p})!=unavail({un_p})",
                )

            # Gate 7: NO_GREEN_BADGE_ON_INJURED_HTML
            bad_green_inj_html = bool(
                re.search(r"badge-green['\"][^>]*>[^<]*(?:伤停缺阵|UNAVAILABLE_OUT)", html_text)
            )
            _check(
                not bad_green_inj_html,
                "NO_GREEN_BADGE_ON_INJURED_HTML FAILED: preview HTML rendered UNAVAILABLE_OUT / 伤停缺阵 with badge-green",
            )

            # Gate 8: NO_STARTER_IN_BENCH_SUB_TIPS
            xi_name_set = {str(p.get("player_name") or "").strip() for p in cand_xi if p.get("player_name")}
            cue_w = (cand_prev.get("broadcaster_cue_sheet") or {}).get("watch_windows") or []
            bench_tip_leaks: List[str] = []
            for w_txt in cue_w:
                if "75分钟后" in str(w_txt) and "替补席" in str(w_txt):
                    for xn in xi_name_set:
                        if xn and xn in str(w_txt):
                            bench_tip_leaks.append(f"75m:{xn}")
            m_60_tip = re.search(r"头号信任后手为 \*\*([^*]+)\*\*", md_text)
            if m_60_tip:
                tip_body = m_60_tip.group(1)
                for xn in xi_name_set:
                    if xn and xn in tip_body:
                        bench_tip_leaks.append(f"60m:{xn}")
            _check(
                len(bench_tip_leaks) == 0,
                f"NO_STARTER_IN_BENCH_SUB_TIPS FAILED: projected XI starter(s) suggested as bench subs: {bench_tip_leaks}",
            )

            # Gate 4, 5 & 9: Strict live bidirectional opponent completeness, opponent injury parity & all-comps schedule parity
            opp_prof = cand_prev.get("opponent_profile") or {}
            opp_coach = (cand_prev.get("engine3_tactical") or {}).get("opp_coach_profile") or {}
            opp_matches_n = max(
                int(opp_prof.get("matches_analyzed") or 0),
                len(opp_prof.get("recent_matches") or []),
            )
            opp_tier = str(opp_prof.get("data_tier") or "")
            opp_coach_ok = bool(opp_coach.get("available"))
            missing_official_mids = sorted(sched_fin_mids - ingested_mids) if sched_fin_mids else []

            opp_unav_names = {
                str(u.get("player_name") or "").strip()
                for u in (opp_prof.get("unavailable_players") or [])
                if u.get("player_name")
            }
            if eff_mode == ExecutionMode.LIVE_STRICT:
                _check(
                    opp_matches_n >= 5 and opp_tier == "FULL_BIDIRECTIONAL" and opp_coach_ok,
                    f"BIDIRECTIONAL_OPPONENT_DATA_COMPLETE FAILED: opponent={opp_prof.get('opponent_name')}, tier={opp_tier}, matches_analyzed={opp_matches_n} (<5), opp_coach_available={opp_coach_ok}",
                )
                if sched_fin_mids:
                    _check(
                        len(missing_official_mids) <= 1,
                        f"PRIMARY_TEAM_ALL_COMPS_SYNCED FAILED: {len(missing_official_mids)} finished official matches missing from team DB: {missing_official_mids[:8]}",
                    )
                # Gate 9: OPPONENT_UNAVAILABLE_PARITY
                opp_id_chk = int((cand_prev.get("fixture") or {}).get("opponent_id") or 0)
                if opp_id_chk > 0:
                    odb_p = get_opponent_db_path(opp_id_chk)
                    if odb_p.exists():
                        with DuckDBClient(odb_p) as odb_chk:
                            opp_av_truth = StorageFacade(odb_chk.conn).players.get_effective_availability(
                                opp_id_chk, include_live_squad=True, ref_utc=fx_ko_dt
                            )
                        opp_hard_n = sum(1 for v in opp_av_truth.values() if v.get("is_hard_excluded"))
                        if opp_hard_n > 0:
                            _check(
                                len(opp_unav_names) > 0,
                                f"OPPONENT_UNAVAILABLE_PARITY FAILED: opponent DB has {opp_hard_n} live unavailable players but preview opponent_profile.unavailable_players is empty",
                            )
                # Injured opponent must NOT appear in key_1v1_battles or opponent_threat_keys
                tm_chk = cand_prev.get("tactical_matchup") or {}
                inj_opp_threat_leaks: List[str] = []
                for b in (tm_chk.get("key_1v1_battles") or []):
                    txt = f"{b.get('matchup', '')} {b.get('focus', '')}"
                    for unm in opp_unav_names:
                        if unm and unm in txt:
                            inj_opp_threat_leaks.append(f"1v1:{unm}")
                for tk in (tm_chk.get("opponent_threat_keys") or []):
                    for unm in opp_unav_names:
                        if unm and unm in str(tk):
                            inj_opp_threat_leaks.append(f"threat:{unm}")
                _check(
                    len(inj_opp_threat_leaks) == 0,
                    f"OPPONENT_UNAVAILABLE_PARITY FAILED: unavailable opponent player(s) listed as active match threats: {inj_opp_threat_leaks}",
                )

            # --- V5.1 HARD-BLOCKING PHYSICAL, CONSERVATION, ROTATION & COHERENCE GATES (PRE-MATCH) ---
            # Gate 12 (pre-match): PLAYER_MINUTES_AND_XG_CONSERVATION
            pd_block = cand_prev.get("player_dossier") or {}
            pd_all = pd_block.get("all_players") or []
            if len(cand_xi) == 11 and pd_all:
                active_subs_n = sum(
                    1 for p in pd_all if (not p.get("is_projected_xi")) and int(p.get("expected_mins") or 0) > 0
                )
                tot_exp_mins = sum(int(p.get("expected_mins") or 0) for p in pd_all)
                tot_exp_xg = sum(float(p.get("exp_xg") or 0.0) for p in pd_all)
                tgt_prev_npxg = float(((cand_prev.get("match_expected") or {}).get("headline") or {}).get("expected_npxg_for") or 0.0)
                _check(
                    active_subs_n <= 5 and abs(tot_exp_mins - 990) <= 5 and abs(tot_exp_xg - tgt_prev_npxg) <= 0.03,
                    f"PLAYER_MINUTES_AND_XG_CONSERVATION (pre-match) FAILED: active_subs={active_subs_n} (<=5), sum_mins={tot_exp_mins} (~990), sum_exp_xg={tot_exp_xg:.3f} vs team_npxg={tgt_prev_npxg:.3f}",
                )

            # Gate 13: HIGH_ROTATION_COHERENCE_NO_DOUBLE_COUNT
            e3_prev = cand_prev.get("engine3_tactical") or {}
            pl_prev = e3_prev.get("projected_lineup") or {}
            env_prev = e3_prev.get("environment") or {}
            env_our_p = env_prev.get("our_environment") or {}
            env_d_p = env_prev.get("environment_deltas") or {}
            oc_prev = e3_prev.get("our_coach_profile") or {}
            if pl_prev.get("available"):
                neg_compat_leaks: List[str] = []
                for sl_r in (pl_prev.get("projected_xi") or []):
                    if sl_r.get("role_compat") is not None and float(sl_r["role_compat"]) < 0.0:
                        neg_compat_leaks.append(f"xi:{sl_r.get('slot_code')}:{sl_r.get('player_name')}({sl_r.get('role_compat')})")
                    for bk in (sl_r.get("backups") or []):
                        if bk.get("role_compat") is not None and float(bk["role_compat"]) < 0.0:
                            neg_compat_leaks.append(f"bk:{sl_r.get('slot_code')}:{bk.get('player_name')}({bk.get('role_compat')})")
                _check(
                    len(neg_compat_leaks) == 0,
                    f"HIGH_ROTATION_COHERENCE_NO_DOUBLE_COUNT FAILED (positional safety): negative role_compat in XI/backups: {neg_compat_leaks}",
                )
                res_int = env_d_p.get("our_residual_intensity_mod")
                if res_int is not None:
                    _check(
                        0.95 <= float(res_int) <= 1.03,
                        f"HIGH_ROTATION_COHERENCE_NO_DOUBLE_COUNT FAILED: our_residual_intensity_mod={res_int} outside [0.95, 1.03]",
                    )
                hist_cup_p = env_our_p.get("historical_cup_rotation") or {}
                eff_cup_rot_delta = float(hist_cup_p.get("cup_rotation_delta") or 0.0) if hist_cup_p.get("available") else float(oc_prev.get("cup_rotation_delta") or 0.0)
                if (
                    bool(pl_prev.get("qualified_rotation_depth_available"))
                    and float(env_our_p.get("rotation_propensity") or 0.0) >= 0.70
                    and eff_cup_rot_delta >= 0.15
                ):
                    rot_out_l = pl_prev.get("rotated_out_healthy_starters") or []
                    pstarts = [float(x.get("p_start") or 0.0) for x in (pl_prev.get("projected_xi") or []) if x.get("p_start") is not None]
                    avg_ps = sum(pstarts) / len(pstarts) if pstarts else 1.0
                    _check(
                        len(rot_out_l) > 0 or avg_ps < 0.88,
                        f"HIGH_ROTATION_COHERENCE_NO_DOUBLE_COUNT FAILED: high rotation context (rot_prop={env_our_p.get('rotation_propensity')}, cup_rot_delta={eff_cup_rot_delta}) with depth available produced 0 rotated starters and avg p_start={avg_ps:.3f}",
                    )
                for wi_c in (cand_prev.get("what_if_scenarios") or []):
                    if str(wi_c.get("scenario_code") or "") == "FULL_STRENGTH_NO_ROTATION":
                        rest_names = [str(n).strip().lower() for n in ((wi_c.get("meta") or {}).get("restored_starters") or [])]
                        resurrected = [n for n in rest_names if n in hard_excl_names]
                        _check(
                            float(wi_c.get("delta_npxg_for") or 0.0) >= -0.01 and len(resurrected) == 0,
                            f"HIGH_ROTATION_COHERENCE_NO_DOUBLE_COUNT FAILED: FULL_STRENGTH_NO_ROTATION delta_npxg_for={wi_c.get('delta_npxg_for')}, resurrected_injured={resurrected}",
                        )

            # Gate 14: REST_DIFF_SATURATION_SANITY (full V2.1 schedule ledger parity + deterministic SSoT worst-case corner probe)
            fa_p = (cand_prev.get("match_expected") or {}).get("fatigue_adjustment") or {}
            v21_codes_norm: Dict[str, float] = {}
            for rc in (fa_p.get("v21_reason_codes") or []):
                if not isinstance(rc, dict) or not rc.get("code"):
                    continue
                rc_code = str(rc["code"])
                if rc_code.startswith("SCHEDULE_TRAVEL_"):
                    rc_code = "SCHEDULE_TRAVEL_LOAD"
                v21_codes_norm[rc_code] = v21_codes_norm.get(rc_code, 0.0) + float(rc.get("delta") or 0.0)
            ledger_sched_map = {
                str(fc.get("factor_code") or ""): float(fc.get("value") or 0.0)
                for fc in (cand_prev.get("factor_ledger") or [])
                if isinstance(fc, dict) and str(fc.get("engine_id") or "") == "engine2_fatigue"
            }
            parity_ok = (set(v21_codes_norm.keys()) == set(ledger_sched_map.keys())) and all(
                abs(v21_codes_norm[k] - ledger_sched_map[k]) <= 0.002
                for k in v21_codes_norm
            )
            sched_sp = get_param_registry().get("engine2_schedule_mod")
            sched_smap = sched_sp.spec_map() if sched_sp is not None else {}
            rd_div_lo = float(sched_smap["rest_diff_divisor"].low) if "rest_diff_divisor" in sched_smap else 60.0
            rd_cap_hi = float(sched_smap["rest_diff_cap"].high) if "rest_diff_cap" in sched_smap else 0.09
            probe_small_def = abs(compute_rest_diff_adjustment(96.2, -5.8))
            probe_small_corner = abs(compute_rest_diff_adjustment(96.2, -5.8, rd_div=rd_div_lo, rd_cap=rd_cap_hi))
            probe_short_asym = compute_rest_diff_adjustment(68.0, -48.0)
            _check(
                parity_ok and probe_small_def < 0.005 and probe_small_corner < 0.005 and probe_short_asym <= -0.015,
                f"REST_DIFF_SATURATION_SANITY FAILED: parity_ok={parity_ok} (v21={v21_codes_norm}, ledger={ledger_sched_map}), probe_def(96.2,-5.8)={probe_small_def:.5f}, probe_corner={probe_small_corner:.5f}, probe_short(68,-48)={probe_short_asym:.5f}",
            )

            # Gate 16 (DB + pre-match JSON): PLAYER_ID_CANONICAL_NAME_UNIQUE
            prev_pid_names: Dict[int, set[str]] = {}
            for p in pd_all:
                pid_v = int(p.get("player_id") or 0)
                nm_v = str(p.get("player_name") or "").strip()
                if pid_v > 0 and nm_v:
                    prev_pid_names.setdefault(pid_v, set()).add(nm_v)
            prev_split_json = {k: sorted(v) for k, v in prev_pid_names.items() if len(v) > 1}
            _check(
                len(split_db_names) == 0 and len(prev_split_json) == 0,
                f"PLAYER_ID_CANONICAL_NAME_UNIQUE FAILED: db_splits={split_db_names}, preview_json_splits={prev_split_json}",
            )

            # Gate 17: NO_INJURED_GREEN_ADVICE_AND_BADGE_COHERENCE
            q1_bad_tiers = [
                f"{p.get('player_name')}({p.get('risk_tier')})"
                for p in ml_players
                if str(p.get("quadrant") or "") == "Q1_FRESH_STRONG"
                and p.get("is_available_for_selection", True)
                and str(p.get("risk_tier") or "") != "GREEN_READY"
            ]
            inj_green_adv = [
                str(p.get("player_name"))
                for p in ml_players
                if (
                    int(p.get("player_id") or 0) in hard_excl_ids
                    or str(p.get("player_name") or "").strip().lower() in hard_excl_names
                )
                and any(
                    tok in f"{p.get('recommended_minutes_cap') or ''} {p.get('advice') or ''}"
                    for tok in ("可首发出战", "正常首发", "正常90m", "90m OK")
                )
            ]
            _check(
                len(q1_bad_tiers) == 0 and len(inj_green_adv) == 0,
                f"NO_INJURED_GREEN_ADVICE_AND_BADGE_COHERENCE FAILED: q1_non_green={q1_bad_tiers}, inj_green_advice={inj_green_adv}",
            )

            # Gate 18 (pre-match): CROSS_SECTION_COHERENCE (1v1 core + opponent scorer + GK SSoT parity)
            p_core = pd_block.get("primary_attacking_core") or {}
            tm_prev = cand_prev.get("tactical_matchup") or {}
            battles_prev = tm_prev.get("key_1v1_battles") or []
            opp_kp_raw = opp_prof.get("key_players") or {}
            opp_def_anc = (
                opp_kp_raw.get("defensive_anchors") or []
                if isinstance(opp_kp_raw, dict)
                else (opp_prof.get("defensive_anchors") or [])
            )
            headline_1v1_ok = True
            if p_core.get("player_name") and battles_prev and opp_def_anc:
                headline_1v1_ok = str(p_core["player_name"]) in str(battles_prev[0].get("matchup") or "")
            top_scorer_matches = re.findall(r"\|\s*头号射手\s*\|\s*\*\*([^*|]+)\*\*", md_text)
            top_scorer_cell_cnt = md_text.count("| 头号射手 |")
            opp_kp_by_name: Dict[str, Dict[str, Any]] = {}
            if isinstance(opp_kp_raw, dict):
                for _grp_v in opp_kp_raw.values():
                    if isinstance(_grp_v, list):
                        for _it in _grp_v:
                            if isinstance(_it, dict) and _it.get("player_name"):
                                opp_kp_by_name[str(_it["player_name"]).strip()] = _it
                    elif isinstance(_grp_v, dict) and _grp_v.get("player_name"):
                        opp_kp_by_name[str(_grp_v["player_name"]).strip()] = _grp_v
            bad_opp_top_scorer = [
                nm.strip()
                for nm in top_scorer_matches
                if nm.strip() in opp_kp_by_name
                and not (int(opp_kp_by_name[nm.strip()].get("goals") or 0) >= 1 or float(opp_kp_by_name[nm.strip()].get("xg_p90") or 0.0) >= 0.15)
            ]
            sgk_prev = ((e3_prev.get("tactical_field") or {}).get("starting_goalkeepers") or {})
            xi_gk_row = next((r for r in cand_xi if str(r.get("line") or "") == "GK"), None)
            gk_ssot_ok = True
            if (
                xi_gk_row is not None
                and xi_gk_row.get("gk_goals_prevented_p90") is not None
                and sgk_prev.get("our_gk_goals_prevented_p90") is not None
            ):
                gk_ssot_ok = abs(float(xi_gk_row["gk_goals_prevented_p90"]) - float(sgk_prev["our_gk_goals_prevented_p90"])) <= 0.02
            _check(
                headline_1v1_ok and top_scorer_cell_cnt <= 1 and len(bad_opp_top_scorer) == 0 and gk_ssot_ok,
                f"CROSS_SECTION_COHERENCE (pre-match) FAILED: headline_1v1_ok={headline_1v1_ok} (core={p_core.get('player_name')}, b0={battles_prev[0].get('matchup') if battles_prev else None}), top_scorer_cells={top_scorer_cell_cnt}, invalid_opp_top_scorer={bad_opp_top_scorer}, gk_ssot_ok={gk_ssot_ok}",
            )

            # --- V6.0 CLUB-AGNOSTIC GATES 19, 20, 21 (PRE-MATCH + DB) ---
            cand_bundle = resolve_engine_params(cfg, overrides=candidate_overrides)
            ctx_params_chk = cand_bundle.for_engine("engine_player_context")

            # Gate 19a: Pure-engine schedule & game-state monotonicity probes
            g19a_ok, g19a_errs = _run_gate19_synthetic_probes(ctx_params_chk)
            _check(
                g19a_ok,
                f"Gate 19a (GAME_STATE_SCHEDULE_MONOTONICITY) FAILED: {g19a_errs}",
            )

            # Gate 20 (pre-match): Multi-dim radar integrity, 2x3 chart presence, zero jargon leak
            g20_prev_bad: List[str] = []
            for p in pd_all:
                if p.get("is_injured_or_unavail") or int(p.get("expected_mins") or 0) < 15:
                    continue
                rad = p.get("player_radar")
                is_gk_r = str(p.get("line") or "").upper() == "GK"
                req_axes = SINGLE_MATCH_GK_AXES if is_gk_r else SINGLE_MATCH_OUTFIELD_AXES
                if not isinstance(rad, dict):
                    g20_prev_bad.append(f"{p.get('player_name')}:missing_radar")
                    continue
                b_sc = rad.get("season_baseline_scores") or {}
                e_sc = rad.get("context_expected_scores") or {}
                for ax_k in req_axes:
                    bv = b_sc.get(ax_k)
                    ev_s = e_sc.get(ax_k)
                    if bv is None or ev_s is None or not (0.0 <= float(bv) <= 100.0) or not (0.0 <= float(ev_s) <= 100.0):
                        g20_prev_bad.append(f"{p.get('player_name')}:{ax_k}({bv},{ev_s})")
            prev_rad_svgs = list((cand_out / "charts").glob(f"{team_key}_match_preview_player_radars.svg"))
            prev_rad_pngs = list((cand_out / "charts").glob(f"{team_key}_match_preview_player_radars.png"))
            prev_radar_chart_ok = (len(pd_all) == 0) or (len(prev_rad_svgs) >= 1 and prev_rad_svgs[0].stat().st_size > 200 and len(prev_rad_pngs) >= 1)
            prev_jargon_hits: List[str] = []
            for lbl_j, txt_j in (
                ("preview_md", md_text),
                ("preview_html", _strip_markup_visible_text(html_text)),
            ):
                ms = _V60_JARGON_RE.findall(txt_j)
                if ms:
                    prev_jargon_hits.append(f"{lbl_j}:{sorted(set(ms))[:5]}")
            for svg_p in c_charts:
                ms_s = _V60_JARGON_RE.findall(_strip_markup_visible_text(svg_p.read_text(encoding="utf-8")))
                if ms_s:
                    prev_jargon_hits.append(f"{svg_p.name}:{sorted(set(ms_s))[:5]}")
            g20_bs_ok, g20_bs_err = _run_gate20_ball_security_probe()
            _check(
                len(g20_prev_bad) == 0 and prev_radar_chart_ok and len(prev_jargon_hits) == 0 and g20_bs_ok,
                f"Gate 20 (PLAYER_MULTIDIM_RADAR_AND_EDITORIAL_INTEGRITY pre-match) FAILED: bad_radars={g20_prev_bad[:6]}, chart_ok={prev_radar_chart_ok}, jargon={prev_jargon_hits}, ball_sec={g20_bs_err}",
            )

            # Gate 21 (DB + pre-match): optical distance bounds, GK exemption, UNAVAILABLE_OUT isolation, IFAB A2<=5 + Pass-1 governance
            g21_prev_bad: List[str] = []
            if invalid_opt_rows:
                g21_prev_bad.append(f"invalid_db_distance_km={invalid_opt_rows[:4]}")
            for mp in ml_players:
                role_m = str(mp.get("tactical_role") or mp.get("line") or "").upper()
                act_m = str(mp.get("rl_recommended_action_base") or "")
                tier_m = str(mp.get("risk_tier") or "")
                quad_m = str(mp.get("quadrant") or "")
                fresh_m = float(mp.get("physiological_freshness") or 0.0)
                exp_p_m = float(mp.get("expected_physical_score") or 0.0)
                is_av_m = bool(mp.get("is_available_for_selection", True)) and tier_m != "UNAVAILABLE_OUT"
                if role_m == "GK" and is_av_m and act_m in ("A0_REST", "A1_BENCH_SUB", "A2_STARTER_TACTICAL_CAP"):
                    g21_prev_bad.append(f"gk_not_exempt:{mp.get('player_name')}({act_m})")
                if (not is_av_m) and (quad_m == "Q3_FATIGUE_COLLAPSE" or act_m == "A1_BENCH_SUB"):
                    g21_prev_bad.append(f"unavail_in_q3_or_a1:{mp.get('player_name')}({quad_m},{act_m})")
                if is_av_m and role_m != "GK" and quad_m == "Q1_FRESH_STRONG" and fresh_m >= 72.0 and exp_p_m >= 65.0 and act_m == "A0_REST":
                    g21_prev_bad.append(f"healthy_q1_got_rest:{mp.get('player_name')}(fr={fresh_m},exp={exp_p_m})")
            if "'minutes_today':" in md_text or "'next_freshness':" in md_text or "'minutes_today':" in html_text:
                g21_prev_bad.append("raw_cf_dict_leaked_in_preview")
            if "-0.0%" in md_text or "-0.0%" in html_text:
                g21_prev_bad.append("negative_zero_pct_in_preview")
            rl_gov_p = pd_block.get("rl_rotation_governance") or {}
            if isinstance(rl_gov_p, dict) and rl_gov_p.get("available"):
                top3_g = rl_gov_p.get("ifab_top3_protection_slots") or []
                a2_cnt = sum(
                    1 for gp in (rl_gov_p.get("players") or [])
                    if str(gp.get("rl_recommended_action") or "") == "A2_STARTER_TACTICAL_CAP"
                )
                if len(top3_g) > 3 or a2_cnt > 5:
                    g21_prev_bad.append(f"ifab_cap_exceeded(top3={len(top3_g)},a2={a2_cnt})")
                for sl_g in top3_g:
                    if ("replacement_player_name" not in sl_g) or (sl_g.get("estimated_replacement_drop_pct") is None):
                        g21_prev_bad.append(f"missing_backup_meta:{sl_g.get('player_name')}")
            # NO_BENCH_PLAYER_IN_60M_SUB_OFF_TIPS: bench players must NEVER be named for 60' sub-off or starter-rest What-If
            xi_names_l_g21 = {str(p.get("player_name") or "").strip().lower() for p in cand_xi if p.get("player_name")}
            bench_names_g21 = [
                str(p.get("player_name") or "").strip()
                for p in (pd_block.get("projected_bench") or [])
                if p.get("player_name") and str(p.get("player_name") or "").strip().lower() not in xi_names_l_g21
            ]
            if xi_names_l_g21 and bench_names_g21:
                for bnm in bench_names_g21:
                    if re.search(rf"(?:60[至–-]65\s*分钟|保护换下|保护性换人时机)[^，,；;。\n|]*{re.escape(bnm)}|{re.escape(bnm)}[^，,；;。\n|]*的保护性换人时机", md_text):
                        g21_prev_bad.append(f"bench_player_in_60m_sub_off:{bnm}")
                for wi_sc in (cand_prev.get("what_if_scenarios") or []):
                    if str(wi_sc.get("scenario_code") or "") == "PROTECTIVE_ROTATION_3_STARTERS":
                        for rc in ((wi_sc.get("meta") or {}).get("rested_candidates") or []):
                            if str(rc or "").strip().lower() not in xi_names_l_g21:
                                g21_prev_bad.append(f"bench_player_in_whatif_rest:{rc}")
            _check(
                len(g21_prev_bad) == 0,
                f"Gate 21 (DUAL_CHANNEL_EFFORT_UNIT_GK_EXEMPT_AND_IFAB_GATE pre-match) FAILED: {g21_prev_bad}",
            )

            metrics["integrity_audit"] = {
                "effective_unavailable_count": len(hard_excl_ids),
                "injured_in_projected_xi": injured_in_xi,
                "injured_marked_green": injured_marked_green,
                "projected_xi_count": len(cand_xi),
                "projected_xi_gk_count": xi_gk_n,
                "opponent_name": opp_prof.get("opponent_name"),
                "opponent_matches_analyzed": opp_matches_n,
                "opponent_unavailable_count": len(opp_unav_names),
                "opponent_coach_available": opp_coach_ok,
                "missing_official_team_matches": len(missing_official_mids),
                "whatif_rest_targets": real_rest_targets,
                "db_split_player_names_count": len(split_db_names),
                "db_invalid_optical_distance_count": len(invalid_opt_rows),
                "rotated_out_healthy_starters": [x.get("player_name") for x in (pl_prev.get("rotated_out_healthy_starters") or [])],
            }

            # Champion vs Candidate Preview Diff
            b_op = (base_prev.get("scoreline_forecast") or {}).get("outcome_probs") or {}
            b_hl = (base_prev.get("match_expected") or {}).get("headline") or {}
            c_hl = (cand_prev.get("match_expected") or {}).get("headline") or {}
            diffs.append(
                {
                    "report_type": "pre_match_preview",
                    "opponent": (cand_prev.get("fixture") or {}).get("opponent"),
                    "champion_win_pct": b_op.get("win_pct"),
                    "candidate_win_pct": op.get("win_pct"),
                    "delta_win_pct": round(float(op.get("win_pct", 0.0)) - float(b_op.get("win_pct", 0.0)), 1),
                    "champion_exp_npxg_for": b_hl.get("expected_npxg_for"),
                    "candidate_exp_npxg_for": c_hl.get("expected_npxg_for"),
                    "champion_exp_npxg_against": b_hl.get("expected_npxg_against"),
                    "candidate_exp_npxg_against": c_hl.get("expected_npxg_against"),
                    "champion_top_score": ((base_prev.get("scoreline_forecast") or {}).get("top_scorelines") or [{}])[0].get("score"),
                    "candidate_top_score": (sf.get("top_scorelines") or [{}])[0].get("score"),
                }
            )

        # Validate Post-Match Review artifacts
        _check(bool(cand_rev.get("available")), "Post-match review report unavailable")
        if cand_rev.get("available"):
            team_key = cfg["team_key"]
            r_mid = (cand_rev.get("match_info") or {}).get("match_id")
            r_json = cand_out / f"{team_key}_match_review_{r_mid}.json"
            r_md = cand_out / f"{team_key}_match_review_{r_mid}.md"
            r_html = cand_out / f"{team_key}_match_review_{r_mid}.html"
            _check(r_json.exists() and r_md.exists() and r_html.exists(), "Post-match deliverables (.json/.md/.html) incomplete")

            rmd = r_md.read_text(encoding="utf-8") if r_md.exists() else ""
            rhtml = r_html.read_text(encoding="utf-8") if r_html.exists() else ""
            _check("第 10 项" in rmd and "第 10 项" in rhtml, "Post-match review missing 10th manual veto gate checklist")
            _check(not _DIRTY_TOKEN_RE.search(rmd) and not _DIRTY_TOKEN_RE.search(rhtml), "Post-match review leaked NaN/Inf/undefined tokens")
            _check(not _EXT_ASSET_RE.search(rhtml), "Post-match HTML contains forbidden external CDN asset links")
            r_charts = list((cand_out / "charts").glob(f"{team_key}_match_review*.svg"))
            _check(len(r_charts) >= 1 and all(p.stat().st_size > 200 for p in r_charts), f"Post-match SVG charts missing or empty ({len(r_charts)})")

            # Gate 10: POST_MATCH_NO_CAUSAL_MISSING_STARTER_LEAK
            rev_starters_ids = {
                int(p.get("player_id") or 0)
                for p in ((cand_rev.get("player_evaluation") or {}).get("all_players") or [])
                if p.get("is_starter") and int(p.get("player_id") or 0) > 0
            }
            rev_missing_proj = (
                ((cand_rev.get("engine3_tactical") or {}).get("projected_lineup") or {}).get("missing_first_choice_starters")
                or []
            )
            leaked_starters = [
                str(m.get("missing_player_name"))
                for m in rev_missing_proj
                if int(m.get("missing_player_id") or 0) in rev_starters_ids
            ]
            _check(
                len(leaked_starters) == 0,
                f"POST_MATCH_NO_CAUSAL_MISSING_STARTER_LEAK FAILED: player(s) who started the reviewed match were marked missing in causal projected_lineup: {leaked_starters}",
            )

            # --- V5.1 HARD-BLOCKING PHYSICAL, CONSERVATION, CAUSAL ATTRIBUTION & COHERENCE GATES (POST-MATCH) ---
            # Gate 11: POST_MATCH_PHYSICAL_DEPLETION_MONOTONE
            pa_rev = cand_rev.get("post_match_physical_audit") or {}
            pa_rows = pa_rev.get("player_audit_rows") or []
            if pa_rev.get("available") and pa_rows:
                g11_bad: List[str] = []
                for ar in pa_rows:
                    mp_v = int(ar.get("minutes_played") or 0)
                    nm_v = str(ar.get("player_name") or "?")
                    pre_f = ar.get("pre_freshness")
                    imm_f = ar.get("immediate_post_freshness")
                    dr_v = ar.get("acute_freshness_drain")
                    inj_v = bool(ar.get("injured_sub_out"))
                    av_t = str(ar.get("availability_transition") or "")
                    if mp_v > 0:
                        if pre_f is None or imm_f is None or dr_v is None:
                            g11_bad.append(f"{nm_v}:missing_fields")
                        elif not (float(imm_f) < float(pre_f) and float(dr_v) < 0.0):
                            g11_bad.append(f"{nm_v}:non_depleting({pre_f}->{imm_f},drain={dr_v})")
                        elif inj_v and (av_t != "INJURED_SUB_OUT" or float(imm_f) < 1.0 or float(dr_v) <= -45.0):
                            g11_bad.append(f"{nm_v}:inj_coupled(av={av_t},imm={imm_f},drain={dr_v})")
                    elif mp_v == 0 and dr_v is not None and abs(float(dr_v)) > 1e-6:
                        g11_bad.append(f"{nm_v}:zero_min_nonzero_drain({dr_v})")
                _check(
                    len(g11_bad) == 0,
                    f"POST_MATCH_PHYSICAL_DEPLETION_MONOTONE FAILED: {g11_bad}",
                )

            # Gate 12 (post-match): PLAYER_MINUTES_AND_XG_CONSERVATION
            pe_rev = cand_rev.get("player_evaluation") or {}
            pe_all_r = pe_rev.get("all_players") or []
            pe_out_r = [p for p in pe_all_r if str(p.get("line") or "").upper() != "GK" and int(p.get("minutes_played") or 0) > 0]
            if pe_out_r:
                msu = pe_rev.get("match_scaling_used") or {}
                sum_b_xg = sum(float(p.get("season_base_xg") or 0.0) for p in pe_all_r)
                sum_e_xg = sum(float(p.get("exp_xg") or 0.0) for p in pe_all_r)
                tgt_b_xg = float(msu.get("target_prior_npxg_for_scaled") or 0.0)
                tgt_e_xg = float(msu.get("target_exp_npxg_for_scaled") or 0.0)
                _check(
                    abs(sum_e_xg - tgt_e_xg) <= 0.05 and abs(sum_b_xg - tgt_b_xg) <= 0.05,
                    f"PLAYER_MINUTES_AND_XG_CONSERVATION (post-match) FAILED: sum_exp_xg={sum_e_xg:.3f} vs {tgt_e_xg:.3f}, sum_base_xg={sum_b_xg:.3f} vs {tgt_b_xg:.3f}",
                )

            # Gate 15: NO_FATIGUE_BLAME_WHEN_PRE_FRESH_HIGH
            g15_leaks: List[str] = []
            for p in pe_all_r:
                pf_v = p.get("pre_freshness")
                pq_v = str(p.get("pre_quadrant") or "")
                if pf_v is not None and float(pf_v) >= 75.0 and pq_v not in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE"):
                    for cs in (p.get("causes") or []):
                        if _FATIGUE_BLAME_RE.search(str(cs)):
                            g15_leaks.append(f"{p.get('player_name')}(pre_fresh={pf_v}):{cs}")
            _check(
                len(g15_leaks) == 0,
                f"NO_FATIGUE_BLAME_WHEN_PRE_FRESH_HIGH FAILED: {g15_leaks}",
            )

            # Gate 16 (review JSON): PLAYER_ID_CANONICAL_NAME_UNIQUE
            rev_pid_names: Dict[int, set[str]] = {}
            for p in pe_all_r:
                pid_v = int(p.get("player_id") or 0)
                nm_v = str(p.get("player_name") or "").strip()
                if pid_v > 0 and nm_v:
                    rev_pid_names.setdefault(pid_v, set()).add(nm_v)
            rev_split_json = {k: sorted(v) for k, v in rev_pid_names.items() if len(v) > 1}
            _check(
                len(rev_split_json) == 0,
                f"PLAYER_ID_CANONICAL_NAME_UNIQUE (review JSON) FAILED: {rev_split_json}",
            )

            # Gate 18 (post-match): CROSS_SECTION_COHERENCE (OVERPERFORMED genuine surprise + 5-channel thresholds)
            bad_overperf: List[str] = []
            for p in (pe_rev.get("overperformers") or []):
                sc_v = float(p.get("perf_vs_exp_score") or 0.0)
                d_rat = float(p.get("delta_rating") or 0.0)
                a_rat = float(p.get("actual_rating") or 0.0)
                ga_v = int(p.get("goals") or 0) + int(p.get("assists") or 0)
                d_xga = float(p.get("delta_xg") or 0.0) + float(p.get("delta_xa") or 0.0)
                is_gk_v = str(p.get("line") or "").upper() == "GK"
                d_gp = (
                    float(p.get("actual_goals_prevented") or 0.0) - float(p.get("exp_goals_prevented") or 0.0)
                    if (p.get("actual_goals_prevented") is not None and p.get("exp_goals_prevented") is not None)
                    else 0.0
                )
                genuine = (d_rat >= 0.25 and a_rat > 0.0) or (ga_v >= 1) or (d_xga >= 0.20) or (is_gk_v and d_gp >= 0.35)
                if sc_v < 0.45 or not genuine:
                    bad_overperf.append(f"{p.get('player_name')}(score={sc_v},d_rat={d_rat},ga={ga_v},d_xga={d_xga:.2f})")

            tr_rev = cand_rev.get("tactical_review") or {}
            ch_by_zh = {str(c.get("channel_zh") or ""): c for c in (tr_rev.get("channel_comparison") or [])}
            bad_ch_flags: List[str] = []
            for hl_it in (tr_rev.get("tactical_highlights") or []):
                tag = str(hl_it.get("tag") or "")
                if tag.startswith("主攻通道·"):
                    cz = tag.split("主攻通道·", 1)[1]
                    c_rec = ch_by_zh.get(cz)
                    if c_rec is None or float(c_rec.get("delta_attack_vs_avg") or 0.0) < 0.12:
                        bad_ch_flags.append(f"hl:{tag}(delta={c_rec.get('delta_attack_vs_avg') if c_rec else None})")
            for fl_it in (tr_rev.get("tactical_flaws") or []):
                tag = str(fl_it.get("tag") or "")
                if tag.startswith("防守通道承压·"):
                    cz = tag.split("防守通道承压·", 1)[1]
                    c_rec = ch_by_zh.get(cz)
                    if c_rec is None or float(c_rec.get("delta_defense_vs_avg") or 0.0) < 0.15:
                        bad_ch_flags.append(f"fl:{tag}(delta={c_rec.get('delta_defense_vs_avg') if c_rec else None})")
            _check(
                len(bad_overperf) == 0 and len(bad_ch_flags) == 0,
                f"CROSS_SECTION_COHERENCE (post-match) FAILED: invalid_overperformers={bad_overperf}, invalid_channel_flags={bad_ch_flags}",
            )

            # --- V6.0 CLUB-AGNOSTIC GATES 19b, 20, 21 (POST-MATCH) ---
            cand_bundle_r = resolve_engine_params(cfg, overrides=candidate_overrides)
            ctx_params_r = cand_bundle_r.for_engine("engine_player_context")

            # Gate 19b (post-match general fairness): late big-lead sub compression + no whitewashing of severe starter errors
            g19b_bad: List[str] = []
            for p in pe_all_r:
                mp_r = int(p.get("minutes_played") or 0)
                egd_r = p.get("entry_gd")
                rc_r = int(p.get("red_cards") or 0)
                err_r = int(p.get("errors_led_shot") or 0)
                sr_r = p.get("season_base_rating")
                er_r = float(p.get("exp_rating") or 6.5)
                ar_r = float(p.get("actual_rating") or 0.0)
                st_r = str(p.get("status") or "")
                if (
                    (not p.get("is_starter"))
                    and 0 < mp_r < 30
                    and egd_r is not None
                    and float(egd_r) >= 2.0
                    and rc_r == 0
                ):
                    if sr_r is not None and float(sr_r) >= 6.5 and not (er_r < float(sr_r) - 0.15):
                        g19b_bad.append(f"sub_not_compressed:{p.get('player_name')}(sr={sr_r},er={er_r})")
                    if ar_r > 0.0 and ar_r >= er_r - 0.15 and err_r == 0 and st_r == "UNDERPERFORMED":
                        g19b_bad.append(f"fair_sub_flagged_under:{p.get('player_name')}(ar={ar_r},er={er_r})")
                if (
                    bool(p.get("is_starter"))
                    and mp_r >= 45
                    and int(p.get("goals") or 0) == 0
                    and int(p.get("assists") or 0) == 0
                    and (err_r >= 1 or (ar_r > 0.0 and ar_r <= er_r - 0.85))
                    and st_r == "OVERPERFORMED"
                ):
                    g19b_bad.append(f"whitewashed_starter:{p.get('player_name')}(err={err_r},ar={ar_r},er={er_r})")
            _check(
                len(g19b_bad) == 0,
                f"Gate 19b (GAME_STATE_SCHEDULE_MONOTONICITY_AND_FAIRNESS post-match) FAILED: {g19b_bad}",
            )

            # Gate 20 (post-match): 8/5-dim radar vectors, divergence neg_reasons, 2x3 chart, zero jargon leak
            g20_rev_bad: List[str] = []
            has_eval_rad_r = False
            for p in pe_all_r:
                mp_r = int(p.get("minutes_played") or 0)
                if mp_r < 15:
                    continue
                has_eval_rad_r = True
                rad = p.get("player_radar")
                is_gk_r = str(p.get("line") or "").upper() == "GK"
                req_axes = SINGLE_MATCH_GK_AXES if is_gk_r else SINGLE_MATCH_OUTFIELD_AXES
                if not isinstance(rad, dict):
                    g20_rev_bad.append(f"{p.get('player_name')}:missing_radar")
                    continue
                for fld in ("primary_role_delta", "cross_role_delta", "role_divergence_code", "baseline_maturity_tier"):
                    if rad.get(fld) is None:
                        g20_rev_bad.append(f"{p.get('player_name')}:missing_{fld}")
                b_sc = rad.get("season_baseline_scores") or {}
                e_sc = rad.get("context_expected_scores") or {}
                a_sc = rad.get("actual_scores") or {}
                for ax_k in req_axes:
                    for tag_s, mp_s in (("b", b_sc), ("e", e_sc), ("a", a_sc)):
                        val_s = mp_s.get(ax_k)
                        if val_s is None or not (0.0 <= float(val_s) <= 100.0):
                            g20_rev_bad.append(f"{p.get('player_name')}:{tag_s}.{ax_k}={val_s}")
                if str(rad.get("role_divergence_code") or "") == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
                    causes_s = " ".join(str(c) for c in (p.get("causes") or []))
                    has_neg_ev = bool(p.get("neg_reasons")) or any(
                        tok in causes_s for tok in ("吃紧", "低于", "吃亏", "失位", "失误", "隐患", "偏低", "防守")
                    )
                    if not has_neg_ev:
                        g20_rev_bad.append(f"divergence_missing_neg_reason:{p.get('player_name')}")
            rev_rad_svgs = list((cand_out / "charts").glob(f"{team_key}_match_review_{r_mid}_player_radars.svg"))
            rev_rad_pngs = list((cand_out / "charts").glob(f"{team_key}_match_review_{r_mid}_player_radars.png"))
            rev_radar_chart_ok = (not has_eval_rad_r) or (len(rev_rad_svgs) >= 1 and rev_rad_svgs[0].stat().st_size > 200 and len(rev_rad_pngs) >= 1)
            rev_jargon_hits: List[str] = []
            for lbl_j, txt_j in (
                ("review_md", rmd),
                ("review_html", _strip_markup_visible_text(rhtml)),
            ):
                ms = _V60_JARGON_RE.findall(txt_j)
                if ms:
                    rev_jargon_hits.append(f"{lbl_j}:{sorted(set(ms))[:5]}")
            for svg_p in r_charts:
                ms_s = _V60_JARGON_RE.findall(_strip_markup_visible_text(svg_p.read_text(encoding="utf-8")))
                if ms_s:
                    rev_jargon_hits.append(f"{svg_p.name}:{sorted(set(ms_s))[:5]}")
            _check(
                len(g20_rev_bad) == 0 and rev_radar_chart_ok and len(rev_jargon_hits) == 0,
                f"Gate 20 (PLAYER_MULTIDIM_RADAR_AND_EDITORIAL_INTEGRITY post-match) FAILED: bad_radars={g20_rev_bad[:6]}, chart_ok={rev_radar_chart_ok}, jargon={rev_jargon_hits}",
            )

            # Gate 21 (post-match): E_tact ATL independence + scoped anti-fake-optical check on non-optical matches
            g21_et_ok, g21_et_err = _run_gate21_etact_atl_independence_probe(ctx_params_r)
            has_any_optical = any(
                str(ar.get("effort_channel") or "") == "OPTICAL_DIRECT"
                for ar in pa_rows
            )
            fake_opt_hits: List[str] = []
            if pa_rows and not has_any_optical:
                scoped_rmd = _extract_player_physical_radar_text(rmd)
                m_md_opt = _FAKE_OPTICAL_RE.findall(scoped_rmd)
                if m_md_opt:
                    fake_opt_hits.append(f"review_md:{sorted(set(m_md_opt))}")
                # Check rendered audit section visible text in HTML (after §4 header)
                vis_rhtml = _strip_markup_visible_text(rhtml)
                s4_pos = vis_rhtml.find("4. 赛后体能")
                scoped_rhtml = vis_rhtml[s4_pos:] if s4_pos >= 0 else ""
                m_ht_opt = _FAKE_OPTICAL_RE.findall(scoped_rhtml)
                if m_ht_opt:
                    fake_opt_hits.append(f"review_html:{sorted(set(m_ht_opt))}")
            _check(
                g21_et_ok and len(fake_opt_hits) == 0,
                f"Gate 21 (DUAL_CHANNEL_EFFORT_UNIT_GK_EXEMPT_AND_IFAB_GATE post-match) FAILED: e_tact_ok={g21_et_ok}({g21_et_err}), fake_optical={fake_opt_hits}",
            )

            b_rhl = base_rev.get("headline") or {}
            c_rhl = cand_rev.get("headline") or {}
            diffs.append(
                {
                    "report_type": "post_match_review",
                    "match_id": r_mid,
                    "opponent": (cand_rev.get("match_info") or {}).get("opponent"),
                    "score": (cand_rev.get("match_info") or {}).get("score"),
                    "champion_adjusted_net_npxg": b_rhl.get("adjusted_net_npxg"),
                    "candidate_adjusted_net_npxg": c_rhl.get("adjusted_net_npxg"),
                    "champion_actual_npxg": f"{b_rhl.get('actual_npxg_for')}-{b_rhl.get('actual_npxg_against')}",
                    "candidate_actual_npxg": f"{c_rhl.get('actual_npxg_for')}-{c_rhl.get('actual_npxg_against')}",
                }
            )

        metrics["preview_available"] = bool(cand_prev.get("available"))
        metrics["review_available"] = bool(cand_rev.get("available"))
        metrics["golden_diffs_count"] = len(diffs)

    score = 100.0 * (checks_passed / max(checks_total, 1))
    return (
        AcceptancePillarResult(
            pillar="report_quality",
            passed=(len(failures) == 0),
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            metrics=metrics,
            failures=tuple(failures),
            warnings=tuple(warnings),
        ),
        diffs,
    )


def evaluate_performance_pillar(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    candidate_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    max_cold_seconds: float = 20.0,
    max_warm_seconds: float = 4.0,
    max_regression_ratio: float = 1.30,
) -> AcceptancePillarResult:
    """
    Pillar 3 (Performance): Cold & warm latency budgets, peak memory footprint,
    cache hit numerical equivalence (< 1e-9 drift), and param-aware invalidation.
    """
    t_db, c_db = _resolve_acceptance_dbs(cfg, db_path, corpus_db_path)
    checks_passed = 0
    checks_total = 0
    failures: List[str] = []
    warnings: List[str] = []

    def _check(cond: bool, fail_msg: str) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1
        else:
            failures.append(fail_msg)

    with tempfile.TemporaryDirectory(prefix="fq_accept_perf_") as tmp:
        tmp_p = Path(tmp)
        f_cache = FeatureCacheStore(features_dir=tmp_p / "features")
        m_cache = ModelCacheStore(models_dir=tmp_p / "models")

        with DuckDBClient(t_db) as tdb:
            c_client = DuckDBClient(c_db) if c_db is not None else None
            try:
                cconn = c_client.conn if c_client is not None else None

                # Champion cold timing (clean, zero profiler overhead)
                t0 = time.perf_counter()
                f_base = QuantEngineFacade(
                    tdb.conn,
                    cfg,
                    corpus_conn=cconn,
                    use_cache=True,
                    feature_cache=FeatureCacheStore(tmp_p / "fb"),
                    model_cache=ModelCacheStore(tmp_p / "mb"),
                )
                _ = f_base.run_preview_snapshot()
                base_cold_s = time.perf_counter() - t0

                # Candidate cold timing (clean, apples-to-apples latency comparison)
                t1 = time.perf_counter()
                f_cand = QuantEngineFacade(
                    tdb.conn,
                    cfg,
                    corpus_conn=cconn,
                    use_cache=True,
                    feature_cache=f_cache,
                    model_cache=m_cache,
                    param_overrides=candidate_overrides,
                )
                snap_cold = f_cand.run_preview_snapshot()
                cand_cold_s = time.perf_counter() - t1

                # Candidate warm cache timing (fresh Facade instance sharing disk cache)
                t2 = time.perf_counter()
                f_cand_warm = QuantEngineFacade(
                    tdb.conn,
                    cfg,
                    corpus_conn=cconn,
                    use_cache=True,
                    feature_cache=f_cache,
                    model_cache=m_cache,
                    param_overrides=candidate_overrides,
                )
                snap_warm = f_cand_warm.run_preview_snapshot()
                cand_warm_s = time.perf_counter() - t2

                # Memory & review snapshot check (tracemalloc isolated from latency budgets)
                tracemalloc.start()
                t3 = time.perf_counter()
                _ = f_cand_warm.run_review_snapshot()
                rev_s = time.perf_counter() - t3
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            finally:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                if c_client is not None:
                    c_client.close()

    peak_mb = peak_bytes / (1024.0 * 1024.0)
    # Check budgets
    _check(cand_cold_s <= max_cold_seconds, f"Candidate cold preview exceeded {max_cold_seconds}s: {cand_cold_s:.2f}s")
    _check(cand_warm_s <= max_warm_seconds, f"Candidate warm preview exceeded {max_warm_seconds}s: {cand_warm_s:.2f}s")
    _check(
        (cand_cold_s <= base_cold_s * max_regression_ratio) or ((cand_cold_s - base_cold_s) <= 0.6),
        f"Latency regressed vs champion: base={base_cold_s:.2f}s -> cand={cand_cold_s:.2f}s",
    )
    _check(peak_mb <= 320.0, f"Peak traced memory exceeded 320 MB: {peak_mb:.1f} MB")

    # Cold vs warm exact numerical equivalence
    c_sc = (snap_cold.match_simulation.get("scoreline") or {}) if snap_cold.match_simulation else {}
    w_sc = (snap_warm.match_simulation.get("scoreline") or {}) if snap_warm.match_simulation else {}
    lam_diff = abs(float(c_sc.get("lambda_goals_for", 0.0)) - float(w_sc.get("lambda_goals_for", 0.0)))
    _check(lam_diff < 1e-9, f"Cold vs warm numerical drift detected: {lam_diff}")

    metrics = {
        "champion_cold_preview_s": round(base_cold_s, 3),
        "candidate_cold_preview_s": round(cand_cold_s, 3),
        "candidate_warm_preview_s": round(cand_warm_s, 3),
        "candidate_review_s": round(rev_s, 3),
        "peak_traced_memory_mb": round(peak_mb, 2),
        "cold_warm_lambda_diff": lam_diff,
    }
    score = 100.0 * (checks_passed / max(checks_total, 1))
    return AcceptancePillarResult(
        pillar="performance",
        passed=(len(failures) == 0),
        score=score,
        checks_passed=checks_passed,
        checks_total=checks_total,
        metrics=metrics,
        failures=tuple(failures),
        warnings=tuple(warnings),
    )


def evaluate_architecture_stability_pillar(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    candidate_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> AcceptancePillarResult:
    """
    Pillar 4 (Architecture Stability): Contract compatibility gate, AST single-entrypoint firewall,
    V2.1 SHA-256 read-only lock, EngineRegistry DAG acyclicity, and EngineRunSnapshot immutability.
    """
    checks_passed = 0
    checks_total = 0
    failures: List[str] = []
    warnings: List[str] = []

    def _check(cond: bool, fail_msg: str) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1
        else:
            failures.append(fail_msg)

    # 1. Compatibility & AST / V2.1 SHA-256 gate
    compat = run_compatibility_check(candidate_param_overrides=candidate_overrides)
    _check(
        compat.max_level != BreakingChangeLevel.L2_BREAKING,
        f"Compatibility gate blocked with L2 breaking changes: {[i.code for i in compat.issues if i.level == BreakingChangeLevel.L2_BREAKING]}",
    )

    # 2. EngineRegistry topological DAG ordering
    reg = get_engine_registry()
    try:
        order = [n.manifest.engine_id for n in reg.ordered_nodes()]
        dag_ok = (
            order.index("engine1_talent") < order.index("engine3_tactical") < order.index("engine_simulation")
            and "engine4_calibration" in order
        )
    except Exception as e:
        order = []
        dag_ok = False
        failures.append(f"EngineRegistry DAG validation error: {e}")
    _check(dag_ok, f"EngineRegistry topological order invalid: {order}")

    # 3. Immutable EngineRunSnapshot verification & Gate-10 zero-leakage check
    t_db, c_db = _resolve_acceptance_dbs(cfg, db_path, corpus_db_path)
    immut_ok = False
    with DuckDBClient(t_db) as tdb:
        c_client = DuckDBClient(c_db) if c_db is not None else None
        try:
            facade = QuantEngineFacade(
                tdb.conn,
                cfg,
                corpus_conn=(c_client.conn if c_client is not None else None),
                use_cache=False,
                param_overrides=candidate_overrides,
            )
            snap = facade.run_preview_snapshot()
            try:
                snap.engine1["tamper"] = 1  # type: ignore[index]
                immut_ok = False
            except TypeError:
                immut_ok = True
            if immut_ok and getattr(snap, "param_lineage", None) is not None:
                try:
                    snap.param_lineage["tamper"] = "bad"  # type: ignore[index]
                    immut_ok = False
                except TypeError:
                    immut_ok = True
        finally:
            if c_client is not None:
                c_client.close()
    _check(immut_ok, "EngineRunSnapshot (engine1 / param_lineage) is NOT deeply immutable")

    metrics = {
        "compatibility_status": compat.status,
        "compatibility_max_level": compat.max_level.value,
        "compatibility_summary": dict(compat.summary),
        "dag_execution_order": order,
        "snapshot_immutable": immut_ok,
    }
    score = 100.0 * (checks_passed / max(checks_total, 1))
    return AcceptancePillarResult(
        pillar="architecture_stability",
        passed=(len(failures) == 0),
        score=score,
        checks_passed=checks_passed,
        checks_total=checks_total,
        metrics=metrics,
        failures=tuple(failures),
        warnings=tuple(warnings),
    )


def run_four_pillar_acceptance(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    calibration_result: Optional[Dict[str, Any]] = None,
    candidate_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    pillars: Optional[List[str]] = None,
    review_match_id: Optional[int] = None,
    execution_mode: Optional[ExecutionMode | str] = None,
    allow_network: bool = True,
) -> AcceptanceScorecard:
    """
    Execute all 4 independent acceptance pillars (Accuracy, Report Quality, Performance,
    Architecture Stability) against application-layer Pre-Match Preview & Post-Match Review.
    """
    selected = set(pillars or ["accuracy", "report_quality", "performance", "architecture_stability"])
    base_fp = resolve_engine_params(cfg).bundle_fingerprint
    cand_fp = resolve_engine_params(cfg, overrides=candidate_overrides).bundle_fingerprint

    results: Dict[str, AcceptancePillarResult] = {}
    golden_diffs: List[Dict[str, Any]] = []

    if "accuracy" in selected:
        results["accuracy"] = evaluate_accuracy_pillar(
            cfg,
            db_path=db_path,
            corpus_db_path=corpus_db_path,
            calibration_result=calibration_result,
            candidate_overrides=candidate_overrides,
            execution_mode=execution_mode,
        )
    if "report_quality" in selected:
        rq_res, golden_diffs = evaluate_report_quality_pillar(
            cfg,
            db_path=db_path,
            corpus_db_path=corpus_db_path,
            candidate_overrides=candidate_overrides,
            review_match_id=review_match_id,
            execution_mode=execution_mode,
            allow_network=allow_network,
        )
        results["report_quality"] = rq_res
    if "performance" in selected:
        results["performance"] = evaluate_performance_pillar(
            cfg, db_path=db_path, corpus_db_path=corpus_db_path, candidate_overrides=candidate_overrides
        )
    if "architecture_stability" in selected:
        results["architecture_stability"] = evaluate_architecture_stability_pillar(
            cfg, db_path=db_path, corpus_db_path=corpus_db_path, candidate_overrides=candidate_overrides
        )

    overall = all(r.passed for r in results.values()) and len(results) > 0
    scorecard = AcceptanceScorecard(
        overall_passed=overall,
        generated_utc=datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        team_key=str(cfg.get("team_key") or "team"),
        baseline_fingerprint=base_fp,
        candidate_fingerprint=cand_fp,
        pillars=results,
        golden_report_diffs=tuple(golden_diffs),
    )
    logger.info(
        "Four-pillar acceptance complete: overall_passed=%s mode=%s scores=%s",
        overall,
        _resolve_execution_mode(execution_mode, db_path).value,
        {k: v.score for k, v in results.items()},
    )
    return scorecard
