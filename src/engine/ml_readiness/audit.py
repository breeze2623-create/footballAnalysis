from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging_setup import get_logger
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.ml_readiness.physiology import (
    build_debutant_pre_features,
    compute_immediate_post_match_state,
)
from src.engine.ml_readiness.pipeline import _resolve_cache_cutoff, run_engine2_ml_readiness
from src.engine.registry import get_default_engine_registry
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.repositories import StorageFacade

logger = get_logger("engine.ml_readiness.audit")


def build_causal_match_physical_audit(
    conn,
    cfg: Dict[str, Any],
    target_match_id: Optional[int] = None,
    corpus_conn=None,
    precomputed_corpus_panel: Optional[pd.DataFrame] = None,
    precomputed_latest_team_bundle: Optional[Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    model_cache: Optional[ModelCacheStore] = None,
    ml_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Post-Match Review Audit Contract (strictly zero future leakage).
    For a completed match_id, produces a 3-timestamp physical state chain:
      1) T_0 (pre_match, kickoff - 1s): pre_freshness, pre_atl, pre_trend, pre_readiness.
      2) T_FT (immediate_post_match, frozen historical windows): strictly monotone physical
         depletion (`immediate_post_freshness < pre_freshness` for every played player, `0.0` drain
         if 0m), with `injured_sub_out` decoupled via `availability_transition = "INJURED_SUB_OUT"`.
      3) T_next (next_match_projected after H recovery hours): projected next-match freshness,
         trend, readiness, and quadrant migration.
    """
    tid = int(cfg["fotmob_team_id"])
    team_key = str(cfg.get("team_key") or f"team_{tid}")
    league_slug = str(cfg.get("fotmob_league_slug") or "league")
    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    store = StorageFacade(conn)

    df_m = store.matches.get_team_matches(tid, ascending=True)
    if df_m.empty:
        return {"available": False, "reason": "NO_COMPLETED_MATCHES"}

    if target_match_id is not None:
        sel = df_m[df_m["match_id"] == int(target_match_id)]
        if sel.empty:
            return {"available": False, "reason": f"MATCH_NOT_FOUND:{target_match_id}"}
        mrow = sel.iloc[0]
    else:
        mrow = df_m.iloc[-1]

    mid = int(mrow["match_id"])
    m_ko = mrow["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
    is_latest_match = (mid == int(df_m.iloc[-1]["match_id"]))

    # Build/reuse causal corpus panel strictly up to m_ko + 3h (zero future leakage beyond this match)
    corpus_slice = precomputed_corpus_panel
    if corpus_slice is None and corpus_conn is not None:
        c_cut = _resolve_cache_cutoff(corpus_conn, m_ko + timedelta(hours=3))
        corpus_slice, _, _ = build_causal_feature_panel_bundle(
            corpus_conn,
            cfg,
            cutoff_utc=m_ko + timedelta(hours=3) if c_cut is not None else None,
            feature_cache=feature_cache,
            cache_scope=f"corpus_{league_slug}_{ver_tag}",
        )

    # 1) Strictly PRE-MATCH snapshot T_0 (cutoff = m_ko - 1s -> zero leakage from match `mid` or after)
    pre_ml = run_engine2_ml_readiness(
        conn=conn,
        cfg=cfg,
        corpus_conn=None if corpus_slice is not None else corpus_conn,
        ref_utc=m_ko - timedelta(seconds=1),
        include_backtest=False,
        target_ko_override=m_ko,
        precomputed_corpus_panel=corpus_slice,
        feature_cache=feature_cache,
        model_cache=model_cache,
        ml_params=ml_params,
    )
    pre_bridge = pre_ml.get("squad_readiness_bridge", {"available": False}) if pre_ml.get("available") else {"available": False}
    pre_by_pid = {int(p["player_id"]): p for p in pre_ml.get("players", [])} if pre_ml.get("available") else {}

    # 2) Post-match recovery horizon T_next: next upcoming kickoff if reviewing latest match, else standard +96h
    post_target_ko = m_ko + timedelta(days=4)
    if is_latest_match:
        df_up = store.matches.get_upcoming_fixture(tid)
        if not df_up.empty and pd.notna(df_up.iloc[0]["next_kickoff_utc"]):
            nko = df_up.iloc[0]["next_kickoff_utc"].to_pydatetime().replace(tzinfo=None)
            if nko > m_ko:
                post_target_ko = nko
    next_recovery_hours = round(max((post_target_ko - m_ko).total_seconds() / 3600.0, 2.0), 1)

    # Compute/reuse post-match bundle ONCE for both `post_ml` and `m_rows` extraction
    post_cutoff = m_ko + timedelta(hours=3)
    if is_latest_match and precomputed_latest_team_bundle is not None:
        post_bundle = precomputed_latest_team_bundle
    else:
        post_cut_resolved = _resolve_cache_cutoff(conn, post_cutoff)
        post_bundle = build_causal_feature_panel_bundle(
            conn,
            cfg,
            cutoff_utc=post_cutoff if post_cut_resolved is not None else None,
            feature_cache=feature_cache,
            cache_scope=f"team_{team_key}_{ver_tag}",
        )

    post_ml = run_engine2_ml_readiness(
        conn=conn,
        cfg=cfg,
        corpus_conn=None if corpus_slice is not None else corpus_conn,
        ref_utc=post_cutoff,
        include_backtest=False,
        target_ko_override=post_target_ko,
        precomputed_corpus_panel=corpus_slice,
        precomputed_team_bundle=post_bundle,
        feature_cache=feature_cache,
        model_cache=model_cache,
        ml_params=ml_params,
    )
    post_bridge = post_ml.get("squad_readiness_bridge", {"available": False}) if post_ml.get("available") else {"available": False}
    post_by_pid = {int(p["player_id"]): p for p in post_ml.get("players", [])} if post_ml.get("available") else {}

    # 3) Extract exact in-match observed physical load & athletic performance directly from post_bundle
    team_panel = post_bundle[0]
    m_rows = team_panel[(team_panel["team_id"] == tid) & (team_panel["match_id"] == mid)].copy()

    quad_rank = {
        "Q1_FRESH_STRONG": 4,
        "Q2_OVERLOAD_RISK": 3,
        "Q4_NON_LOAD_DECLINE": 2,
        "Q3_FATIGUE_COLLAPSE": 1,
    }

    audit_rows: List[Dict[str, Any]] = []
    for _, r in m_rows.iterrows():
        pid = int(r["player_id"])
        role = str(r["tactical_role"])
        eff_age = int(r["age"]) if int(r["age"] or 0) > 0 else 26
        mins_played = int(r["minutes_played"])
        eq_load_now = round(float(r["eq_load_this_match"]), 1)
        inj_sub_now = bool(r["injured_sub_out"])

        pre_p = pre_by_pid.get(pid)
        post_p = post_by_pid.get(pid)

        # Build frozen T_0 pre-match physical state (deterministic zero-load prior for debutants)
        if pre_p is not None and float(pre_p.get("physiological_freshness") or 0.0) > 0.0:
            pre_feats = {
                "atl_eq": float(pre_p.get("atl_eq") or 0.0),
                "ctl_eq": float(pre_p.get("ctl_eq") or 0.0),
                "acwr": float(pre_p.get("acwr") or 0.0),
                "eq_mins_28d": float(pre_p.get("eq_mins_28d") or 0.0),
                "short_rest_penalty": float(pre_p.get("short_rest_penalty") or 0.0),
                "travel_km_7d": float(pre_p.get("travel_km_7d") or 0.0),
                "injury_return_risk": float(pre_p.get("injury_return_risk") or 0.0),
            }
            pre_fresh_override = float(pre_p["physiological_freshness"])
        else:
            pre_feats = build_debutant_pre_features(role, eff_age)
            pre_fresh_override = None

        # Frozen-window instantaneous T_FT physical depletion (strictly < pre_freshness whenever mins > 0)
        imm_state = compute_immediate_post_match_state(
            pre_features=pre_feats,
            eq_load_this_match=eq_load_now,
            minutes_played=mins_played,
            role=role,
            age=eff_age,
            pre_freshness_override=pre_fresh_override,
        )
        pre_fr = float(imm_state["pre_freshness"])
        imm_post_fr = float(imm_state["immediate_post_freshness"])
        acute_drain = float(imm_state["acute_freshness_drain"])
        pre_atl = float(imm_state["pre_atl"])
        imm_post_atl = float(imm_state["immediate_post_atl"])

        pre_rd = float(pre_p["readiness_score"]) if (pre_p and float(pre_p.get("readiness_score") or 0.0) > 0.0) else None
        pre_tr = float(pre_p["athletic_trend_score"]) if (pre_p and float(pre_p.get("athletic_trend_score") or 0.0) > 0.0) else None
        pre_q = str(pre_p["quadrant"]) if pre_p else "NEW_SAMPLE"

        post_rd = float(post_p["readiness_score"]) if post_p else None
        post_tr = float(post_p["athletic_trend_score"]) if post_p else None
        post_q = str(post_p["quadrant"]) if post_p else "UNKNOWN"

        # Decouple next-match physiological freshness from hard-out 0.0 availability sentinel
        raw_next_fr = float(post_p["physiological_freshness"]) if post_p else None
        if raw_next_fr is not None and raw_next_fr <= 0.0:
            raw_next_fr = imm_post_fr
        next_fr = raw_next_fr
        next_rd = post_rd
        next_tr = post_tr

        delta_rd = round(next_rd - pre_rd, 1) if (pre_rd is not None and next_rd is not None and not inj_sub_now and next_rd > 0.0) else None
        delta_tr = round(next_tr - pre_tr, 1) if (pre_tr is not None and next_tr is not None) else None
        avail_trans = "INJURED_SUB_OUT" if inj_sub_now else "PLAYED"

        if pre_p is None:
            shift = f"DEBUT -> {post_q}"
            downgraded = False
        elif pre_q == post_q:
            shift = f"HOLD {post_q}"
            downgraded = False
        else:
            shift = f"{pre_q} -> {post_q}"
            downgraded = quad_rank.get(post_q, 2) < quad_rank.get(pre_q, 2)

        audit_rows.append({
            "player_id": pid,
            "player_name": str(r["player_name"]),
            "position_line": str(r["position_line"]),
            "tactical_role": role,
            "age": eff_age,
            "minutes_played": mins_played,
            "eq_load_this_match": eq_load_now,
            "observed_y_ath": round(float(r["y_ath"]), 2),
            "injured_sub_out": inj_sub_now,
            "availability_transition": avail_trans,
            # T_0 pre-match
            "pre_readiness": pre_rd,
            "pre_freshness": pre_fr,
            "pre_atl": pre_atl,
            "pre_trend": pre_tr,
            "pre_quadrant": pre_q,
            # T_FT immediate post-match (physical battery strictly non-increasing when played)
            "immediate_post_freshness": imm_post_fr,
            "acute_freshness_drain": acute_drain,
            "immediate_post_atl": imm_post_atl,
            # T_next projected recovery after next_match_recovery_hours (L1 additive + backward-compat aliases)
            "next_match_recovery_hours": next_recovery_hours,
            "next_match_freshness": next_fr,
            "next_match_trend": next_tr,
            "next_match_readiness": next_rd,
            "delta_trend": delta_tr,
            "post_readiness": post_rd,
            "post_freshness": next_fr,
            "post_trend": post_tr,
            "post_quadrant": post_q,
            "post_risk_tier": str(post_p["risk_tier"]) if post_p else "GREEN_READY",
            "delta_readiness": delta_rd,
            "quadrant_shift": shift,
            "quadrant_downgraded": downgraded,
            "triggers_manual_gate_10": bool(post_p["triggers_manual_gate_10"]) if post_p else inj_sub_now,
        })

    # Sort injured sub-outs first, then largest immediate physical drain (most negative acute_freshness_drain first)
    audit_rows.sort(
        key=lambda x: (
            0 if x["injured_sub_out"] else 1,
            float(x["acute_freshness_drain"]),
            float(x["immediate_post_freshness"]),
        )
    )

    outfield_y = [x["observed_y_ath"] for x in audit_rows if x["tactical_role"] != "GK" and x["minutes_played"] >= 30]
    logger.info("Built causal physical audit: match_id=%s, players=%d, next_recovery_h=%.1f", mid, len(audit_rows), next_recovery_hours)
    return {
        "available": True,
        "match_id": mid,
        "kickoff_utc": m_ko.isoformat(),
        "opponent": str(mrow["opponent_name"]),
        "next_match_recovery_hours": next_recovery_hours,
        "pre_match_squad_bridge": pre_bridge,
        "post_match_squad_bridge": post_bridge,
        "summary": {
            "players_appeared": len(audit_rows),
            "injured_sub_outs": [x["player_name"] for x in audit_rows if x["injured_sub_out"]],
            "quadrant_downgrades": [x["player_name"] for x in audit_rows if x["quadrant_downgraded"]],
            "avg_outfield_y_ath_30m": round(float(np.mean(outfield_y)), 3) if outfield_y else 0.0,
            "manual_gate_10_triggers": [x["player_name"] for x in audit_rows if x["triggers_manual_gate_10"]],
        },
        "player_audit_rows": audit_rows,
    }
