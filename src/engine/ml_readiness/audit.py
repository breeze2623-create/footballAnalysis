from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging_setup import get_logger
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.ml_readiness.pipeline import _resolve_cache_cutoff, run_engine2_ml_readiness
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
) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Post-Match Review Audit Contract (strictly zero future leakage).
    For a completed match_id:
      1) Reconstructs strictly pre-match (kickoff - 1s) Engine 2.5 squad readiness & orthogonal multipliers.
      2) Captures in-match physical load (eq_load), observed athletic delta (y_ath), and injuredPlayerOut events.
      3) Computes post-match updated readiness & quadrant migration for every player who appeared.
    Reuses the post-match causal bundle across `post_ml` and `m_rows` (and reuses `precomputed_latest_team_bundle`
    when reviewing the latest match) to eliminate redundant panel recomputations with zero leakage.
    """
    tid = int(cfg["fotmob_team_id"])
    team_key = str(cfg.get("team_key") or f"team_{tid}")
    league_slug = str(cfg.get("fotmob_league_slug") or "league")
    store = StorageFacade(conn)

    df_m = store.matches.get_team_matches(tid, ascending=True)
    if df_m.empty:
        return {"available": False, "reason": "暂无完赛记录，无法生成单场体能审计。"}

    if target_match_id is not None:
        sel = df_m[df_m["match_id"] == int(target_match_id)]
        if sel.empty:
            return {"available": False, "reason": f"未找到 match_id={target_match_id}"}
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
            cache_scope=f"corpus_{league_slug}",
        )

    # 1) Strictly PRE-MATCH snapshot (cutoff = m_ko - 1 second -> zero leakage from match `mid` or after)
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
    )
    pre_bridge = pre_ml.get("squad_readiness_bridge", {"available": False}) if pre_ml.get("available") else {"available": False}
    pre_by_pid = {int(p["player_id"]): p for p in pre_ml.get("players", [])} if pre_ml.get("available") else {}

    # 2) Post-match target horizon: use next upcoming kickoff if reviewing latest match, else standard +96h turnaround
    post_target_ko = m_ko + timedelta(days=4)
    if is_latest_match:
        df_up = store.matches.get_upcoming_fixture(tid)
        if not df_up.empty and pd.notna(df_up.iloc[0]["next_kickoff_utc"]):
            nko = df_up.iloc[0]["next_kickoff_utc"].to_pydatetime().replace(tzinfo=None)
            if nko > m_ko:
                post_target_ko = nko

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
            cache_scope=f"team_{team_key}",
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
    )
    post_bridge = post_ml.get("squad_readiness_bridge", {"available": False}) if post_ml.get("available") else {"available": False}
    post_by_pid = {int(p["player_id"]): p for p in post_ml.get("players", [])} if post_ml.get("available") else {}

    # 3) Extract exact in-match observed physical load & athletic performance directly from post_bundle (zero recompute!)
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
        pre_p = pre_by_pid.get(pid)
        post_p = post_by_pid.get(pid)
        pre_rd = float(pre_p["readiness_score"]) if pre_p else None
        pre_q = str(pre_p["quadrant"]) if pre_p else "NEW_SAMPLE"
        post_rd = float(post_p["readiness_score"]) if post_p else None
        post_q = str(post_p["quadrant"]) if post_p else "UNKNOWN"
        delta_rd = round(post_rd - pre_rd, 1) if (pre_rd is not None and post_rd is not None) else None

        if pre_p is None:
            shift = f"首样本 → {post_q}"
            downgraded = False
        elif pre_q == post_q:
            shift = f"维持 {post_q}"
            downgraded = False
        else:
            shift = f"{pre_q} → {post_q}"
            downgraded = quad_rank.get(post_q, 2) < quad_rank.get(pre_q, 2)

        audit_rows.append({
            "player_id": pid,
            "player_name": str(r["player_name"]),
            "position_line": str(r["position_line"]),
            "tactical_role": str(r["tactical_role"]),
            "age": int(r["age"]),
            "minutes_played": int(r["minutes_played"]),
            "eq_load_this_match": round(float(r["eq_load_this_match"]), 1),
            "observed_y_ath": round(float(r["y_ath"]), 2),
            "injured_sub_out": bool(r["injured_sub_out"]),
            "pre_readiness": pre_rd,
            "pre_freshness": float(pre_p["physiological_freshness"]) if pre_p else None,
            "pre_trend": float(pre_p["athletic_trend_score"]) if pre_p else None,
            "pre_quadrant": pre_q,
            "post_readiness": post_rd,
            "post_freshness": float(post_p["physiological_freshness"]) if post_p else None,
            "post_trend": float(post_p["athletic_trend_score"]) if post_p else None,
            "post_quadrant": post_q,
            "post_risk_tier": str(post_p["risk_tier"]) if post_p else "GREEN_READY",
            "delta_readiness": delta_rd,
            "quadrant_shift": shift,
            "quadrant_downgraded": downgraded,
            "triggers_manual_gate_10": bool(post_p["triggers_manual_gate_10"]) if post_p else bool(r["injured_sub_out"]),
        })

    audit_rows.sort(
        key=lambda x: (
            0 if x["injured_sub_out"] else 1,
            x["delta_readiness"] if x["delta_readiness"] is not None else 0.0,
            x["post_readiness"] if x["post_readiness"] is not None else 99.0,
        )
    )

    outfield_y = [x["observed_y_ath"] for x in audit_rows if x["tactical_role"] != "GK" and x["minutes_played"] >= 30]
    logger.info("Built causal physical audit: match_id=%s, players=%d", mid, len(audit_rows))
    return {
        "available": True,
        "match_id": mid,
        "kickoff_utc": m_ko.isoformat(),
        "opponent": str(mrow["opponent_name"]),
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
