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
    player_ctx_params: Optional[Dict[str, Any]] = None,
    phys_rl_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Post-Match Review Audit Contract (strictly zero future leakage).
    For a completed match_id, produces a 3-timestamp physical state chain + honest dual-channel effort audit:
      1) T_0 (pre_match, kickoff - 1s): pre_freshness, pre_atl, pre_trend, pre_readiness.
      2) T_FT (immediate_post_match, frozen historical windows): strictly monotone physical
         depletion (`immediate_post_freshness < pre_freshness` for every played player, `0.0` drain
         if 0m), with `injured_sub_out` decoupled via `availability_transition = "INJURED_SUB_OUT"`.
      3) T_next (next_match_projected after H recovery hours): projected next-match freshness,
         trend, readiness, expected_physical_score, and quadrant migration.
    """
    from src.common.math_utils import clamp as _clamp
    from src.engine.context.effort_features import compute_optical_effort_z, compute_pure_locomotor_proxy_raw
    from src.engine.context.schedule_conservation import compute_fixture_importance, compute_schedule_conservation
    from src.engine.context.timeline import integrate_player_timeline
    from src.engine.ml_readiness.effort_model import compute_single_match_effort_audit_row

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
        player_ctx_params=player_ctx_params,
        phys_rl_params=phys_rl_params,
    )
    pre_bridge = pre_ml.get("squad_readiness_bridge", {"available": False}) if pre_ml.get("available") else {"available": False}
    pre_by_pid = {int(p["player_id"]): p for p in pre_ml.get("players", [])} if pre_ml.get("available") else {}

    # 2) Post-match recovery horizon T_next: next upcoming kickoff if reviewing latest match, else next match or +96h
    post_target_ko = m_ko + timedelta(days=4)
    next_opp_name = ""
    if is_latest_match:
        df_up = store.matches.get_upcoming_fixture(tid)
        if not df_up.empty and pd.notna(df_up.iloc[0]["next_kickoff_utc"]):
            nko = df_up.iloc[0]["next_kickoff_utc"].to_pydatetime().replace(tzinfo=None)
            if nko > m_ko:
                post_target_ko = nko
                next_opp_name = str(df_up.iloc[0].get("next_opponent_name") or "")
    else:
        sub_after = df_m[df_m["kickoff_utc"] > mrow["kickoff_utc"]]
        if not sub_after.empty:
            post_target_ko = sub_after.iloc[0]["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
            next_opp_name = str(sub_after.iloc[0].get("opponent_name") or "")
    if not next_opp_name:
        hz_tmp = store.environment.get_lookahead_fixtures(tid, m_ko, target_match_id=mid, horizon_days=14)
        if hz_tmp is not None and not hz_tmp.empty:
            r_hz = hz_tmp.iloc[0]
            h_ko = pd.Timestamp(r_hz["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            if h_ko > m_ko:
                post_target_ko = h_ko
                next_opp_name = str(r_hz.get("opponent_name") or "")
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
        player_ctx_params=player_ctx_params,
        phys_rl_params=phys_rl_params,
    )
    post_bridge = post_ml.get("squad_readiness_bridge", {"available": False}) if post_ml.get("available") else {"available": False}
    post_by_pid = {int(p["player_id"]): p for p in post_ml.get("players", [])} if post_ml.get("available") else {}

    # 3) Extract exact in-match observed physical load & dual-channel effort audit directly from post_bundle + raw player rows
    team_panel = post_bundle[0]
    m_rows = team_panel[(team_panel["team_id"] == tid) & (team_panel["match_id"] == mid)].copy()

    # Load raw appearance rows for this match & strictly prior matches to build causal player effort baseline
    all_app = store.players.get_team_appearances(tid, only_played=True)
    raw_by_pid: Dict[int, Dict[str, Any]] = {}
    prior_eff_base: Dict[int, float] = {}
    if all_app is not None and not all_app.empty:
        all_app["kickoff_utc"] = pd.to_datetime(all_app["kickoff_utc"]).dt.tz_localize(None)
        this_raw = all_app[all_app["match_id"].astype(int) == mid]
        for _, rr in this_raw.iterrows():
            raw_by_pid[int(rr["player_id"])] = rr.to_dict()
        prior_raw = all_app[(all_app["kickoff_utc"] < m_ko) & (all_app["minutes_played"] >= 15)]
        if not prior_raw.empty:
            for pid_k, grp in prior_raw.groupby("player_id"):
                zs = []
                for _, pr in grp.iterrows():
                    oz = compute_optical_effort_z(pr.to_dict())
                    if oz is not None:
                        zs.append(float(oz))
                    else:
                        zs.append(float(compute_pure_locomotor_proxy_raw(pr.to_dict())[1]))
                if zs:
                    prior_eff_base[int(pid_k)] = float(sum(zs) / (len(zs) + 3.0))

    tl_df = store.matches.get_match_timeline_events(mid)
    tl_events = tl_df.to_dict("records") if (tl_df is not None and not tl_df.empty) else []
    m_is_home = bool(mrow.get("is_home", True))
    m_poss = float(mrow.get("possession_pct") or 50.0)
    m_tot_mins = int(mrow.get("total_mins") or 90)
    m_gf = int(mrow.get("goals_for") or 0)
    m_ga = int(mrow.get("goals_against") or 0)
    dens_vals = df_m[df_m["kickoff_utc"] <= mrow["kickoff_utc"]]["total_duels_density"].dropna().astype(float).tolist() if "total_duels_density" in df_m.columns else []
    dens_mu = float(np.mean(dens_vals)) if len(dens_vals) >= 4 else 155.0
    dens_sd = max(float(np.std(dens_vals)) if len(dens_vals) >= 4 else 25.0, 10.0)
    raw_dens_m = float(mrow.get("total_duels_density") or dens_mu)

    hz_m = store.environment.get_lookahead_fixtures(tid, m_ko, target_match_id=mid, horizon_days=10)
    h_next_m: Optional[float] = None
    u_next_m = 0.55
    up10_m = int(len(hz_m)) if (hz_m is not None and not hz_m.empty) else 0
    if hz_m is not None and not hz_m.empty:
        r0 = hz_m.iloc[0]
        f0 = pd.Timestamp(r0["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
        h_next_m = max((f0 - m_ko).total_seconds() / 3600.0, 24.0)
        u_next_m = compute_fixture_importance(
            competition_id=int(r0.get("competition_id") or 0),
            competition_name=str(r0.get("competition_name") or ""),
            opp_strength_pct=0.60,
            is_home=bool(r0.get("is_home", True)),
        )
    u_curr_m = compute_fixture_importance(
        competition_id=int(mrow.get("competition_id") or 0),
        competition_name=str(mrow.get("competition") or ""),
        opp_strength_pct=0.50,
        is_home=m_is_home,
    )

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

        # V6.0 Honest Dual-Channel Single-Match Effort Observation vs Tactical Context Expectation
        raw_p = raw_by_pid.get(pid) or r.to_dict()
        tl_ctx = integrate_player_timeline(
            tl_events,
            is_home=m_is_home,
            sub_on_min=int(raw_p.get("sub_on_min") or 0),
            sub_off_min=int(raw_p.get("sub_off_min") or mins_played),
            minutes_played=mins_played,
            total_mins=m_tot_mins,
            is_starter=bool(raw_p.get("is_starter", False)),
            player_id=pid,
            exclude_player_goal_id=pid,
            fallback_goals_for=m_gf,
            fallback_goals_against=m_ga,
        )
        cs_res = compute_schedule_conservation(
            u_curr=u_curr_m,
            u_next=u_next_m,
            hours_to_next=h_next_m,
            upcoming_matches_10d=up10_m,
            w_lead2_plus=float(tl_ctx["w_lead2_plus"]),
            w_lead1=float(tl_ctx["w_lead1"]),
            w_trail=float(tl_ctx["w_trail"]),
            player_elasticity=0.90 if bool(raw_p.get("is_starter", False)) else 0.70,
            params=player_ctx_params,
        )
        p_dd = float(raw_p.get("duels_total") or 0.0) + float(raw_p.get("defensive_actions_total") or 0.0)
        z_dens_lpo = float(_clamp((max(raw_dens_m - p_dd, 40.0) - dens_mu) / dens_sd, -2.5, 2.5))
        eff_audit = compute_single_match_effort_audit_row(
            raw_p,
            base_effort_z=prior_eff_base.get(pid, 0.0),
            tl_ctx=tl_ctx,
            c_sched_player=float(cs_res["c_sched_player"]),
            z_duels_density_lpo=z_dens_lpo,
            poss_pct=m_poss,
            ctx_params=player_ctx_params,
            rl_params=phys_rl_params,
        )
        if (
            post_p is not None
            and str(post_p.get("effort_alert_code") or "") in ("EFFORT_DOWNGRADE_CONFIRMED", "OPTICAL_EFFORT_DROP_CONFIRMED")
            and float(eff_audit.get("effort_deficit_z") or 0.0) <= -0.50
            and str(eff_audit.get("effort_surprise_code") or "") not in ("GK_EXEMPT", "UNRATED_CAMEO", "OPTICAL_EFFORT_DROP_CONFIRMED")
        ):
            eff_audit["effort_surprise_code"] = str(post_p["effort_alert_code"])
            eff_audit["effort_alert_code"] = str(post_p["effort_alert_code"])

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
            # V6.0 In-match honest dual-channel effort vs tactical expectation
            **eff_audit,
            # T_next projected recovery after next_match_recovery_hours (L1 additive + backward-compat aliases)
            "next_match_recovery_hours": next_recovery_hours,
            "next_match_freshness": next_fr,
            "next_match_trend": next_tr,
            "next_match_readiness": next_rd,
            "next_expected_physical_score": float(post_p.get("expected_physical_score")) if (post_p and post_p.get("expected_physical_score") is not None) else next_rd,
            "post_effort_mu_hat": float(post_p.get("effort_mu_hat", 0.0)) if post_p else 0.0,
            "rl_recommended_action_base": str(post_p.get("rl_recommended_action_base") or "") if post_p else "",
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
        "next_opponent_name": next_opp_name,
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
