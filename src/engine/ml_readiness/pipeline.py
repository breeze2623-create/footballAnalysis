from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.logging_setup import get_logger
from src.engine.ml_readiness.backtest import run_walk_forward_backtest
from src.engine.ml_readiness.bridge import (
    _build_top_drivers,
    _map_readiness_and_quadrant,
    summarize_squad_readiness_for_match,
)
from src.engine.ml_readiness.causal_panel import (
    _compute_pre_match_features_from_state,
    build_causal_feature_panel_bundle,
)
from src.engine.ml_readiness.constants import (
    GK_FEATURES,
    GK_MONOTONE_CST,
    GK_PRIOR_W,
    OUTFIELD_FEATURES,
    OUTFIELD_MONOTONE_CST,
    OUTFIELD_PRIOR_W,
    ROLE_METABOLIC_WEIGHT,
)
from src.engine.ml_readiness.models import (
    MonotoneHistGBMReadiness,
    SignConstrainedHierarchicalRidge,
)
from src.engine.ml_readiness.physiology import (
    age_recovery_tau_days,
    compute_athletic_trend_score,
    compute_physiological_freshness,
    resolve_tactical_role,
)
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.repositories import StorageFacade

logger = get_logger("engine.ml_readiness.pipeline")


def _resolve_cache_cutoff(conn, cutoff_utc: Optional[datetime]) -> Optional[datetime]:
    """
    If `cutoff_utc` is strictly at or after the latest match in `conn`, return `None` ('full' cache key)
    so repeated live runs at different clock seconds reuse the exact same Parquet/model cache.
    If any match exists AFTER `cutoff_utc`, keep exact `cutoff_utc` to guarantee zero future leakage.
    """
    if cutoff_utc is None:
        return None
    cut = cutoff_utc.replace(tzinfo=None)
    max_ko = StorageFacade(conn).get_max_kickoff_utc()
    if max_ko is None:
        return None
    return None if cut >= max_ko else cut


def run_engine2_ml_readiness(
    conn,
    cfg: Dict[str, Any],
    corpus_conn=None,
    ref_utc: Optional[datetime] = None,
    include_backtest: bool = True,
    target_ko_override: Optional[datetime] = None,
    champion_override: Optional[str] = None,
    precomputed_corpus_panel: Optional[pd.DataFrame] = None,
    precomputed_team_bundle: Optional[Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    model_cache: Optional[ModelCacheStore] = None,
    ml_params: Optional[Dict[str, Any]] = None,
    player_ctx_params: Optional[Dict[str, Any]] = None,
    phys_rl_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Engine 2.5 — Public-Data Individual Fatigue & Athletic Readiness ML Engine.
    - Trains on multi-team public FotMob corpus (corpus_conn) if available, else gracefully trains on conn.
    - Predicts strictly causal next-match readiness for every player on cfg['fotmob_team_id'].
    - Never touches V2.1 Engine 1 / Engine 2 math; never ingests 10th manual gate signals.
    """
    tid = int(cfg["fotmob_team_id"])
    team_key = str(cfg.get("team_key") or f"team_{tid}")
    league_slug = str(cfg.get("fotmob_league_slug") or "league")
    now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
    team_store = StorageFacade(conn)

    mp = ml_params or {}
    alpha_out = float(mp.get("ridge_alpha_outfield", 30.0))
    alpha_gk = float(mp.get("ridge_alpha_gk", 20.0))
    eb_int_k = float(mp.get("eb_intercept_k", 20.0))
    eb_slp_k = float(mp.get("eb_slope_k", 16.0))
    gbm_depth = int(mp.get("gbm_max_depth", 3))
    gbm_leaf = int(mp.get("gbm_min_samples_leaf", 30))
    gbm_l2 = float(mp.get("gbm_l2_reg", 6.0))
    gbm_iter = int(mp.get("gbm_max_iter", 80))
    gbm_lr = float(mp.get("gbm_learning_rate", 0.04))
    m3_w = float(mp.get("m3_ridge_weight", 0.5))

    # Resolve target inference time (explicit override > upcoming fixture > ref_utc)
    target_ko = target_ko_override.replace(tzinfo=None) if target_ko_override is not None else now_utc
    next_opp = "Next Match"
    if target_ko_override is None:
        df_up = team_store.matches.get_upcoming_fixture(tid)
        if not df_up.empty:
            raw_nko = df_up.iloc[0]["next_kickoff_utc"]
            if pd.notna(raw_nko):
                nko = raw_nko.to_pydatetime()
                if nko > now_utc - timedelta(hours=12):
                    target_ko = nko
                    next_opp = str(df_up.iloc[0]["next_opponent_name"] or next_opp)

    # 1. Build/reuse target team's causal panel, state & unavailable table in a SINGLE pass (strictly <= now_utc)
    from src.engine.registry import get_default_engine_registry

    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    team_cache_cut = _resolve_cache_cutoff(conn, now_utc)
    if precomputed_team_bundle is not None:
        team_panel, team_pstate, df_unavail_team = precomputed_team_bundle
    else:
        team_panel, team_pstate, df_unavail_team = build_causal_feature_panel_bundle(
            conn,
            cfg,
            cutoff_utc=now_utc if team_cache_cut is not None else None,
            feature_cache=feature_cache,
            cache_scope=f"team_{team_key}_{ver_tag}",
        )
    if team_panel.empty:
        return {"available": False, "reason": "暂无足够完赛出场记录以运行 ML 体能引擎。"}

    # 2. Choose training corpus: prefer full multi-team public corpus if populated, else team_panel
    train_source = "single_team_fallback"
    train_panel = team_panel
    train_conn = conn
    train_scope = f"team_{team_key}_{ver_tag}"
    train_cache_cut = team_cache_cut

    if precomputed_corpus_panel is not None and not precomputed_corpus_panel.empty:
        c_panel = precomputed_corpus_panel[precomputed_corpus_panel["kickoff_utc"] <= now_utc].copy()
        if len(c_panel) > len(team_panel):
            train_panel = c_panel
            train_source = f"public_league_corpus ({int(c_panel['match_id'].nunique())} matches, {int(c_panel['team_id'].nunique())} teams)"
            if corpus_conn is not None:
                train_conn = corpus_conn
                train_scope = f"corpus_{league_slug}_{ver_tag}"
                train_cache_cut = _resolve_cache_cutoff(corpus_conn, now_utc)
            else:
                train_conn = None
    elif corpus_conn is not None:
        corp_cache_cut = _resolve_cache_cutoff(corpus_conn, now_utc)
        c_panel, _, _ = build_causal_feature_panel_bundle(
            corpus_conn,
            cfg,
            cutoff_utc=now_utc if corp_cache_cut is not None else None,
            feature_cache=feature_cache,
            cache_scope=f"corpus_{league_slug}_{ver_tag}",
        )
        if len(c_panel) > len(team_panel):
            train_panel = c_panel
            train_source = f"public_league_corpus ({int(c_panel['match_id'].nunique())} matches, {int(c_panel['team_id'].nunique())} teams)"
            train_conn = corpus_conn
            train_scope = f"corpus_{league_slug}_{ver_tag}"
            train_cache_cut = corp_cache_cut

    # Append param fingerprint to model cache scope when custom calibrated ml_params are active
    if mp:
        from src.contracts.param_protocol import compute_param_values_hash

        train_scope = f"{train_scope}_p{compute_param_values_hash(mp)[:8]}"

    # 3. Walk-forward validation & conformal quantile calibration (backed by L4 ModelCacheStore when enabled)
    bt_raw = None
    train_fp = None
    if model_cache is not None and train_conn is not None:
        train_fp = StorageFacade(train_conn).fingerprint(cutoff_utc=train_cache_cut)
        bt_raw = model_cache.load_backtest(train_scope, train_fp, cutoff_utc=train_cache_cut)
    if include_backtest:
        if bt_raw is None:
            bt_raw = run_walk_forward_backtest(train_panel, ml_params=ml_params)
            if model_cache is not None and train_fp is not None:
                model_cache.save_backtest(train_scope, train_fp, bt_raw, cutoff_utc=train_cache_cut)
    elif bt_raw is None:
        bt_raw = {
            "available": False,
            "champion": champion_override or ("M3_Ridge_HistGBM_Blend" if len(train_panel[~train_panel["is_gk"]]) >= 400 else "M1_Hierarchical_Ridge"),
            "conformal_q80_sigma": 0.55 if len(train_panel) >= 400 else 0.90,
        }

    champion = str(champion_override or bt_raw.get("champion", "M1_Hierarchical_Ridge"))
    q80_sigma = float(bt_raw.get("conformal_q80_sigma", 0.90))
    bt_clean = {k: v for k, v in bt_raw.items() if k != "oof_df"}

    # 4. Fit final models on all historical training observations (<= now_utc)
    out_train = train_panel[~train_panel["is_gk"]].copy()
    gk_train = train_panel[train_panel["is_gk"]].copy()

    m1_out = SignConstrainedHierarchicalRidge(
        OUTFIELD_FEATURES,
        OUTFIELD_MONOTONE_CST,
        OUTFIELD_PRIOR_W,
        alpha=alpha_out,
        eb_intercept_k=eb_int_k,
        eb_slope_k=eb_slp_k,
    ).fit(out_train)
    m2_out = MonotoneHistGBMReadiness(
        OUTFIELD_FEATURES,
        OUTFIELD_MONOTONE_CST,
        max_depth=gbm_depth,
        min_samples_leaf=gbm_leaf,
        l2_regularization=gbm_l2,
        max_iter=gbm_iter,
        learning_rate=gbm_lr,
    ).fit(out_train)
    m_gk = SignConstrainedHierarchicalRidge(
        GK_FEATURES,
        GK_MONOTONE_CST,
        GK_PRIOR_W,
        alpha=alpha_gk,
        eb_intercept_k=eb_int_k,
        eb_slope_k=eb_slp_k,
    ).fit(gk_train)

    # 5. Reuse already-loaded unavailable dates (zero redundant DB query!)
    inj_dates_by_pid: Dict[int, List[datetime]] = {}
    if df_unavail_team is not None and not df_unavail_team.empty:
        u_df = df_unavail_team.copy()
        if "kickoff_dt" not in u_df.columns:
            u_df["kickoff_dt"] = pd.to_datetime(u_df["kickoff_utc"]).dt.tz_localize(None)
        sub_u = u_df[
            (u_df["kickoff_dt"] <= now_utc)
            & (u_df["unavail_type"].astype(str).str.lower() == "injury")
        ]
        for _, ur in sub_u.iterrows():
            inj_dates_by_pid.setdefault(int(ur["player_id"]), []).append(ur["kickoff_dt"].to_pydatetime())

    home_lat = float(cfg.get("home_stadium", {}).get("lat", 45.4781))
    home_lon = float(cfg.get("home_stadium", {}).get("lon", 9.1240))
    coords = cfg.get("stadium_coords", {})

    # 5b. V5.0 Multi-source availability truth (strictly causal: include_live_squad ONLY when running live)
    avail_map = team_store.players.get_effective_availability(
        tid,
        before_utc=team_cache_cut,
        include_live_squad=(team_cache_cut is None),
        ref_utc=target_ko,
        tm_club_id=cfg.get("transfermarkt_club_id"),
    )

    # 6. Infer next-match readiness for every player who played for target team
    players_out: List[Dict[str, Any]] = []
    seen_pids: set[int] = set()
    for pid, st in team_pstate.items():
        if int(st["team_id"]) != tid or int(st["n_matches"]) == 0:
            continue
        seen_pids.add(int(pid))
        role = str(st["last_role"])
        is_gk = (role == "GK")
        eff_age = int(st["age"]) if int(st["age"]) > 0 else 26
        tau_a = age_recovery_tau_days(eff_age)

        feats = _compute_pre_match_features_from_state(
            st=st,
            target_ko=target_ko,
            target_role=role,
            eff_age=eff_age,
            tau_a=tau_a,
            injury_dates=inj_dates_by_pid.get(pid, []),
            home_lat=home_lat,
            home_lon=home_lon,
            coords=coords,
        )
        row_df = pd.DataFrame([{"player_id": pid, **feats}])

        if is_gk:
            y_hat = float(m_gk.predict(row_df)[0])
            contribs = m_gk.explain_row(row_df)
        else:
            p1 = float(m1_out.predict(row_df)[0])
            p2 = float(m2_out.predict(row_df)[0]) if m2_out.model is not None else p1
            if champion == "M2_Monotone_HistGBM" and m2_out.model is not None:
                y_hat = p2
            elif champion == "M3_Ridge_HistGBM_Blend" and m2_out.model is not None:
                y_hat = m3_w * p1 + (1.0 - m3_w) * p2
            else:
                y_hat = p1
            contribs = m1_out.explain_row(row_df)

        freshness = compute_physiological_freshness(feats, is_gk=is_gk)
        trend_score = compute_athletic_trend_score(feats, is_gk=is_gk)

        sample_inflate = math.sqrt(1.0 + 3.0 / max(float(st["n_matches"]), 1.0))
        break_inflate = math.sqrt(max(float(feats["kalman_var"]) / 0.5, 1.0))
        ci_half_sigma = min(q80_sigma * sample_inflate * min(break_inflate, 1.35), 1.8)

        last_mins = float(st["load_hist"][-1].get("raw_mins", 0.0)) if st.get("load_hist") else 0.0
        readiness, ci_lo, ci_hi, tier, quad, cap = _map_readiness_and_quadrant(
            y_hat=y_hat,
            freshness=freshness,
            trend_score=trend_score,
            last_inj_out=bool(feats["last_match_injured_out"]),
            ci_half_sigma=ci_half_sigma,
            ml_params=ml_params,
            kalman_level=float(feats["kalman_level"]),
            cusum_neg=float(feats["cusum_neg"]),
            last_mins=last_mins,
            last_y_ath=float(st.get("last_y_ath", 0.0)),
            kalman_trend=float(feats["kalman_trend"]),
        )
        drivers = _build_top_drivers(feats, role, eff_age, freshness, trend_score, contribs)

        av_info = avail_map.get(int(pid))
        avail_status = str(av_info["status"]) if av_info else "AVAILABLE"
        is_hard_out = bool(av_info and av_info.get("is_hard_excluded"))
        exp_return = str(av_info.get("expected_return") or "") if av_info else ""
        unavail_reason = str(av_info.get("reason_detail") or "") if av_info else ""
        avail_sources = list(av_info.get("sources") or []) if av_info else []

        if is_hard_out:
            readiness = 0.0
            ci_lo, ci_hi = 0.0, 0.0
            tier = "UNAVAILABLE_OUT"
            quad = "UNAVAILABLE_OUT"
            ret_txt = f" · 预计复出: {exp_return}" if exp_return else ""
            cap = f"伤停/缺阵不可出战（{avail_status}{ret_txt}）"
            drivers = [f"官方伤停/缺阵池({avail_status}{ret_txt}; 来源:{','.join(avail_sources)})"] + drivers[:2]

        players_out.append({
            "player_id": pid,
            "player_name": st["player_name"],
            "position_line": st["position_line"],
            "tactical_role": role,
            "role_metabolic_weight": ROLE_METABOLIC_WEIGHT.get(role, 1.0),
            "age": eff_age,
            "recovery_tau_days": round(tau_a, 1),
            "sample_matches": int(st["n_matches"]),
            "raw_mins_14d": feats["raw_mins_14d"],
            "eq_mins_14d": feats["eq_mins_14d"],
            "eq_mins_28d": feats["eq_mins_28d"],
            "atl_eq": feats["atl_eq"],
            "ctl_eq": feats["ctl_eq"],
            "acwr": feats["acwr"],
            "rest_hours": feats["rest_hours"],
            "short_rest_penalty": feats["short_rest_penalty"],
            "travel_km_7d": feats["travel_km_7d"],
            "injury_return_risk": feats["injury_return_risk"],
            "physiological_freshness": freshness,
            "athletic_trend_score": trend_score,
            "predicted_athletic_delta_sigma": round(y_hat, 3),
            "readiness_score": readiness,
            "readiness_ci80": [ci_lo, ci_hi],
            "risk_tier": tier,
            "quadrant": quad,
            "recommended_minutes_cap": cap,
            "kalman_level": feats["kalman_level"],
            "kalman_trend": feats["kalman_trend"],
            "cusum_neg": feats["cusum_neg"],
            "duel_ewma_z": feats["duel_ewma_z"],
            "workrate_ewma_z": feats["workrate_ewma_z"],
            "motor_decay_ewma_z": feats["motor_decay_ewma_z"],
            "personal_short_rest_gap": feats["personal_short_rest_gap"],
            "last_match_injured_out": feats["last_match_injured_out"],
            "post_injury_return_flag": feats["post_injury_return_flag"],
            "availability_status": avail_status,
            "is_available_for_selection": not is_hard_out,
            "expected_return": exp_return,
            "unavailable_reason": unavail_reason,
            "availability_sources": avail_sources,
            "triggers_manual_gate_10": bool(
                quad == "Q4_NON_LOAD_DECLINE" or feats["last_match_injured_out"] or is_hard_out
            ),
            "top_drivers": drivers,
        })

    # Full unavailable roster ledger (includes 0-minute injured/suspended squad members too)
    master_profiles = team_store.players.get_player_master_profiles(team_id=tid)
    unavailable_ledger: List[Dict[str, Any]] = []
    for av_pid, av_info in sorted(avail_map.items(), key=lambda kv: str(kv[1].get("player_name") or "")):
        if not av_info.get("is_hard_excluded"):
            continue
        prof = master_profiles.get(int(av_pid)) or {}
        st_rec = team_pstate.get(int(av_pid))
        u_name = str(av_info.get("player_name") or prof.get("player_name") or f"player_{av_pid}")
        u_line = str((st_rec["position_line"] if st_rec else None) or prof.get("latest_position_line") or "MID")
        raw_u_role = (st_rec["last_role"] if st_rec else None) or prof.get("latest_tactical_role")
        u_role = resolve_tactical_role(raw_u_role, u_line)
        u_status = str(av_info.get("status") or "UNAVAILABLE_INJURED")
        u_exp_ret = str(av_info.get("expected_return") or "")
        u_reason = str(av_info.get("reason_detail") or "")
        u_sources = list(av_info.get("sources") or [])
        unavailable_ledger.append({
            "player_id": int(av_pid),
            "player_name": u_name,
            "position_line": u_line,
            "tactical_role": u_role,
            "status": u_status,
            "unavail_type": str(av_info.get("unavail_type") or "injury"),
            "expected_return": u_exp_ret,
            "reason_detail": u_reason,
            "sources": u_sources,
            "sample_matches": int(st_rec["n_matches"]) if st_rec else 0,
        })
        if int(av_pid) not in seen_pids:
            seen_pids.add(int(av_pid))
            u_age = int(prof.get("latest_age") or 24)
            u_tau = age_recovery_tau_days(u_age)
            ret_txt = f" · 预计复出: {u_exp_ret}" if u_exp_ret else ""
            players_out.append({
                "player_id": int(av_pid),
                "player_name": u_name,
                "position_line": u_line,
                "tactical_role": u_role,
                "role_metabolic_weight": ROLE_METABOLIC_WEIGHT.get(u_role, 1.0),
                "age": u_age,
                "recovery_tau_days": round(u_tau, 1),
                "sample_matches": 0,
                "raw_mins_14d": 0,
                "eq_mins_14d": 0.0,
                "eq_mins_28d": 0.0,
                "atl_eq": 0.0,
                "ctl_eq": 0.0,
                "acwr": 0.0,
                "rest_hours": None,
                "physiological_freshness": 0.0,
                "athletic_trend_score": 0.0,
                "predicted_athletic_delta_sigma": 0.0,
                "readiness_score": 0.0,
                "readiness_ci80": [0.0, 0.0],
                "risk_tier": "UNAVAILABLE_OUT",
                "quadrant": "UNAVAILABLE_OUT",
                "recommended_minutes_cap": f"伤停/缺阵不可出战（{u_status}{ret_txt}）",
                "kalman_level": 0.0,
                "kalman_trend": 0.0,
                "cusum_neg": 0.0,
                "duel_ewma_z": 0.0,
                "workrate_ewma_z": 0.0,
                "motor_decay_ewma_z": 0.0,
                "personal_short_rest_gap": 0.0,
                "last_match_injured_out": False,
                "post_injury_return_flag": True,
                "availability_status": u_status,
                "is_available_for_selection": False,
                "expected_return": u_exp_ret,
                "unavailable_reason": u_reason,
                "availability_sources": u_sources,
                "triggers_manual_gate_10": True,
                "top_drivers": [f"官方伤停/缺阵池({u_status}{ret_txt}; 本季尚未出场; 来源:{','.join(u_sources)})"],
            })

    # 6b. V6.0 Pass-0 Dual-Channel Effort Kalman Filter & Neutral-Baseline RL Q_base (zero Engine 3.5 dep!)
    from src.engine.ml_readiness.effort_model import build_team_effort_and_rl_pass0

    effort_rl_summary = build_team_effort_and_rl_pass0(
        conn=conn,
        cfg=cfg,
        team_players_ml=players_out,
        target_ko=target_ko,
        cutoff_utc=now_utc if team_cache_cut is not None else None,
        player_ctx_params=player_ctx_params,
        phys_rl_params=phys_rl_params,
        model_cache=model_cache,
        ver_fp=ver_tag,
        corpus_conn=corpus_conn,
    )

    # Sort healthy/available players first by readiness ascending (riskiest healthy first), unavailable at end
    players_out.sort(key=lambda x: (0 if x["is_available_for_selection"] else 1, x["readiness_score"], -x["eq_mins_28d"]))

    quad_counts = {
        q: sum(1 for p in players_out if p["quadrant"] == q)
        for q in ("Q1_FRESH_STRONG", "Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE", "UNAVAILABLE_OUT")
    }
    tier_counts = {
        t: sum(1 for p in players_out if p["risk_tier"] == t)
        for t in ("RED_HIGH_RISK", "AMBER_WATCH", "GREEN_READY", "UNAVAILABLE_OUT")
    }

    result: Dict[str, Any] = {
        "available": True,
        "model_version": "2.5-ml-readiness-public",
        "as_of_utc": now_utc.isoformat(),
        "target_kickoff_utc": target_ko.isoformat(),
        "target_opponent": next_opp,
        "train_source": train_source,
        "train_outfield_rows": int(len(out_train[out_train["minutes_played"] >= 30])),
        "train_gk_rows": int(len(gk_train[gk_train["minutes_played"] >= 30])),
        "champion_model": champion,
        "conformal_q80_sigma": q80_sigma,
        "outfield_ridge_weights": {
            name: round(float(m1_out.coef_[i]), 4) for i, name in enumerate(OUTFIELD_FEATURES)
        },
        "summary_counts": {
            "total_players": len(players_out),
            "available_players": sum(1 for p in players_out if p["is_available_for_selection"]),
            "unavailable_players": sum(1 for p in players_out if not p["is_available_for_selection"]),
            "tiers": tier_counts,
            "quadrants": quad_counts,
            "manual_gate_10_triggers": [p["player_name"] for p in players_out if p["triggers_manual_gate_10"]],
        },
        "unavailable_ledger": unavailable_ledger,
        "effort_rl_summary": effort_rl_summary,
        "walk_forward_backtest": bt_clean,
        "players": players_out,
    }
    result["squad_readiness_bridge"] = summarize_squad_readiness_for_match(result, ml_params=ml_params)
    logger.info(
        "Engine 2.5 complete: team=%s, players=%d (avail=%d, unavail=%d), champion=%s, rl_mode=%s, source=%s",
        team_key,
        len(players_out),
        result["summary_counts"]["available_players"],
        len(unavailable_ledger),
        champion,
        effort_rl_summary.get("policy_mode"),
        train_source,
    )
    return result
