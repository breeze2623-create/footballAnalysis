from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.common.math_utils import clamp
from src.engine.context.effort_features import (
    compute_optical_effort_z,
    compute_pure_locomotor_proxy_raw,
)
from src.engine.ml_readiness.rl_policy import (
    ACTION_NOMINAL_MINS,
    RL_ACTIONS,
    evaluate_banister_mdp_q_base,
    evaluate_pevi_q_base_single,
    simulate_counterfactual_freshness,
)
from src.engine.context.schedule_conservation import (
    compute_fixture_importance,
    compute_player_conservation_elasticity,
    compute_schedule_conservation,
)
from src.engine.context.timeline import integrate_player_timeline
from src.engine.ml_readiness.constants import ROLE_METABOLIC_WEIGHT
from src.storage.cache_store import ModelCacheStore
from src.storage.repositories import StorageFacade


_DEFAULT_HAZARD_WEIGHTS: Tuple[float, ...] = (-3.65, 0.55, 0.75, 0.45, 0.35, 0.75)


def _effort_z_to_index(z_val: float) -> float:
    """Honest 0-100 active locomotor coverage index aligned with radar scale (never fabricates km or km/h)."""
    return round(clamp(50.0 + 18.0 * clamp(float(z_val), -2.5, 2.5), 5.0, 95.0), 1)


def load_cached_rl_artifact(
    model_cache: Optional[ModelCacheStore],
    league_slug: str,
    db_fingerprint: Optional[str],
    ver_fp: str,
    rl_params: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Load L4 cached fitted Stage-E RL artifact in <1ms if available for current lake fingerprint."""
    if model_cache is None or not db_fingerprint:
        return None
    from src.contracts.param_protocol import compute_param_values_hash

    ph = compute_param_values_hash(rl_params)[:8]
    scope = f"physical_rl_{league_slug}_{ver_fp}_{ph}"
    return model_cache.load_json_artifact(scope=scope, fingerprint=db_fingerprint)


def _compute_single_row_tactical_effort_baseline(
    *,
    base_effort_z: float,
    w_lead2_plus: float,
    w_trail1: float,
    w_trail2_plus: float,
    w_man_down: float,
    w_man_up: float,
    c_sched_player: float,
    is_starter: bool,
    z_duels_density: float,
    poss_pct: float,
    ctx_params: Mapping[str, Any],
) -> float:
    """
    SSoT tactical effort expectation E_tact[o_t] — STRICTLY free of ATL / ACWR / fatigue terms!
    Shared identically by Pass-0 effort Kalman filter, Post-Match audit, and Pillar 2 physical radar.
    """
    s_sub = 0.0 if bool(is_starter) else 1.0
    oop = (50.0 - float(poss_pct)) / 50.0
    pred = (
        float(base_effort_z)
        + float(ctx_params.get("eff_lead2_beta", -0.35)) * float(w_lead2_plus)
        + float(ctx_params.get("eff_trail1_beta", 0.20)) * float(w_trail1)
        + float(ctx_params.get("eff_trail2_beta", 0.05)) * float(w_trail2_plus)
        + float(ctx_params.get("eff_man_down_beta", 0.30)) * float(w_man_down)
        + float(ctx_params.get("eff_man_up_beta", -0.20)) * float(w_man_up)
        + float(ctx_params.get("eff_cons_beta", -0.30)) * float(c_sched_player)
        + float(ctx_params.get("eff_sub_burst_beta", 0.22)) * s_sub * (1.0 - 0.75 * float(w_lead2_plus))
        + float(ctx_params.get("eff_tempo_beta", 0.22)) * float(z_duels_density)
        + float(ctx_params.get("eff_poss_beta", 0.18)) * oop
    )
    return float(clamp(pred, -2.5, 2.5))


def build_team_effort_and_rl_pass0(
    conn,
    cfg: Mapping[str, Any],
    team_players_ml: List[Dict[str, Any]],
    *,
    target_ko: datetime,
    cutoff_utc: Optional[datetime] = None,
    player_ctx_params: Optional[Mapping[str, Any]] = None,
    phys_rl_params: Optional[Mapping[str, Any]] = None,
    model_cache: Optional[ModelCacheStore] = None,
    ver_fp: str = "v60",
    corpus_conn=None,
) -> Dict[str, Any]:
    """
    Pure Pass-0 Engine 2.5 V6.0 Extension (ZERO dependency on Engine 3.5 Pass 1!):
      1) Reconstructs per-player causal effort-deficit Kalman latent belief mu_hat using ONLY
         matches < cutoff_utc and tactical baselines E_tact[o_t] (strictly free of ATL!).
      2) Enforces honest Dual-Channel separation (`OPTICAL_DIRECT` vs `EVENT_LOCOMOTOR_PROXY`)
         and Channel-B persistence gating (`PROXY_WATCH_SOFT` vs confirmed downgrade).
      3) Computes neutral-baseline 4-action value vector Q_base(s_t, a) (r_rep = 0.85, tunable=False)
         via Model-Based Banister-MDP Stochastic DP (or cached PEVI-FQI if active) + counterfactual
         freshness table (`0m/30m/60m/90m -> +H_next`).
      4) Strictly enforces GK exemption (`GK_AVAILABLE_90M` / `GK_MEDICAL_GATE10_CHECK`),
         `UNAVAILABLE_OUT` hard isolation, and >=11d post-FIFA-window medical check flag.
    """
    tid = int(cfg["fotmob_team_id"])
    lg_slug = str(cfg.get("fotmob_league_slug") or "league")
    ctx_p = dict(player_ctx_params or {})
    rl_p = dict(phys_rl_params or {})

    q_proc = float(rl_p.get("effort_kalman_q", 0.14))
    r_opt = float(rl_p.get("effort_kalman_r_optical", 0.45))
    r_prx = float(rl_p.get("effort_kalman_r_proxy", 1.15))
    trig_z = float(rl_p.get("effort_deficit_trigger_z", -1.15))
    w_phys_exp = float(rl_p.get("rl_phys_exp_weight", 0.22))

    store = StorageFacade(conn)
    cut = cutoff_utc.replace(tzinfo=None) if cutoff_utc is not None else None

    # Load historical team appearances strictly <= cut (or all when live)
    df_p = store.players.get_team_appearances(tid, only_played=True)
    df_m = store.matches.get_team_matches(tid, ascending=True)
    if not df_m.empty:
        df_m["kickoff_utc"] = pd.to_datetime(df_m["kickoff_utc"]).dt.tz_localize(None)
        if cut is not None:
            df_m = df_m[df_m["kickoff_utc"] <= cut].copy()
    kept_mids = set(int(m) for m in df_m["match_id"].dropna().unique().tolist()) if not df_m.empty else set()

    if not df_p.empty and kept_mids:
        df_p = df_p[df_p["match_id"].isin(kept_mids)].copy()
        if "kickoff_utc" in df_p.columns:
            df_p["kickoff_utc"] = pd.to_datetime(df_p["kickoff_utc"]).dt.tz_localize(None)
        df_p = df_p.sort_values(["kickoff_utc", "match_id", "player_id"]).reset_index(drop=True)
    else:
        df_p = pd.DataFrame()

    m_ctx_map: Dict[int, Dict[str, Any]] = (
        {int(r["match_id"]): r.to_dict() for _, r in df_m.iterrows()} if not df_m.empty else {}
    )
    tl_all = store.matches.get_all_timeline_events(match_ids=sorted(kept_mids)) if kept_mids else pd.DataFrame()
    tl_by_mid: Dict[int, List[Dict[str, Any]]] = (
        {int(m): g.to_dict("records") for m, g in tl_all.groupby("match_id")}
        if tl_all is not None and not tl_all.empty
        else {}
    )

    # Preload team schedule horizon ONCE in memory (eliminates N+1 DuckDB queries inside per-appearance loop!)
    all_hz_df = store.environment.get_all_schedule_horizon(team_ids=[tid])
    hz_records: List[Tuple[datetime, int, int, str, bool, int]] = []
    if all_hz_df is not None and not all_hz_df.empty:
        for _, hzr in all_hz_df.iterrows():
            raw_hko = hzr.get("kickoff_utc")
            if pd.isna(raw_hko):
                continue
            hz_records.append((
                pd.Timestamp(raw_hko).to_pydatetime().replace(tzinfo=None),
                int(hzr.get("match_id") or 0),
                int(hzr.get("competition_id") or 0),
                str(hzr.get("competition_name") or ""),
                bool(hzr.get("is_home", True)),
                int(hzr.get("opponent_id") or 0) if pd.notna(hzr.get("opponent_id")) else 0,
            ))

    # Build causal opponent strength lookup from standings snapshot strictly <= cutoff_utc (fallback 0.55)
    opp_strength_map: Dict[int, float] = {}
    dom_lg_id = int(cfg.get("fotmob_league_id") or 0)
    if dom_lg_id > 0:
        try:
            st_df = store.environment.get_standings_snapshot(dom_lg_id, cutoff_utc=cut)
            if st_df is not None and not st_df.empty and "team_id" in st_df.columns and "rank_idx" in st_df.columns:
                n_st = max(len(st_df), 2)
                for _, sr in st_df.iterrows():
                    if pd.notna(sr.get("team_id")) and pd.notna(sr.get("rank_idx")):
                        rk = int(sr["rank_idx"])
                        opp_strength_map[int(sr["team_id"])] = round(
                            clamp(1.0 - (rk - 1.0) / float(n_st - 1), 0.15, 0.95), 3
                        )
        except Exception:
            pass

    def _causal_opp_strength(opp_id: int, default_val: float = 0.55) -> float:
        return float(opp_strength_map.get(int(opp_id), default_val)) if int(opp_id or 0) > 0 else float(default_val)

    # Team-level gap since team's latest completed match (prevents bench players falsely triggering FIFA break!)
    latest_team_ko: Optional[datetime] = None
    if not df_m.empty and "kickoff_utc" in df_m.columns:
        max_ko = pd.to_datetime(df_m["kickoff_utc"]).max()
        if pd.notna(max_ko):
            latest_team_ko = pd.Timestamp(max_ko).to_pydatetime().replace(tzinfo=None)
    team_gap_hours: Optional[float] = (
        (target_ko.replace(tzinfo=None) - latest_team_ko).total_seconds() / 3600.0
        if latest_team_ko is not None
        else None
    )
    team_post_fifa_window = bool(team_gap_hours is not None and team_gap_hours >= 264.0)

    def _inmem_lookahead(ref_ko: datetime, excl_mid: int = -1, horizon_days: int = 10) -> List[Tuple[datetime, int, int, str, bool, int]]:
        t0 = ref_ko.replace(tzinfo=None)
        lim_sec = float(horizon_days) * 86400.0
        return [
            rec for rec in hz_records
            if rec[1] != excl_mid and 0.0 < (rec[0] - t0).total_seconds() <= lim_sec
        ]

    # Determine next-after-target fixture spacing (for 2-step Banister-MDP DP lookahead)
    nxt_rows = _inmem_lookahead(target_ko, excl_mid=-1, horizon_days=14)
    hours_after_target = 144.0
    u_curr_target = 0.72
    u_next_target = 0.65
    if nxt_rows:
        r_ko, _, r_cid, r_cname, r_home, r_oid = nxt_rows[0]
        hours_after_target = clamp(
            (r_ko - target_ko.replace(tzinfo=None)).total_seconds() / 3600.0,
            48.0,
            240.0,
        )
        u_next_target = compute_fixture_importance(
            competition_id=r_cid,
            competition_name=r_cname,
            opp_strength_pct=_causal_opp_strength(r_oid, 0.55),
            is_home=r_home,
        )

    # Load cached L4 RL artifact if present (otherwise clean Banister-MDP prior / CONSERVATIVE_RULE_FALLBACK)
    lake_fp = None
    if corpus_conn is not None:
        try:
            lake_fp = StorageFacade(corpus_conn).fingerprint(cutoff_utc=cut)
        except Exception:
            lake_fp = None
    cached_art = load_cached_rl_artifact(model_cache, lg_slug, lake_fp, ver_fp[:6], rl_p)
    policy_mode = str((cached_art or {}).get("policy_mode") or "CONSERVATIVE_RULE_FALLBACK")
    haz_weights = list(((cached_art or {}).get("hazard_model") or {}).get("weights") or _DEFAULT_HAZARD_WEIGHTS)
    pevi_model = (cached_art or {}).get("pevi_model")

    # Precompute match-level lookahead & importance ONCE per unique match_id
    match_sched_meta: Dict[int, Tuple[Optional[float], float, float, int]] = {}
    for mid_k, mctx_k in m_ctx_map.items():
        m_ko_k = pd.Timestamp(mctx_k.get("kickoff_utc")).to_pydatetime().replace(tzinfo=None)
        m_hz_k = _inmem_lookahead(m_ko_k, excl_mid=mid_k, horizon_days=10)
        h_next_k: Optional[float] = None
        u_next_k = 0.55
        if m_hz_k:
            f_ko0, _, f_cid0, f_cname0, f_home0, f_oid0 = m_hz_k[0]
            h_next_k = max((f_ko0 - m_ko_k).total_seconds() / 3600.0, 24.0)
            u_next_k = compute_fixture_importance(
                competition_id=f_cid0,
                competition_name=f_cname0,
                opp_strength_pct=_causal_opp_strength(f_oid0, 0.55),
                is_home=f_home0,
            )
        curr_oid = int(mctx_k.get("opponent_id") or 0) if pd.notna(mctx_k.get("opponent_id")) else 0
        u_curr_k = compute_fixture_importance(
            competition_id=int(mctx_k.get("competition_id") or 0),
            competition_name=str(mctx_k.get("competition") or ""),
            opp_strength_pct=_causal_opp_strength(curr_oid, 0.50),
            is_home=bool(mctx_k.get("is_home", True)),
        )
        match_sched_meta[mid_k] = (h_next_k, u_curr_k, u_next_k, len(m_hz_k))

    # Run per-player causal effort Kalman filter over completed matches
    # Tracks: mu_hat (latent effort belief), var_p, neg_streak, ewma_deficit, last_channel, last_obs_z, last_tact_z, last_deficit_z
    eff_state: Dict[int, Dict[str, Any]] = {}
    dens_vals = df_m["total_duels_density"].dropna().astype(float).tolist() if (not df_m.empty and "total_duels_density" in df_m.columns) else []
    dens_mu = float(np.mean(dens_vals)) if len(dens_vals) >= 4 else 155.0
    dens_sd = max(float(np.std(dens_vals)) if len(dens_vals) >= 4 else 25.0, 10.0)

    if not df_p.empty:
        for _, r in df_p.iterrows():
            pid = int(r["player_id"])
            mid = int(r["match_id"])
            mins = int(r.get("minutes_played") or 0)
            role = str(r.get("tactical_role") or "CM_DM")
            if mins < 15 or role == "GK":
                continue

            mctx = m_ctx_map.get(mid) or {}
            is_home = bool(mctx.get("is_home", True))
            poss_act = float(mctx.get("possession_pct") or 50.0)
            raw_dens = float(mctx.get("total_duels_density") or dens_mu)
            p_dd = float(r.get("duels_total") or 0.0) + float(r.get("defensive_actions_total") or 0.0)
            z_dens_lpo = clamp((max(raw_dens - p_dd, 40.0) - dens_mu) / dens_sd, -2.5, 2.5)

            tl_ctx = integrate_player_timeline(
                tl_by_mid.get(mid),
                is_home=is_home,
                sub_on_min=int(r.get("sub_on_min") or 0),
                sub_off_min=int(r.get("sub_off_min") or mins),
                minutes_played=mins,
                total_mins=int(mctx.get("total_mins") or 90),
                is_starter=bool(r.get("is_starter", False)),
                player_id=pid,
                exclude_player_goal_id=pid,
                fallback_goals_for=int(mctx.get("goals_for") or 0) if mctx else None,
                fallback_goals_against=int(mctx.get("goals_against") or 0) if mctx else None,
            )

            h_next_m, u_curr_m, u_next_m, up10_m = match_sched_meta.get(mid, (None, 0.65, 0.55, 0))
            cs_res = compute_schedule_conservation(
                u_curr=u_curr_m,
                u_next=u_next_m,
                hours_to_next=h_next_m,
                upcoming_matches_10d=up10_m,
                w_lead2_plus=float(tl_ctx["w_lead2_plus"]),
                w_lead1=float(tl_ctx["w_lead1"]),
                w_trail=float(tl_ctx["w_trail"]),
                player_elasticity=0.90 if bool(r.get("is_starter", False)) else 0.70,
                params=ctx_p,
            )

            opt_z = compute_optical_effort_z(r.to_dict())
            _, prx_z = compute_pure_locomotor_proxy_raw(r.to_dict())
            ch = "OPTICAL_DIRECT" if opt_z is not None else "EVENT_LOCOMOTOR_PROXY"
            obs_z = float(opt_z) if opt_z is not None else float(prx_z)

            st = eff_state.setdefault(
                pid,
                {
                    "base_sum": 0.0,
                    "base_n": 0,
                    "mu": 0.0,
                    "var": 0.80,
                    "ewma_def": 0.0,
                    "neg_streak": 0,
                    "last_channel": ch,
                    "last_obs_z": obs_z,
                    "last_tact_z": 0.0,
                    "last_deficit_z": 0.0,
                    "last_c_sched": float(cs_res["c_sched_player"]),
                    "last_dist_km": None,
                    "last_top_speed_kmh": None,
                    "last_sprints": None,
                },
            )
            base_z = (st["base_sum"] / float(st["base_n"] + 3.0)) if st["base_n"] > 0 else 0.0
            e_tact = _compute_single_row_tactical_effort_baseline(
                base_effort_z=base_z,
                w_lead2_plus=float(tl_ctx["w_lead2_plus"]),
                w_trail1=float(tl_ctx["w_trail1"]),
                w_trail2_plus=float(tl_ctx["w_trail2_plus"]),
                w_man_down=float(tl_ctx["w_man_down"]),
                w_man_up=float(tl_ctx["w_man_up"]),
                c_sched_player=float(cs_res["c_sched_player"]),
                is_starter=bool(r.get("is_starter", False)),
                z_duels_density=z_dens_lpo,
                poss_pct=poss_act,
                ctx_params=ctx_p,
            )

            sigma = (0.72 if ch == "OPTICAL_DIRECT" else 0.98) * math.sqrt(90.0 / max(float(mins), 15.0))
            deficit_z = float(clamp((obs_z - e_tact) / max(sigma, 0.35), -3.5, 3.5))

            # Scalar Kalman update on latent effort state mu_hat
            r_obs = (r_opt if ch == "OPTICAL_DIRECT" else r_prx) * (90.0 / max(float(mins), 15.0))
            p_pred = st["var"] + q_proc
            k_gain = p_pred / max(p_pred + r_obs, 1e-6)
            st["mu"] = float(clamp(0.88 * st["mu"] + k_gain * (deficit_z - 0.88 * st["mu"]), -2.5, 2.0))
            st["var"] = float(max((1.0 - k_gain) * p_pred, 0.08))
            st["ewma_def"] = float(0.55 * st["ewma_def"] + 0.45 * deficit_z)
            st["neg_streak"] = (st["neg_streak"] + 1) if deficit_z <= -0.80 else 0

            st["base_sum"] += obs_z
            st["base_n"] += 1
            st["last_channel"] = ch
            st["last_obs_z"] = round(obs_z, 3)
            st["last_tact_z"] = round(e_tact, 3)
            st["last_deficit_z"] = round(deficit_z, 3)
            st["last_c_sched"] = round(float(cs_res["c_sched_player"]), 3)
            if ch == "OPTICAL_DIRECT":
                st["last_dist_km"] = float(r["distance_km"]) if pd.notna(r.get("distance_km")) else None
                st["last_top_speed_kmh"] = float(r["top_speed_kmh"]) if pd.notna(r.get("top_speed_kmh")) else None
                st["last_sprints"] = int(r["sprints"]) if pd.notna(r.get("sprints")) else None
            else:
                st["last_dist_km"] = None
                st["last_top_speed_kmh"] = None
                st["last_sprints"] = None

    # Enrich each player in `team_players_ml` strictly in Pass 0 (zero Engine 3.5 dep!)
    enriched_count = 0
    for p in team_players_ml:
        pid = int(p["player_id"])
        role = str(p.get("tactical_role") or "CM_DM")
        is_gk = (role == "GK")
        is_avail = bool(p.get("is_available_for_selection", True)) and p.get("risk_tier") != "UNAVAILABLE_OUT"
        rest_h = p.get("rest_hours")
        # Team-level >=11d international break window (never flags inactive bench players during congested weeks!)
        post_fifa = bool(team_post_fifa_window)

        st = eff_state.get(pid)
        ch = "GK_EXEMPT" if is_gk else (str(st["last_channel"]) if st else "EVENT_LOCOMOTOR_PROXY")
        mu_hat = float(st["mu"]) if st else 0.0
        last_def_z = float(st["last_deficit_z"]) if st else 0.0
        ewma_def = float(st["ewma_def"]) if st else 0.0
        neg_streak = int(st["neg_streak"]) if st else 0

        # Channel B anti-false-alarm persistence gate vs Channel A direct gate
        atl = float(p.get("atl_eq") or 0.0)
        ctl = max(float(p.get("ctl_eq") or 40.0), 15.0)
        acwr = float(p.get("acwr") or 1.0)
        fresh = float(p.get("physiological_freshness") or 75.0)
        duel_z = float(p.get("duel_ewma_z") or 0.0)
        motor_z = float(p.get("motor_decay_ewma_z") or 0.0)
        duel_motor_bad = (duel_z <= -0.30) or (motor_z >= 0.45)

        confirmed_effort_drop = False
        effort_alert_code = "GK_EXEMPT" if is_gk else "EFFORT_NORMAL"
        if not is_gk and is_avail and st is not None:
            if ch == "OPTICAL_DIRECT":
                if last_def_z <= trig_z or mu_hat <= -0.85:
                    confirmed_effort_drop = True
                    effort_alert_code = "OPTICAL_EFFORT_DROP_CONFIRMED"
            else:
                sustained = (neg_streak >= 2) or (ewma_def <= -0.85) or (mu_hat <= -0.75)
                corroborated = (last_def_z <= trig_z) and ((atl >= 115.0) or (acwr >= 1.22) or duel_motor_bad)
                if sustained or corroborated:
                    confirmed_effort_drop = True
                    effort_alert_code = "EFFORT_DOWNGRADE_CONFIRMED"
                elif last_def_z <= trig_z:
                    effort_alert_code = "PROXY_WATCH_SOFT"

        # Expected next-match physical score (0-100) blending readiness with latent effort belief
        base_rd = float(p.get("readiness_score") or 70.0)
        if not is_avail:
            exp_phys_score = 0.0
        elif is_gk:
            exp_phys_score = round(clamp(base_rd, 25.0, 98.0), 1)
        else:
            eff_adj = 12.0 * float(clamp(mu_hat, -1.8, 1.0)) * (1.0 if confirmed_effort_drop else 0.45)
            exp_phys_score = round(clamp((1.0 - w_phys_exp) * base_rd + w_phys_exp * _effort_z_to_index(mu_hat) + 0.4 * eff_adj, 8.0, 98.0), 1)

        # Re-anchor Q1-Q4 strictly MECE ONLY on healthy outfielders when confirmed effort drop shifts expectation
        if is_avail and not is_gk and not bool(p.get("last_match_injured_out")):
            if fresh >= 68.0 and confirmed_effort_drop and p.get("quadrant") == "Q1_FRESH_STRONG":
                p["quadrant"] = "Q4_NON_LOAD_DECLINE"
                p["risk_tier"] = "AMBER_WATCH"
                p["triggers_manual_gate_10"] = True
            elif fresh < 68.0 and confirmed_effort_drop and exp_phys_score < 62.0 and p.get("quadrant") == "Q2_OVERLOAD_RISK":
                p["quadrant"] = "Q3_FATIGUE_COLLAPSE"
                p["risk_tier"] = "RED_HIGH_RISK"

        # Strict GK exemption + UNAVAILABLE_OUT hard isolation
        if not is_avail:
            q_base: Dict[str, float] = {}
            rec_base = "UNAVAILABLE_OUT"
            gk_code = "UNAVAILABLE_OUT" if is_gk else ""
            cf_table: Dict[str, Any] = {}
        elif is_gk:
            q_base = {}
            rec_base = "GK_AVAILABLE_90M" if not bool(p.get("last_match_injured_out")) else "GK_MEDICAL_GATE10_CHECK"
            gk_code = rec_base
            cf_table = {}
        else:
            gk_code = ""
            age_v = float(p.get("age") or 26.0)
            raw_m14 = float(p.get("raw_mins_14d") or 0.0)
            w_met = ROLE_METABOLIC_WEIGHT.get(role, 1.0)
            eff_rest_h = float(rest_h) if rest_h is not None else 120.0
            if policy_mode == "OFFLINE_RL_PEVI_ACTIVE" and isinstance(pevi_model, dict):
                q_base = evaluate_pevi_q_base_single(
                    atl_eq=atl, acwr=acwr, rest_hours=eff_rest_h, age=age_v,
                    c_sched=float(st["last_c_sched"]) if st else 0.0,
                    effort_mu=mu_hat, freshness=fresh, pevi_model=pevi_model,
                )
                rec_base = max(RL_ACTIONS, key=lambda a: q_base[a])
            else:
                q_base = evaluate_banister_mdp_q_base(
                    atl_eq=atl, ctl_eq=ctl, acwr=acwr, rest_hours=eff_rest_h,
                    age=age_v, effort_mu=mu_hat, hours_to_next=hours_after_target,
                    u_curr=u_curr_target, u_next=u_next_target,
                    hazard_weights=haz_weights, rl_params=rl_p, role_metabolic=w_met,
                )
                raw_rec = max(RL_ACTIONS, key=lambda a: q_base[a])
                if policy_mode == "CONSERVATIVE_RULE_FALLBACK":
                    q_cur = str(p.get("quadrant") or "Q1_FRESH_STRONG")
                    tier_cur = str(p.get("risk_tier") or "GREEN_READY")
                    if q_cur == "Q3_FATIGUE_COLLAPSE" or tier_cur == "RED_HIGH_RISK":
                        rec_base = "A0_REST" if (fresh < 55.0 or exp_phys_score < 50.0) else "A1_BENCH_SUB"
                    elif q_cur == "Q4_NON_LOAD_DECLINE":
                        rec_base = "A1_BENCH_SUB" if exp_phys_score < 58.0 else "A2_STARTER_TACTICAL_CAP"
                    elif q_cur == "Q2_OVERLOAD_RISK":
                        rec_base = "A1_BENCH_SUB" if (fresh < 58.0 or raw_m14 >= 315.0) else "A2_STARTER_TACTICAL_CAP"
                    else:
                        veteran_short_rest = (age_v >= 34.0 and eff_rest_h <= 78.0 and (fresh < 72.0 or raw_m14 >= 180.0))
                        heavy_14d = (raw_m14 >= 260.0 and eff_rest_h <= 78.0)
                        if fresh >= 72.0 and exp_phys_score >= 65.0 and not veteran_short_rest and not heavy_14d:
                            rec_base = "A3_STARTER_FULL"
                        elif raw_rec in ("A0_REST", "A1_BENCH_SUB") or veteran_short_rest or heavy_14d:
                            rec_base = "A2_STARTER_TACTICAL_CAP"
                        else:
                            rec_base = raw_rec
                else:
                    rec_base = raw_rec
            cf_table = simulate_counterfactual_freshness(
                atl_eq=atl, ctl_eq=ctl, hours_to_next=hours_after_target,
                effort_mu=mu_hat, role_metabolic=w_met,
            )

        if post_fifa and is_avail:
            p["triggers_manual_gate_10"] = True

        # Strictly additive L1 fields on player payload
        p["effort_channel"] = ch
        p["effort_obs_index"] = _effort_z_to_index(st["last_obs_z"]) if (st and not is_gk) else None
        p["effort_tact_expected_index"] = _effort_z_to_index(st["last_tact_z"]) if (st and not is_gk) else None
        p["effort_deficit_z"] = round(last_def_z, 3) if (st and not is_gk) else 0.0
        p["effort_mu_hat"] = round(mu_hat, 3) if not is_gk else 0.0
        p["effort_alert_code"] = effort_alert_code
        p["expected_physical_score"] = exp_phys_score
        p["optical_distance_km"] = st["last_dist_km"] if (st and not is_gk) else None
        p["optical_top_speed_kmh"] = st["last_top_speed_kmh"] if (st and not is_gk) else None
        p["optical_sprints"] = st["last_sprints"] if (st and not is_gk) else None
        p["rl_policy_mode"] = policy_mode
        p["rl_q_base"] = q_base
        p["rl_recommended_action_base"] = rec_base
        p["counterfactual_freshness_next"] = cf_table
        p["next_after_target_hours"] = round(hours_after_target, 1)
        p["gk_governance_code"] = gk_code
        p["post_fifa_window_alert"] = post_fifa
        enriched_count += 1

    return {
        "available": True,
        "policy_mode": policy_mode,
        "enriched_players": enriched_count,
        "next_after_target_hours": round(hours_after_target, 1),
        "optical_players_count": sum(1 for p in team_players_ml if p.get("effort_channel") == "OPTICAL_DIRECT"),
    }


def compute_single_match_effort_audit_row(
    row: Mapping[str, Any],
    *,
    base_effort_z: float,
    tl_ctx: Mapping[str, Any],
    c_sched_player: float,
    z_duels_density_lpo: float,
    poss_pct: float,
    ctx_params: Optional[Mapping[str, Any]] = None,
    rl_params: Optional[Mapping[str, Any]] = None,
    k_radar_mins: float = 28.0,
) -> Dict[str, Any]:
    """Compute honest dual-channel single-match effort observation vs tactical expectation for Post-Match Audit."""
    role = str(row.get("tactical_role") or "CM_DM")
    mins = int(row.get("minutes_played") or 0)
    if role == "GK" or mins < 15:
        ex_code = "GK_EXEMPT" if role == "GK" else "UNRATED_CAMEO"
        return {
            "effort_channel": ex_code,
            "effort_obs_index": None,
            "effort_tact_expected_index": None,
            "effort_deficit_z": 0.0,
            "effort_surprise_code": ex_code,
            "effort_alert_code": ex_code,
            "optical_distance_km": None,
            "optical_top_speed_kmh": None,
            "optical_sprints": None,
        }

    ctx_p = dict(ctx_params or {})
    rl_p = dict(rl_params or {})
    trig_z = float(rl_p.get("effort_deficit_trigger_z", -1.15))

    opt_z = compute_optical_effort_z(row)
    _, prx_z = compute_pure_locomotor_proxy_raw(row)
    ch = "OPTICAL_DIRECT" if opt_z is not None else "EVENT_LOCOMOTOR_PROXY"
    obs_z = float(opt_z) if opt_z is not None else float(prx_z)

    e_tact = _compute_single_row_tactical_effort_baseline(
        base_effort_z=base_effort_z,
        w_lead2_plus=float(tl_ctx.get("w_lead2_plus", 0.0)),
        w_trail1=float(tl_ctx.get("w_trail1", 0.0)),
        w_trail2_plus=float(tl_ctx.get("w_trail2_plus", 0.0)),
        w_man_down=float(tl_ctx.get("w_man_down", 0.0)),
        w_man_up=float(tl_ctx.get("w_man_up", 0.0)),
        c_sched_player=float(c_sched_player),
        is_starter=bool(row.get("is_starter", False)),
        z_duels_density=float(z_duels_density_lpo),
        poss_pct=float(poss_pct),
        ctx_params=ctx_p,
    )
    sigma = (0.72 if ch == "OPTICAL_DIRECT" else 0.98) * math.sqrt(90.0 / max(float(mins), 15.0))
    def_z = float(clamp((obs_z - e_tact) / max(sigma, 0.35), -3.5, 3.5))

    # Apply Empirical-Bayes minute shrinkage on displayed index so short-minute subs stay aligned with §2.4 radar!
    w_m = float(mins) / (float(mins) + max(float(k_radar_mins), 12.0))
    obs_shrunk_z = w_m * obs_z + (1.0 - w_m) * e_tact

    # Strictly directional conservation tag: NEVER label above-expected output (def_z >= 0) as "conserved/slowed down"!
    if def_z <= trig_z:
        code = "OPTICAL_EFFORT_DROP_CONFIRMED" if ch == "OPTICAL_DIRECT" else "PROXY_WATCH_SOFT"
    elif def_z >= 0.85:
        code = "ABOVE_CONTEXT_EXPECTATION"
    elif def_z < 0.0 and (float(c_sched_player) >= 0.18 or float(tl_ctx.get("w_lead2_plus", 0.0)) >= 0.50):
        code = "CONSERVED_ON_PLAN"
    else:
        code = "ON_CONTEXT_EXPECTATION"

    dist_v = row.get("distance_km")
    spd_v = row.get("top_speed_kmh")
    spr_v = row.get("sprints")
    return {
        "effort_channel": ch,
        "effort_obs_index": _effort_z_to_index(obs_shrunk_z),
        "effort_tact_expected_index": _effort_z_to_index(e_tact),
        "effort_deficit_z": round(def_z, 3),
        "effort_surprise_code": code,
        "effort_alert_code": code,
        "optical_distance_km": round(float(dist_v), 2) if (ch == "OPTICAL_DIRECT" and dist_v is not None and not pd.isna(dist_v)) else None,
        "optical_top_speed_kmh": round(float(spd_v), 1) if (ch == "OPTICAL_DIRECT" and spd_v is not None and not pd.isna(spd_v)) else None,
        "optical_sprints": int(spr_v) if (ch == "OPTICAL_DIRECT" and spr_v is not None and not pd.isna(spr_v)) else None,
    }
