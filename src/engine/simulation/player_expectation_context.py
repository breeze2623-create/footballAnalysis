from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.common.math_utils import clamp
from src.engine.context.schedule_conservation import (
    compute_player_conservation_elasticity,
    compute_schedule_conservation,
)
from src.engine.context.timeline import integrate_mc_player_context, integrate_player_timeline


def compute_context_multipliers(
    *,
    tl_ctx: Mapping[str, Any],
    c_sched_player: float,
    is_starter: bool,
    role: str,
    poss_pct: float = 50.0,
    z_duels_density: float = 0.0,
    ctx_params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """
    Pure numeric Pass-2 orthogonal context multipliers (Stage-D calibrated):
      - M_att: finishing / creation / off_duel
      - M_prog: progression (decoupled from defensive volume)
      - M_def_vol: def_duel / aerial_pivot (no rigid lead2 >= 0 assumption)
      - M_sec: ball_security & zero-error control
      - delta_eff_tact: tactical effort baseline shift (strictly free of ATL!)
    """
    p = ctx_params or {}
    w_l2 = float(tl_ctx.get("w_lead2_plus", 0.0))
    w_l1 = float(tl_ctx.get("w_lead1", 0.0))
    w_l1_l = float(tl_ctx.get("w_lead1_late", w_l1 * float(tl_ctx.get("w_late", 0.0))))
    w_t1 = float(tl_ctx.get("w_trail1", 0.0))
    w_t2 = float(tl_ctx.get("w_trail2_plus", 0.0))
    w_md = float(tl_ctx.get("w_man_down", 0.0))
    w_mu = float(tl_ctx.get("w_man_up", 0.0))
    s_sub = 0.0 if bool(is_starter) else 1.0
    non_st = 0.0 if str(role or "").upper() == "ST" else 1.0
    cs = float(clamp(c_sched_player, 0.0, 1.0))
    poss_s = (float(poss_pct) - 50.0) / 50.0
    oop_s = (50.0 - float(poss_pct)) / 50.0

    lin_att = (
        float(p.get("att_lead2_beta", -0.28)) * w_l2
        + float(p.get("att_lead1_late_beta", -0.18)) * w_l1_l
        + float(p.get("att_trail1_beta", 0.16)) * w_t1
        + float(p.get("att_trail2_beta", 0.08)) * w_t2
        + float(p.get("att_man_down_beta", -0.35)) * w_md
        + float(p.get("att_man_up_beta", 0.25)) * w_mu
        + float(p.get("att_cons_beta", -0.22)) * cs
        + float(p.get("att_sub_beta", 0.10)) * s_sub * (1.0 - w_l2)
    )
    m_att = math.exp(clamp(lin_att, -1.1, 0.9))

    lin_prog = (
        float(p.get("prog_lead2_beta", -0.20)) * w_l2
        + float(p.get("prog_cons_beta", -0.16)) * cs
        + float(p.get("prog_trail1_beta", 0.14)) * w_t1
        + float(p.get("prog_man_down_beta", -0.30)) * w_md
        + float(p.get("prog_man_up_beta", 0.20)) * w_mu
        + float(p.get("prog_poss_beta", 0.35)) * poss_s
    )
    m_prog = math.exp(clamp(lin_prog, -1.1, 0.9))

    lin_def = (
        float(p.get("def_lead2_beta", -0.06)) * w_l2
        + float(p.get("def_lead1_late_beta", 0.14)) * w_l1_l
        + float(p.get("def_man_down_beta", 0.25)) * w_md * non_st
        + float(p.get("def_man_up_beta", -0.22)) * w_mu
        + float(p.get("def_poss_beta", 0.40)) * oop_s
    )
    m_def = math.exp(clamp(lin_def, -1.1, 0.9))

    sec_b = float(p.get("sec_lead2_beta", 0.08))
    m_sec = math.exp(clamp(sec_b * (w_l2 + 0.60 * cs), -0.30, 0.35))

    d_eff = (
        float(p.get("eff_lead2_beta", -0.35)) * w_l2
        + float(p.get("eff_trail1_beta", 0.20)) * w_t1
        + float(p.get("eff_trail2_beta", 0.05)) * w_t2
        + float(p.get("eff_man_down_beta", 0.30)) * w_md
        + float(p.get("eff_man_up_beta", -0.20)) * w_mu
        + float(p.get("eff_cons_beta", -0.30)) * cs
        + float(p.get("eff_sub_burst_beta", 0.22)) * s_sub * (1.0 - 0.75 * w_l2)
        + float(p.get("eff_tempo_beta", 0.22)) * float(z_duels_density)
        + float(p.get("eff_poss_beta", 0.18)) * oop_s
    )

    return {
        "m_att": round(m_att, 4),
        "m_prog": round(m_prog, 4),
        "m_def_vol": round(m_def, 4),
        "m_sec": round(m_sec, 4),
        "delta_eff_tact": round(clamp(d_eff, -1.6, 1.4), 4),
    }


def compute_context_expected_rating(
    *,
    base_rating: float,
    minutes: float,
    is_starter: bool,
    entry_gd: float,
    team_net_edge_no_env: float,
    c_sched_player: float,
    red_cards: int = 0,
    ctx_params: Optional[Mapping[str, Any]] = None,
) -> float:
    """
    Continuous minute-exposure compressed + strictly exogenous entry_gd rating expectation:
      - Red-card exemption: if player got red-carded, w_m = 1.0 (never lowers bar for early sending off!)
      - Consistent sign with §7 ParamSpace: `+ rating_cons_beta * c_sched_player` where `rating_cons_beta <= 0`.
    """
    p = ctx_params or {}
    r0 = float(p.get("rating_anchor", 6.35))
    gamma_m = float(p.get("rating_min_gamma", 0.62))
    m_clamped = clamp(float(minutes or 1.0), 1.0, 90.0)
    w_m = 1.0 if int(red_cards or 0) >= 1 else ((m_clamped / 90.0) ** gamma_m)

    s_sub = 0.0 if bool(is_starter) else 1.0
    b_sub = float(p.get("rating_sub_offset", -0.08))
    b_net = float(p.get("rating_net_beta", 0.18))
    b_egd = float(p.get("rating_egd_beta", 0.04))
    b_cons = float(p.get("rating_cons_beta", -0.18))  # strictly <= 0

    pred = (
        r0
        + (float(base_rating) - r0) * w_m
        + b_sub * s_sub
        + b_net * float(clamp(team_net_edge_no_env, -1.8, 1.8)) * w_m
        + b_egd * float(clamp(entry_gd, -3.0, 3.0)) * s_sub
        + b_cons * float(clamp(c_sched_player, 0.0, 1.0))
    )
    return round(clamp(pred, 5.2, 8.6), 2)


def compute_prematch_mc_player_context(
    *,
    mc_timeline_15m: Mapping[str, Any],
    is_starter: bool,
    expected_mins: float,
    role: str,
    base_rating: float,
    team_net_edge_no_env: float,
    u_curr: float,
    u_next: float,
    hours_to_next: Optional[float],
    upcoming_matches_10d: int,
    is_dead_rubber: bool,
    player_elasticity: float,
    xi_mean_elasticity: float,
    expected_poss_pct: float = 50.0,
    expected_z_tempo: float = 0.0,
    ctx_params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pre-Match Player Context Expectation using MC 15m game-state trajectory integration (zero Jensen distortion)
    and Double-Counting Invariant #4:
      - Unconditional team-wide conservation is already in Engine 3.5 `our_residual_intensity_mod` / `exp_npxg_for`.
      - Player attacking multiplier consumes ONLY zero-mean relative elasticity (e_i - e_bar_XI) +
        lead-conditional conservation share (1 - theta_base) * u_safe, keeping sum(exp_xg) == exp_npxg_for exact!
    """
    p = ctx_params or {}
    sub_on_est = 0 if is_starter else int(round(max(90.0 - float(expected_mins or 20.0), 50.0)))
    tl_ctx = integrate_mc_player_context(
        mc_timeline_15m or {},
        is_starter=is_starter,
        expected_mins=expected_mins,
        sub_on_min_est=sub_on_est,
    )

    cs_full = compute_schedule_conservation(
        u_curr=u_curr,
        u_next=u_next,
        hours_to_next=hours_to_next,
        upcoming_matches_10d=upcoming_matches_10d,
        w_lead2_plus=float(tl_ctx["w_lead2_plus"]),
        w_lead1=float(tl_ctx["w_lead1"]),
        w_trail=float(tl_ctx["w_trail"]),
        is_dead_rubber=is_dead_rubber,
        player_elasticity=player_elasticity,
        params=p,
    )
    # Orthogonal attacking conservation (zero-mean relative elasticity + conditional lead term)
    theta_base = float(clamp(float(p.get("sched_base_conserv", 0.32)), 0.10, 0.50))
    theta_safe = 1.0 - theta_base
    rel_e = float(player_elasticity) - float(xi_mean_elasticity)
    c_sched_att_orth = clamp(
        (
            float(cs_full["u_time"]) * float(cs_full["g_rel"]) * theta_base * max(rel_e, -0.50)
            + float(cs_full["u_time"]) * float(u_next) * theta_safe * float(cs_full["u_safe"]) * float(player_elasticity)
        )
        * max(0.0, 1.0 - float(tl_ctx["w_trail"])),
        -0.35,
        1.0,
    )

    # Exact bucket-averaged E[exp(beta'W)] over 5 scoreline states to eliminate Jensen distortion
    state_probs = (
        ("lead2_plus", float(tl_ctx["w_lead2_plus"]), {"w_lead2_plus": 1.0, "w_lead1": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0}),
        ("lead1", float(tl_ctx["w_lead1"]), {"w_lead2_plus": 0.0, "w_lead1": 1.0, "w_lead1_late": float(tl_ctx["w_late"]), "w_trail1": 0.0, "w_trail2_plus": 0.0}),
        ("draw", float(tl_ctx["w_draw"]), {"w_lead2_plus": 0.0, "w_lead1": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0}),
        ("trail1", float(tl_ctx["w_trail1"]), {"w_lead2_plus": 0.0, "w_lead1": 0.0, "w_lead1_late": 0.0, "w_trail1": 1.0, "w_trail2_plus": 0.0}),
        ("trail2_plus", float(tl_ctx["w_trail2_plus"]), {"w_lead2_plus": 0.0, "w_lead1": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 1.0}),
    )
    m_att_mc = 0.0
    m_prog_mc = 0.0
    m_def_mc = 0.0
    m_sec_mc = 0.0
    d_eff_mc = 0.0
    p_sum = 0.0
    for _, prob, st_ctx in state_probs:
        if prob <= 1e-6:
            continue
        loc_tl = {**tl_ctx, **st_ctx}
        ms = compute_context_multipliers(
            tl_ctx=loc_tl,
            c_sched_player=max(c_sched_att_orth, 0.0),
            is_starter=is_starter,
            role=role,
            poss_pct=expected_poss_pct,
            z_duels_density=expected_z_tempo,
            ctx_params=p,
        )
        m_att_mc += prob * ms["m_att"]
        m_prog_mc += prob * ms["m_prog"]
        m_def_mc += prob * ms["m_def_vol"]
        m_sec_mc += prob * ms["m_sec"]
        d_eff_mc += prob * ms["delta_eff_tact"]
        p_sum += prob

    if p_sum > 1e-6:
        m_att_mc /= p_sum
        m_prog_mc /= p_sum
        m_def_mc /= p_sum
        m_sec_mc /= p_sum
        d_eff_mc /= p_sum
    else:
        m_att_mc = m_prog_mc = m_def_mc = m_sec_mc = 1.0
        d_eff_mc = 0.0

    exp_rating = compute_context_expected_rating(
        base_rating=base_rating,
        minutes=expected_mins,
        is_starter=is_starter,
        entry_gd=float(tl_ctx["entry_gd"]),
        team_net_edge_no_env=team_net_edge_no_env,
        c_sched_player=float(cs_full["c_sched_player"]),
        red_cards=0,
        ctx_params=p,
    )

    return {
        "mode": "pre_match",
        "timeline_context": tl_ctx,
        "schedule_conservation": cs_full,
        "c_sched_player": float(cs_full["c_sched_player"]),
        "c_sched_att_orthogonal": round(c_sched_att_orth, 4),
        "multipliers": {
            "m_att": round(m_att_mc, 4),
            "m_prog": round(m_prog_mc, 4),
            "m_def_vol": round(m_def_mc, 4),
            "m_sec": round(m_sec_mc, 4),
            "delta_eff_tact": round(d_eff_mc, 4),
        },
        "expected_rating": exp_rating,
        "is_short_sub_exposure": bool((not is_starter) or float(expected_mins) < 45.0),
    }


def compute_postmatch_player_context(
    *,
    timeline_events: Any,
    is_home: bool,
    is_starter: bool,
    sub_on_min: int,
    sub_off_min: int,
    minutes_played: int,
    total_mins: int,
    player_id: int,
    role: str,
    base_rating: float,
    team_net_edge_no_env: float,
    u_curr: float,
    u_next: float,
    hours_to_next: Optional[float],
    upcoming_matches_10d: int,
    is_dead_rubber: bool,
    player_elasticity: float,
    poss_actual: float = 50.0,
    z_duels_density_lpo: float = 0.0,
    red_cards: int = 0,
    fallback_goals_for: Optional[int] = None,
    fallback_goals_against: Optional[int] = None,
    ctx_params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Post-Match Context-Conditional Player Expectation:
      - Uses Leave-Player-Goal-Out per-period timeline integration (`exclude_player_goal_id=player_id`).
      - Uses strictly exogenous `entry_gd` (never in-match average GD) for `E[rating | ctx]`.
      - Red-card exemption: `red_cards >= 1` disables minute compression (`w_m = 1.0`).
      - Produces clean 3-stage bridge tags & context conservation code (`CONTEXT_CONSERVED`).
    """
    p = ctx_params or {}
    tl_ctx = integrate_player_timeline(
        timeline_events,
        is_home=is_home,
        sub_on_min=sub_on_min,
        sub_off_min=sub_off_min,
        minutes_played=minutes_played,
        total_mins=total_mins,
        is_starter=is_starter,
        player_id=player_id,
        exclude_player_goal_id=player_id,
        fallback_goals_for=fallback_goals_for,
        fallback_goals_against=fallback_goals_against,
    )

    cs_full = compute_schedule_conservation(
        u_curr=u_curr,
        u_next=u_next,
        hours_to_next=hours_to_next,
        upcoming_matches_10d=upcoming_matches_10d,
        w_lead2_plus=float(tl_ctx["w_lead2_plus"]),
        w_lead1=float(tl_ctx["w_lead1"]),
        w_trail=float(tl_ctx["w_trail"]),
        is_dead_rubber=is_dead_rubber,
        player_elasticity=player_elasticity,
        params=p,
    )

    mults = compute_context_multipliers(
        tl_ctx=tl_ctx,
        c_sched_player=float(cs_full["c_sched_player"]),
        is_starter=is_starter,
        role=role,
        poss_pct=poss_actual,
        z_duels_density=z_duels_density_lpo,
        ctx_params=p,
    )

    exp_rating = compute_context_expected_rating(
        base_rating=base_rating,
        minutes=float(minutes_played),
        is_starter=is_starter,
        entry_gd=float(tl_ctx["entry_gd"]),
        team_net_edge_no_env=team_net_edge_no_env,
        c_sched_player=float(cs_full["c_sched_player"]),
        red_cards=red_cards,
        ctx_params=p,
    )

    # Neutral-state rating (for transparent 3-stage bridge: season -> neutral_pre -> context_conditional)
    pre_rating_neutral = compute_context_expected_rating(
        base_rating=base_rating,
        minutes=90.0,
        is_starter=True,
        entry_gd=0.0,
        team_net_edge_no_env=team_net_edge_no_env,
        c_sched_player=0.0,
        red_cards=0,
        ctx_params=p,
    )

    context_conserved = bool(
        str(role or "").upper() != "GK"
        and (float(tl_ctx["w_lead2_plus"]) >= 0.50 or float(cs_full["c_sched_player"]) >= 0.16)
        and int(red_cards or 0) == 0
    )

    return {
        "mode": "post_match",
        "timeline_context": tl_ctx,
        "schedule_conservation": cs_full,
        "c_sched_player": float(cs_full["c_sched_player"]),
        "multipliers": mults,
        "pre_rating_neutral": pre_rating_neutral,
        "expected_rating": exp_rating,
        "context_conserved_flag": context_conserved,
        "is_short_sub_exposure": bool((not is_starter) or int(minutes_played) < 45),
        "leverage_weight": float(tl_ctx.get("leverage_weight", 1.0)),
    }
