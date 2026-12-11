from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.common.math_utils import clamp
from src.contracts.radar_protocol import (
    LOCKDOWN_OUTFIELD_WEIGHTS,
    ROLE_CROSS_WEIGHTS,
    ROLE_PRIMARY_WEIGHTS,
    SINGLE_MATCH_GK_AXES,
    SINGLE_MATCH_OUTFIELD_AXES,
    PlayerRadarExpectationPayload,
)
from src.engine.context.effort_features import (
    compute_optical_effort_z,
    compute_pure_locomotor_proxy_raw,
)


# Role-stratified per-90 standardization norms (mu, sd) for single-match 8-dim outfield & 5-dim GK radars
# Scale: 50 + 18 * clip(z, -2.5, 2.5) -> [5, 95]
_OUTFIELD_ROLE_NORMS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "CB": {
        "finishing": (0.10, 0.22),
        "creation": (0.18, 0.30),
        "progression": (5.5, 3.2),
        "off_duel": (0.35, 1.10),
        "def_duel": (5.2, 2.3),
        "aerial_pivot": (2.4, 1.4),
        "ball_security": (0.86, 0.08),
    },
    "FB_4BACK": {
        "finishing": (0.15, 0.26),
        "creation": (0.65, 0.60),
        "progression": (6.2, 3.4),
        "off_duel": (0.80, 1.40),
        "def_duel": (4.6, 2.1),
        "aerial_pivot": (1.2, 1.1),
        "ball_security": (0.81, 0.09),
    },
    "WB_3BACK": {
        "finishing": (0.22, 0.32),
        "creation": (0.85, 0.72),
        "progression": (6.0, 3.3),
        "off_duel": (1.10, 1.55),
        "def_duel": (4.1, 2.0),
        "aerial_pivot": (1.1, 1.1),
        "ball_security": (0.80, 0.09),
    },
    "DM_ANCHOR": {
        "finishing": (0.16, 0.25),
        "creation": (0.55, 0.55),
        "progression": (7.8, 3.8),
        "off_duel": (0.65, 1.30),
        "def_duel": (4.8, 2.1),
        "aerial_pivot": (1.3, 1.1),
        "ball_security": (0.85, 0.08),
    },
    "CM_B2B": {
        "finishing": (0.26, 0.34),
        "creation": (0.80, 0.68),
        "progression": (7.4, 3.6),
        "off_duel": (0.95, 1.45),
        "def_duel": (4.1, 2.0),
        "aerial_pivot": (1.2, 1.1),
        "ball_security": (0.82, 0.09),
    },
    "AM_W": {
        "finishing": (0.48, 0.45),
        "creation": (1.15, 0.85),
        "progression": (5.4, 3.0),
        "off_duel": (1.55, 1.80),
        "def_duel": (2.5, 1.6),
        "aerial_pivot": (0.75, 0.90),
        "ball_security": (0.76, 0.10),
    },
    "ST": {
        "finishing": (0.72, 0.55),
        "creation": (0.62, 0.58),
        "progression": (2.8, 2.1),
        "off_duel": (1.10, 1.60),
        "def_duel": (1.5, 1.2),
        "aerial_pivot": (1.8, 1.4),
        "ball_security": (0.73, 0.11),
    },
}

_GK_NORMS: Dict[str, Tuple[float, float]] = {
    "gk_shot_stopping": (0.25, 0.75),
    "gk_sweeping_claims": (1.40, 1.10),
    "pass_accuracy": (0.76, 0.11),
    "progression": (4.50, 2.80),
    "ball_security": (0.88, 0.07),
}


def _safe_num(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except Exception:
        return default


def classify_fine_tactical_role(
    coarse_role: str,
    *,
    formation: str = "",
    slot_code: str = "",
    position_ids_desc: str = "",
    prior_prog_p90: float = 0.0,
    prior_def_p90: float = 0.0,
    prior_xa_p90: float = 0.0,
) -> str:
    """
    Deterministic causal 7-tier fine tactical role resolver (strictly additive over 6-tier physiological role):
      - GK -> GK
      - CB -> CB
      - WB_FB -> WB_3BACK (3/5-back formation or WB slot) vs FB_4BACK (4-back formation)
      - CM_DM -> DM_ANCHOR vs CM_B2B using slot_code -> position_ids_desc -> causal prior prog/def vs xa ratio
      - AM_W -> AM_W
      - ST -> ST
    """
    cr = str(coarse_role or "CM_DM").strip().upper()
    if cr == "GK":
        return "GK"
    if cr == "CB":
        return "CB"
    if cr == "ST":
        return "ST"
    if cr == "AM_W":
        return "AM_W"

    sc = str(slot_code or "").strip().upper()
    pdesc = str(position_ids_desc or "").strip().upper()
    form = str(formation or "").strip()
    back_cnt = 4
    if form and form[0].isdigit():
        back_cnt = int(form[0])

    if cr == "WB_FB":
        if back_cnt in (3, 5) or any(tok in sc for tok in ("WB", "LWB", "RWB", "LM", "RM")):
            return "WB_3BACK"
        return "FB_4BACK"

    # CM_DM deterministic split: DM_ANCHOR vs CM_B2B
    if any(tok in sc for tok in ("CDM", "DM", "ANCHOR")):
        return "DM_ANCHOR"
    if any(tok in sc for tok in ("CAM", "AM", "B2B")):
        return "CM_B2B"
    if pdesc:
        tokens = [t.strip() for t in pdesc.replace("/", ",").split(",") if t.strip()]
        if tokens and tokens[0] in ("CDM", "DM"):
            return "DM_ANCHOR"
        if tokens and tokens[0] in ("CAM", "AM", "LM", "RM"):
            return "CM_B2B"
    # Causal historical profile fallback: defensive anchor / deep-lying regista vs box-to-box creator
    if prior_def_p90 >= 4.8 and prior_xa_p90 < 0.11:
        return "DM_ANCHOR"
    if prior_prog_p90 >= 7.0 and prior_def_p90 >= 4.0 and prior_xa_p90 < 0.14:
        return "DM_ANCHOR"
    if prior_prog_p90 >= 9.5 and prior_xa_p90 < 0.14:
        return "DM_ANCHOR"
    return "CM_B2B"


def _z_to_score(raw_val: float, mu: float, sd: float) -> float:
    z = clamp((float(raw_val) - float(mu)) / max(float(sd), 1e-4), -2.5, 2.5)
    return round(50.0 + 18.0 * z, 1)


def _compute_raw_axis_rates_from_agg(
    agg: Mapping[str, Any],
    *,
    fine_role: str,
    poss_pct: float,
    include_lbp: bool,
    effort_channel: str,
    effort_z_val: float,
) -> Dict[str, float]:
    """
    Compute raw per-90 / rate composites for all 8 outfield or 5 GK single-match axes.
    CRITICAL INVARIANTS:
      - `ball_security` NEVER reads FotMob `rating`!
      - `def_duel` uses bounded PAdj `clip(50 / max(100 - poss, 20), 0.70, 1.45)`.
      - `progression` respects `include_lbp` identically on BOTH expected and actual (matched subfeatures!).
      - `off_duel` counts `possession_lost` ONCE (never double-counting `dispossessed`).
    """
    mins = max(_safe_num(agg.get("minutes_played"), 0.0), 1.0)
    p90 = mins / 90.0

    if fine_role == "GK":
        gp = _safe_num(agg.get("goals_prevented"))
        saves = _safe_num(agg.get("saves"))
        sib_saves = _safe_num(agg.get("saves_inside_box"))
        div_saves = _safe_num(agg.get("diving_saves"))
        hc = _safe_num(agg.get("high_claims"))
        swp = _safe_num(agg.get("sweeper_actions"))
        pun = _safe_num(agg.get("punches"))
        p_acc = _safe_num(agg.get("passes_accurate"))
        p_tot = _safe_num(agg.get("passes_total"))
        lb_acc = _safe_num(agg.get("long_balls_acc"))
        err = _safe_num(agg.get("errors_led_shot"))
        yc = _safe_num(agg.get("yellow_cards"))
        rc = _safe_num(agg.get("red_cards"))
        touches = max(_safe_num(agg.get("touches")), p_tot, 1.0)
        lost = _safe_num(agg.get("possession_lost"))

        pass_pct = (p_acc + 15.0 * 0.76) / (p_tot + 15.0)
        keep_pct = 1.0 - clamp(lost / max(touches, 1.0), 0.0, 0.5)
        sec_raw = 0.55 * pass_pct + 0.45 * keep_pct - 0.14 * (err / p90) - 0.06 * ((yc + 2.5 * rc) / p90)
        return {
            "gk_shot_stopping": (gp + 0.14 * saves + 0.08 * sib_saves + 0.08 * div_saves) / p90,
            "gk_sweeping_claims": (1.15 * hc + 1.0 * swp + 0.65 * pun) / p90,
            "pass_accuracy": pass_pct,
            "progression": lb_acc / p90,
            "ball_security": clamp(sec_raw, 0.30, 1.0),
        }

    # Outfield 8 axes
    npxg = _safe_num(agg.get("npxg"), _safe_num(agg.get("xg")))
    xg = _safe_num(agg.get("xg"), npxg)
    xgot = _safe_num(agg.get("xgot"))
    sib = _safe_num(agg.get("shots_in_box"))
    xa = _safe_num(agg.get("xa"))
    chances = _safe_num(agg.get("chances_created"))
    cross_acc = _safe_num(agg.get("crosses_acc"))
    pf3 = _safe_num(agg.get("passes_final3rd"))
    lbp = _safe_num(agg.get("line_breaking_passes")) if include_lbp else 0.0
    p_acc = _safe_num(agg.get("passes_accurate"))
    p_tot = _safe_num(agg.get("passes_total"))
    d_succ = _safe_num(agg.get("dribbles_succ"))
    d_att = _safe_num(agg.get("dribbles_att"))
    fd = _safe_num(agg.get("fouls_drawn"))
    lost = _safe_num(agg.get("possession_lost"))
    tkl = _safe_num(agg.get("tackles_won"))
    intc = _safe_num(agg.get("interceptions"))
    blk = _safe_num(agg.get("blocks"))
    clr = _safe_num(agg.get("clearances"))
    dp = _safe_num(agg.get("dribbled_past"))
    err = _safe_num(agg.get("errors_led_shot"))
    du_w = _safe_num(agg.get("duels_won"))
    du_t = _safe_num(agg.get("duels_total"))
    ae_w = _safe_num(agg.get("aerials_won"))
    ae_t = _safe_num(agg.get("aerials_total"))
    gd_w = max(du_w - ae_w, 0.0)
    gd_t = max(du_t - ae_t, 0.0)
    yc = _safe_num(agg.get("yellow_cards"))
    rc = _safe_num(agg.get("red_cards"))
    fc = _safe_num(agg.get("fouls_committed"))
    touches = max(_safe_num(agg.get("touches")), p_tot + d_att + du_t, 1.0)

    # Role prior pass accuracy for Beta-Binomial k_pass=15 shrinkage
    role_pass_prior = _OUTFIELD_ROLE_NORMS.get(fine_role, _OUTFIELD_ROLE_NORMS["CM_B2B"])["ball_security"][0]
    pass_pct = (p_acc + 15.0 * role_pass_prior) / (p_tot + 15.0)
    drib_pct = (d_succ + 3.0 * 0.50) / (d_att + 3.0)
    ground_pct = (gd_w + 5.0 * 0.52) / (gd_t + 5.0)
    aerial_pct = (ae_w + 4.0 * 0.50) / (ae_t + 4.0)

    # Bounded PAdj for defensive volume
    padj = clamp(50.0 / max(100.0 - float(poss_pct), 20.0), 0.70, 1.45)

    fin_raw = (npxg + 0.35 * (xgot - xg) + 0.10 * sib) / p90
    cre_raw = (xa + 0.16 * chances + 0.14 * cross_acc) / p90
    if include_lbp:
        prog_raw = (0.75 * pf3 + 0.65 * lbp) / p90 + 3.0 * (pass_pct - role_pass_prior)
    else:
        # Matched subfeature renormalization when match lacks line_breaking_passes!
        prog_raw = (1.18 * pf3) / p90 + 3.5 * (pass_pct - role_pass_prior)
    off_duel_raw = (1.10 * d_succ + 0.55 * fd - 0.12 * lost) / p90 + 1.2 * (drib_pct - 0.50)
    def_duel_raw = (
        padj * (tkl + intc + blk + 0.5 * clr) / p90
        + 3.2 * (ground_pct - 0.52)
        - 0.75 * (dp / p90)
        - 1.20 * (err / p90)
    )
    aer_raw = (ae_w / p90) + 1.8 * (aerial_pct - 0.50)
    keep_pct = 1.0 - clamp(lost / max(touches, 1.0), 0.0, 0.55)
    sec_raw = (
        0.55 * pass_pct
        + 0.45 * keep_pct
        - 0.12 * (err / p90)
        - 0.045 * ((yc + 2.5 * rc) / p90)
        - 0.015 * (fc / p90)
    )

    return {
        "finishing": fin_raw,
        "creation": cre_raw,
        "progression": prog_raw,
        "off_duel": off_duel_raw,
        "def_duel": def_duel_raw,
        "aerial_pivot": aer_raw,
        "physical": float(effort_z_val),
        "ball_security": clamp(sec_raw, 0.25, 1.0),
    }


def _rates_to_scores(raw_rates: Mapping[str, float], fine_role: str) -> Dict[str, float]:
    if fine_role == "GK":
        return {ax: _z_to_score(raw_rates[ax], *_GK_NORMS[ax]) for ax in SINGLE_MATCH_GK_AXES}
    norms = _OUTFIELD_ROLE_NORMS.get(fine_role, _OUTFIELD_ROLE_NORMS["CM_B2B"])
    out: Dict[str, float] = {}
    for ax in SINGLE_MATCH_OUTFIELD_AXES:
        if ax == "physical":
            out[ax] = round(clamp(50.0 + 18.0 * clamp(float(raw_rates["physical"]), -2.5, 2.5), 5.0, 95.0), 1)
        else:
            out[ax] = _z_to_score(raw_rates[ax], *norms[ax])
    return out


def compute_player_multidim_radar(
    *,
    player_id: int,
    player_name: str,
    coarse_role: str,
    season_history_df: pd.DataFrame,
    context_multipliers: Mapping[str, float],
    tl_ctx: Mapping[str, Any],
    poss_pct: float = 50.0,
    actual_match_row: Optional[Mapping[str, Any]] = None,
    formation: str = "",
    slot_code: str = "",
    position_ids_desc: str = "",
    minutes_for_shrink: float = 90.0,
    k_radar_mins: float = 30.0,
    context_conserved_flag: bool = False,
    scalar_status: str = "",
) -> Dict[str, Any]:
    """
    Pure Pass-2 Multi-Dimensional Single-Match Player Radar Engine (Pre-Match & Post-Match unified):
      - Strictly preserves matched subfeatures (`has_line_breaking_passes`) & matched effort channel
        (`OPTICAL_DIRECT` vs `OPTICAL_DIRECT`, else `EVENT_LOCOMOTOR_PROXY` vs `EVENT_LOCOMOTOR_PROXY`).
      - Separates `season_baseline_scores`, `context_expected_scores`, `actual_scores`, and `delta_scores`.
      - Computes primary-role vs cross-role weighted deltas with lockdown simplex shift, dual-track
        maturity/reliability tiers, SE-adjusted divergence guard, and `CROSS_ROLE_BOOST_PRIMARY_SLIP`
        defensive-slip detection.
    """
    hist = season_history_df if season_history_df is not None else pd.DataFrame()
    prior_mins = float(hist["minutes_played"].fillna(0).astype(float).sum()) if not hist.empty else 0.0
    maturity_tier = "CORE_ESTABLISHED" if prior_mins >= 270.0 else "PROSPECT_SMALL_SAMPLE"

    # Prior aggregates for fine role & baseline
    p_agg: Dict[str, float] = {}
    if not hist.empty and prior_mins > 0.0:
        for col in (
            "minutes_played", "npxg", "xg", "xgot", "shots_in_box", "xa", "chances_created",
            "crosses_acc", "passes_final3rd", "line_breaking_passes", "passes_accurate", "passes_total",
            "dribbles_succ", "dribbles_att", "fouls_drawn", "possession_lost", "tackles_won",
            "interceptions", "blocks", "clearances", "dribbled_past", "errors_led_shot",
            "duels_won", "duels_total", "aerials_won", "aerials_total", "yellow_cards", "red_cards",
            "fouls_committed", "touches", "goals_prevented", "saves", "saves_inside_box",
            "diving_saves", "high_claims", "sweeper_actions", "punches", "long_balls_acc",
        ):
            if col in hist.columns:
                p_agg[col] = float(hist[col].fillna(0).astype(float).sum())
            else:
                p_agg[col] = 0.0
        # Handle npxg fallback if older fixture rows had 0 npxg while xg > 0
        if p_agg.get("npxg", 0.0) <= 0.0 and p_agg.get("xg", 0.0) > 0.0:
            p_agg["npxg"] = p_agg["xg"]
    else:
        p_agg["minutes_played"] = 0.0

    # Determine fine 7-tier role causally
    p90_h = max(prior_mins / 90.0, 1.0)
    fine_role = classify_fine_tactical_role(
        coarse_role,
        formation=formation,
        slot_code=slot_code,
        position_ids_desc=position_ids_desc,
        prior_prog_p90=(p_agg.get("passes_final3rd", 0.0) + p_agg.get("line_breaking_passes", 0.0)) / p90_h if prior_mins > 0 else 0.0,
        prior_def_p90=(p_agg.get("tackles_won", 0.0) + p_agg.get("interceptions", 0.0) + p_agg.get("blocks", 0.0)) / p90_h if prior_mins > 0 else 0.0,
        prior_xa_p90=p_agg.get("xa", 0.0) / p90_h if prior_mins > 0 else 0.0,
    )
    is_gk = (fine_role == "GK")
    axes = SINGLE_MATCH_GK_AXES if is_gk else SINGLE_MATCH_OUTFIELD_AXES

    # Matched subfeature check (`has_line_breaking_passes`)
    actual_has_lbp = (
        bool(actual_match_row.get("has_line_breaking_passes", True))
        if actual_match_row is not None
        else True
    )
    hist_has_lbp = (
        bool(hist["has_line_breaking_passes"].fillna(True).astype(bool).any())
        if (not hist.empty and "has_line_breaking_passes" in hist.columns)
        else True
    )
    include_lbp = bool(actual_has_lbp and hist_has_lbp)

    # Matched effort channel check (never compare optical actual against proxy prior!)
    actual_opt_z = compute_optical_effort_z(actual_match_row) if actual_match_row is not None else None
    hist_opt_vals: List[float] = []
    hist_prx_vals: List[float] = []
    if not hist.empty and not is_gk:
        for _, hr in hist.iterrows():
            if float(hr.get("minutes_played") or 0.0) < 15.0:
                continue
            oz = compute_optical_effort_z(hr.to_dict())
            if oz is not None:
                hist_opt_vals.append(oz)
            _, pz = compute_pure_locomotor_proxy_raw(hr.to_dict())
            hist_prx_vals.append(pz)

    if actual_opt_z is not None and len(hist_opt_vals) >= 1:
        effort_channel = "OPTICAL_DIRECT"
        base_eff_z = float(sum(hist_opt_vals) / (len(hist_opt_vals) + 2.0))
        act_eff_z = float(actual_opt_z)
    else:
        effort_channel = "GK_EXEMPT" if is_gk else "EVENT_LOCOMOTOR_PROXY"
        base_eff_z = float(sum(hist_prx_vals) / (len(hist_prx_vals) + 3.0)) if hist_prx_vals else 0.0
        act_eff_z = float(compute_pure_locomotor_proxy_raw(actual_match_row)[1]) if (actual_match_row is not None and not is_gk) else 0.0

    # Season baseline raw rates (EB-shrunk toward role norm by prior_mins / (prior_mins + 270))
    norms = _GK_NORMS if is_gk else _OUTFIELD_ROLE_NORMS.get(fine_role, _OUTFIELD_ROLE_NORMS["CM_B2B"])
    if prior_mins > 0.0:
        hist_poss = float(hist["possession_pct"].dropna().mean()) if ("possession_pct" in hist.columns and hist["possession_pct"].notna().any()) else 50.0
        raw_season_unshrunk = _compute_raw_axis_rates_from_agg(
            p_agg,
            fine_role=fine_role,
            poss_pct=hist_poss,
            include_lbp=include_lbp,
            effort_channel=effort_channel,
            effort_z_val=base_eff_z,
        )
        w_eb = prior_mins / (prior_mins + 270.0)
        raw_season: Dict[str, float] = {}
        for ax in axes:
            pri_mu = 0.0 if ax == "physical" else float(norms[ax][0])
            raw_season[ax] = w_eb * float(raw_season_unshrunk[ax]) + (1.0 - w_eb) * pri_mu
    else:
        raw_season = {ax: (0.0 if ax == "physical" else float(norms[ax][0])) for ax in axes}

    season_scores = _rates_to_scores(raw_season, fine_role)

    # Apply Stage-D context multipliers to build `context_expected_scores`
    m_att = float(context_multipliers.get("m_att", 1.0))
    m_prog = float(context_multipliers.get("m_prog", 1.0))
    m_def = float(context_multipliers.get("m_def_vol", 1.0))
    m_sec = float(context_multipliers.get("m_sec", 1.0))
    d_eff = float(context_multipliers.get("delta_eff_tact", 0.0))

    def _signed_mult(val: float, mult: float) -> float:
        return val * mult if val >= 0.0 else val / max(mult, 0.5)

    raw_expected = dict(raw_season)
    if is_gk:
        raw_expected["gk_shot_stopping"] = raw_season["gk_shot_stopping"]
        raw_expected["progression"] = _signed_mult(raw_season["progression"], m_prog)
        raw_expected["ball_security"] = clamp(raw_season["ball_security"] * (1.0 + 0.15 * (m_sec - 1.0)), 0.30, 0.99)
    else:
        for ax in ("finishing", "creation", "off_duel"):
            raw_expected[ax] = _signed_mult(raw_season[ax], m_att)
        raw_expected["progression"] = _signed_mult(raw_season["progression"], m_prog)
        raw_expected["def_duel"] = _signed_mult(raw_season["def_duel"], m_def)
        raw_expected["aerial_pivot"] = _signed_mult(raw_season["aerial_pivot"], 0.65 * m_def + 0.35)
        raw_expected["physical"] = clamp(raw_season["physical"] + d_eff, -2.5, 2.5)
        raw_expected["ball_security"] = clamp(raw_season["ball_security"] * (1.0 + 0.25 * (m_sec - 1.0)), 0.30, 0.99)

    expected_scores = _rates_to_scores(raw_expected, fine_role)

    # Sample reliability tier based on actual/expected minutes
    m_eval = float(actual_match_row.get("minutes_played") or 0.0) if actual_match_row is not None else float(minutes_for_shrink)
    if m_eval >= 60.0:
        reliability = "HIGH"
    elif m_eval >= 30.0:
        reliability = "MEDIUM"
    elif m_eval >= 15.0:
        reliability = "LOW_SUB_SHRUNK"
    else:
        reliability = "UNRATED_CAMEO"

    # Compute actual_scores & shrunk delta_scores when post-match row provided
    actual_scores: Dict[str, float] = {}
    delta_scores: Dict[str, float] = {}
    primary_delta = 0.0
    cross_delta = 0.0
    divergence_code = "PRIMARY_SOLID_MATCH"

    if actual_match_row is not None:
        if reliability == "UNRATED_CAMEO":
            divergence_code = "UNRATED_CAMEO"
        else:
            raw_actual = _compute_raw_axis_rates_from_agg(
                actual_match_row,
                fine_role=fine_role,
                poss_pct=poss_pct,
                include_lbp=include_lbp,
                effort_channel=effort_channel,
                effort_z_val=act_eff_z,
            )
            unshrunk_act_scores = _rates_to_scores(raw_actual, fine_role)
            # Empirical-Bayes single-match shrinkage toward context_expected_scores by m / (m + k_radar)
            w_m = m_eval / (m_eval + max(float(k_radar_mins), 12.0))
            for ax in axes:
                sc_shrunk = round(w_m * unshrunk_act_scores[ax] + (1.0 - w_m) * expected_scores[ax], 1)
                actual_scores[ax] = sc_shrunk
                d_val = round(sc_shrunk - expected_scores[ax], 1)
                delta_scores[ax] = 0.0 if abs(d_val) < 0.05 else d_val

            # Primary & Cross role weights with lockdown simplex shift when protecting lead / man-down
            pri_w = dict(ROLE_PRIMARY_WEIGHTS.get(fine_role, ROLE_PRIMARY_WEIGHTS["CM_B2B"]))
            crs_w = dict(ROLE_CROSS_WEIGHTS.get(fine_role, ROLE_CROSS_WEIGHTS["CM_B2B"]))
            if not is_gk:
                w_l2 = float(tl_ctx.get("w_lead2_plus", 0.0))
                w_l1_l = float(tl_ctx.get("w_lead1_late", 0.0))
                w_md = float(tl_ctx.get("w_man_down", 0.0))
                alpha_lock = clamp(0.32 * w_l2 + 0.25 * w_l1_l + 0.35 * w_md, 0.0, 0.35)
                if alpha_lock > 0.01:
                    shifted: Dict[str, float] = {}
                    all_k = set(pri_w.keys()) | set(LOCKDOWN_OUTFIELD_WEIGHTS.keys())
                    for k in all_k:
                        shifted[k] = (1.0 - alpha_lock) * pri_w.get(k, 0.0) + alpha_lock * LOCKDOWN_OUTFIELD_WEIGHTS.get(k, 0.0)
                    tot_s = sum(shifted.values())
                    pri_w = {k: v / max(tot_s, 1e-6) for k, v in shifted.items() if v > 1e-6}

            # Asymmetric garbage-time leverage discount ONLY on positive attacking overperformance
            lev = float(clamp(float(tl_ctx.get("leverage_weight", 1.0)), 0.30, 1.0))

            def _adj_delta(ax: str) -> float:
                d = float(delta_scores.get(ax, 0.0))
                if (not is_gk) and ax in ("finishing", "creation", "off_duel") and d > 0.0:
                    return d * lev
                return d

            primary_delta = round(sum(wt * _adj_delta(ax) for ax, wt in pri_w.items()), 2)
            cross_delta = round(sum(wt * _adj_delta(ax) for ax, wt in crs_w.items()), 2)
            if abs(primary_delta) < 0.05:
                primary_delta = 0.0
            if abs(cross_delta) < 0.05:
                cross_delta = 0.0

            # Exposure-adjusted SE gate (|delta| >= 6.0 and |z_role| >= 1.25 prevents 18m cameo false alarms)
            se_role = 7.5 * math.sqrt(90.0 / max(m_eval, 15.0))
            z_pri = primary_delta / max(se_role, 1.0)
            z_crs = cross_delta / max(se_role, 1.0)

            sc_status_u = str(scalar_status or "").strip().upper()
            if is_gk:
                # GK is NEVER labeled CONTEXT_CONSERVED_ON_PLAN (zero locomotor conservation)
                if primary_delta >= 4.0:
                    divergence_code = "PRIMARY_OVERPERFORM"
                elif primary_delta <= -4.0:
                    divergence_code = "PRIMARY_UNDERPERFORM"
                else:
                    divergence_code = "PRIMARY_SOLID_MATCH"
            else:
                # Defensive-slip cross-role guard: ONLY for roles where def_duel is a PRIMARY tactical duty
                # (CB, FB_4BACK, WB_3BACK, DM_ANCHOR, CM_B2B), NEVER for ST/AM_W whose primary role is attacking!
                def_is_primary = float(pri_w.get("def_duel", 0.0)) >= 0.15
                def_d = float(delta_scores.get("def_duel", 0.0))
                att_d = max(float(delta_scores.get("finishing", 0.0)), float(delta_scores.get("creation", 0.0)))
                explicit_def_slip_att_boost = (
                    def_is_primary
                    and (m_eval >= 30.0)
                    and (def_d <= -12.0)
                    and (att_d >= 12.0)
                    and (primary_delta <= -2.0)
                )
                worst_pri_ax = min((float(delta_scores.get(ax, 0.0)) for ax in pri_w), default=0.0)

                if explicit_def_slip_att_boost or (primary_delta <= -6.0 and z_pri <= -1.25 and cross_delta >= 6.0 and z_crs >= 1.25):
                    divergence_code = "CROSS_ROLE_BOOST_PRIMARY_SLIP"
                elif primary_delta >= 6.0 and z_pri >= 1.25:
                    divergence_code = "PRIMARY_OVERPERFORM"
                elif primary_delta <= -6.0 and z_pri <= -1.25:
                    divergence_code = "PRIMARY_UNDERPERFORM"
                elif cross_delta >= 6.0 and z_crs >= 1.25 and primary_delta >= -2.5:
                    divergence_code = "CROSS_ROLE_BOOST_PRIMARY_SOLID"
                elif primary_delta <= -2.5 and worst_pri_ax <= -12.0:
                    divergence_code = "PRIMARY_TIGHT_PRESSURE"
                elif context_conserved_flag and abs(primary_delta) < 6.0 and sc_status_u != "OVERPERFORMED":
                    divergence_code = "CONTEXT_CONSERVED_ON_PLAN"
                else:
                    divergence_code = "PRIMARY_SOLID_MATCH"

    payload = PlayerRadarExpectationPayload(
        player_id=int(player_id),
        player_name=str(player_name),
        fine_role=fine_role,
        is_gk=is_gk,
        axes=axes,
        season_baseline_scores=season_scores,
        context_expected_scores=expected_scores,
        actual_scores=actual_scores,
        delta_scores=delta_scores,
        primary_role_delta=primary_delta,
        cross_role_delta=cross_delta,
        role_divergence_code=divergence_code,
        baseline_maturity_tier=maturity_tier,
        sample_reliability=reliability,
        effort_channel=effort_channel,
        matched_subfeatures={
            "line_breaking_passes": include_lbp,
            "optical_direct_effort": effort_channel == "OPTICAL_DIRECT",
        },
    )
    out = payload.to_dict()
    # Attach optical verification card strictly when actual match has real optical tracking
    if actual_match_row is not None and actual_opt_z is not None:
        out["optical_verification_card"] = {
            "distance_km": round(float(actual_match_row["distance_km"]), 2) if pd.notna(actual_match_row.get("distance_km")) else None,
            "top_speed_kmh": round(float(actual_match_row["top_speed_kmh"]), 1) if pd.notna(actual_match_row.get("top_speed_kmh")) else None,
            "sprints": int(actual_match_row["sprints"]) if pd.notna(actual_match_row.get("sprints")) else None,
        }
    else:
        out["optical_verification_card"] = None
    return out
