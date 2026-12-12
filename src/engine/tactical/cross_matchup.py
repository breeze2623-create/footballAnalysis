from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.math_utils import CHANNEL_KEYS, clamp
from src.contracts.engine_protocol import ConfidenceTier, FactorContribution, FactorDomain
from src.engine.simulation.expectation import TACTICAL_MOD_MAX, TACTICAL_MOD_MIN
from src.engine.tactical.coach_profiler import formation_family
from src.storage.repositories import StorageFacade


K_SHRINK = 8.0
MIN_CELL_N = 3


def _eb_shrink(raw_delta: float, n: int, k_shrink: float = K_SHRINK) -> float:
    """Empirical-Bayes shrinkage toward 0 with hard minimum cell guard (n >= 3)."""
    if n < MIN_CELL_N:
        return 0.0
    w = float(n) / (float(n) + float(k_shrink))
    return float(raw_delta) * w


def _compute_1d_marginal_adaptation(
    conn,
    team_id: int,
    target_opp_family: str,
    target_opp_style_codes: List[str],
    cutoff_utc: Optional[datetime],
    cfg: Dict[str, Any],
    corpus_conn=None,
    opponent_conn=None,
    tactical_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute 1D additive marginal tactical adaptation (NEVER 4-way joint binning)
    strictly on RESIDUALS (`observed - base_expected_from_opp_and_venue`) to satisfy
    Anti-Double-Counting Invariant #2.
    Style-archetype slice is ONLY enabled when an external multi-match (>=3 prior matches)
    profile exists for historical opponents (zero circular single-match inference).
    """
    if conn is None or int(team_id) <= 0:
        return {
            "available": False,
            "vs_formation_family": {"sample_n": 0},
            "vs_style_archetype": {"sample_n": 0, "skipped_no_external_profiles": True},
            "residual_attack_delta": 0.0,
            "residual_defense_delta": 0.0,
            "residual_tilt_delta": 0.0,
            "behavioral_formation_preference": None,
        }

    tp = tactical_params or {}
    k_shrink = float(tp.get("eb_k_shrink", K_SHRINK))
    style_w = float(tp.get("style_second_dim_weight", 0.5))
    v_res_att = float(tp.get("venue_residual_att", 0.08))
    v_res_def = float(tp.get("venue_residual_def", 0.08))
    v_res_tilt = float(tp.get("venue_residual_tilt", 0.03))

    tid = int(team_id)
    store = StorageFacade(conn)
    meta_df = store.tactical.get_team_tactical_meta(tid, before_utc=cutoff_utc)
    ctx_df = store.matches.get_team_recent_contexts(tid, limit=30, before_utc=cutoff_utc)
    if meta_df.empty or ctx_df.empty:
        return {
            "available": False,
            "vs_formation_family": {"sample_n": 0},
            "vs_style_archetype": {"sample_n": 0, "skipped_no_external_profiles": True},
            "residual_attack_delta": 0.0,
            "residual_defense_delta": 0.0,
            "residual_tilt_delta": 0.0,
            "behavioral_formation_preference": None,
        }

    merged = meta_df.merge(
        ctx_df[
            [
                "match_id",
                "is_home",
                "npxg_for",
                "npxg_against",
                "possession_pct",
                "opp_half_passes_for",
                "opp_half_passes_against",
                "own_half_passes_against",
                "def_actions_for",
                "imputed_flag",
            ]
        ],
        on="match_id",
        how="inner",
    )
    valid = merged[merged["imputed_flag"] == 0].copy() if not merged.empty else pd.DataFrame()
    if valid.empty:
        return {
            "available": False,
            "vs_formation_family": {"sample_n": 0},
            "vs_style_archetype": {"sample_n": 0, "skipped_no_external_profiles": True},
            "residual_attack_delta": 0.0,
            "residual_defense_delta": 0.0,
            "residual_tilt_delta": 0.0,
            "behavioral_formation_preference": None,
        }

    # Compute base expected per historical game using causal own mean + venue offset + opponent baseline excess
    # (strictly removing venue AND opponent quality effects before slicing by tactical family)
    own_mean_f = float(valid["npxg_for"].mean())
    own_mean_a = float(valid["npxg_against"].mean())
    valid["tilt"] = valid["opp_half_passes_for"] / (valid["opp_half_passes_for"] + valid["opp_half_passes_against"]).clip(lower=1)
    own_mean_tilt = float(valid["tilt"].mean())

    prior_f = float((cfg or {}).get("league_prior_npxg", 1.32) or 1.32)
    prior_a = float((cfg or {}).get("league_prior_npxga", 1.32) or 1.32)
    opp_base_map: Dict[int, Tuple[float, float]] = {}
    if cutoff_utc is None:
        try:
            raw_om = StorageFacade(conn).baselines.get_opponent_map()
            for oid_k, oinfo in raw_om.items():
                opp_base_map[int(oid_k)] = (
                    float(oinfo.get("smoothed_xg_for_pm", prior_f)),
                    float(oinfo.get("smoothed_xg_against_pm", prior_a)),
                )
        except Exception:
            opp_base_map = {}

    def _causal_opp_excess(row) -> Tuple[float, float]:
        oid_r = int(row.get("opp_team_id") or 0)
        if oid_r <= 0:
            return 0.0, 0.0
        if corpus_conn is not None:
            try:
                r_ko = pd.to_datetime(row["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
                oh = StorageFacade(corpus_conn).matches.get_team_recent_contexts(oid_r, limit=12, before_utc=r_ko)
                if len(oh) >= 3:
                    n_o = len(oh)
                    k_o = 5.0
                    sm_f = (n_o * float(oh["npxg_for"].mean()) + k_o * prior_f) / (n_o + k_o)
                    sm_a = (n_o * float(oh["npxg_against"].mean()) + k_o * prior_a) / (n_o + k_o)
                    return clamp(sm_a - prior_a, -0.45, 0.45), clamp(sm_f - prior_f, -0.45, 0.45)
            except Exception:
                pass
        if oid_r in opp_base_map:
            sm_f, sm_a = opp_base_map[oid_r]
            return clamp(sm_a - prior_a, -0.45, 0.45), clamp(sm_f - prior_f, -0.45, 0.45)
        return 0.0, 0.0

    # Venue- and opponent-strength-adjusted residuals (strictly orthogonal to home/away & opponent quality)
    opp_ex_list = [_causal_opp_excess(r) for _, r in valid.iterrows()]
    valid["opp_def_ex"] = [x[0] for x in opp_ex_list]
    valid["opp_att_ex"] = [x[1] for x in opp_ex_list]

    valid["res_att"] = valid.apply(
        lambda r: float(r["npxg_for"]) - (own_mean_f + float(r["opp_def_ex"]) + (v_res_att if bool(r["is_home"]) else -v_res_att)),
        axis=1,
    )
    valid["res_def"] = valid.apply(
        lambda r: float(r["npxg_against"]) - (own_mean_a + float(r["opp_att_ex"]) - (v_res_def if bool(r["is_home"]) else -v_res_def)),
        axis=1,
    )
    valid["res_tilt"] = valid.apply(
        lambda r: float(r["tilt"]) - (own_mean_tilt + (v_res_tilt if bool(r["is_home"]) else -v_res_tilt)),
        axis=1,
    )
    valid["opp_family"] = valid["opp_formation"].apply(formation_family)

    # 1D Slice A: Opponent formation family (e.g., 3-back vs 4-back)
    fam_info: Dict[str, Any] = {"target_family": target_opp_family, "sample_n": 0}
    att_delta = 0.0
    def_delta = 0.0
    tilt_delta = 0.0
    behav_form: Optional[str] = None

    if target_opp_family in ("3-back", "4-back", "5-back"):
        fam_sub = valid[valid["opp_family"] == target_opp_family]
        n_fam = len(fam_sub)
        fam_info["sample_n"] = int(n_fam)
        if n_fam >= 1:
            forms = [str(f) for f in fam_sub["formation"].tolist() if str(f)]
            if forms:
                behav_form = Counter(forms).most_common(1)[0][0]
                fam_info["most_used_formation"] = behav_form
                fam_info["formation_counts"] = dict(Counter(forms))
            fam_info["raw_res_att"] = round(float(fam_sub["res_att"].mean()), 3)
            fam_info["raw_res_def"] = round(float(fam_sub["res_def"].mean()), 3)
            fam_info["raw_res_tilt"] = round(float(fam_sub["res_tilt"].mean()), 3)
        if n_fam >= MIN_CELL_N:
            att_delta += _eb_shrink(float(fam_sub["res_att"].mean()) / max(own_mean_f, 0.5), n_fam, k_shrink=k_shrink)
            def_delta += _eb_shrink(float(fam_sub["res_def"].mean()) / max(own_mean_a, 0.5), n_fam, k_shrink=k_shrink)
            tilt_delta += _eb_shrink(float(fam_sub["res_tilt"].mean()), n_fam, k_shrink=k_shrink)

    # 1D Slice B: External Opponent Style Archetype (STRICTLY gated on >=3 prior external matches — zero circularity!)
    style_info: Dict[str, Any] = {"sample_n": 0, "skipped_no_external_profiles": True}
    target_primary_style = next(
        (c for c in target_opp_style_codes if c in ("POSSESSION_TERRITORIAL_CONTROL", "LOW_BLOCK_COUNTER_ATTACK", "BALANCED_TRANSITION")),
        None,
    )
    if target_primary_style and corpus_conn is not None:
        c_store = StorageFacade(corpus_conn)
        matched_rows = []
        for _, row in valid.iterrows():
            oid = int(row["opp_team_id"])
            row_ko = pd.to_datetime(row["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            opp_hist = c_store.matches.get_team_recent_contexts(oid, limit=10, before_utc=row_ko)
            if len(opp_hist) < 3:
                continue
            o_poss = float(opp_hist["possession_pct"].mean())
            o_tilt = float(
                (opp_hist["opp_half_passes_for"] / (opp_hist["opp_half_passes_for"] + opp_hist["opp_half_passes_against"]).clip(lower=1)).mean()
            )
            if o_poss >= 55.0 or o_tilt >= 0.56:
                o_style = "POSSESSION_TERRITORIAL_CONTROL"
            elif o_poss <= 44.0 or o_tilt <= 0.42:
                o_style = "LOW_BLOCK_COUNTER_ATTACK"
            else:
                o_style = "BALANCED_TRANSITION"
            if o_style == target_primary_style:
                matched_rows.append(row)

        if matched_rows:
            st_sub = pd.DataFrame(matched_rows)
            n_st = len(st_sub)
            style_info = {
                "target_style": target_primary_style,
                "sample_n": int(n_st),
                "skipped_no_external_profiles": False,
                "raw_res_att": round(float(st_sub["res_att"].mean()), 3),
                "raw_res_def": round(float(st_sub["res_def"].mean()), 3),
            }
            if n_st >= MIN_CELL_N:
                att_delta += style_w * _eb_shrink(float(st_sub["res_att"].mean()) / max(own_mean_f, 0.5), n_st, k_shrink=k_shrink)
                def_delta += style_w * _eb_shrink(float(st_sub["res_def"].mean()) / max(own_mean_a, 0.5), n_st, k_shrink=k_shrink)
                tilt_delta += style_w * _eb_shrink(float(st_sub["res_tilt"].mean()), n_st, k_shrink=k_shrink)

    return {
        "available": True,
        "vs_formation_family": fam_info,
        "vs_style_archetype": style_info,
        "residual_attack_delta": round(clamp(att_delta, -0.10, 0.10), 4),
        "residual_defense_delta": round(clamp(def_delta, -0.10, 0.10), 4),
        "residual_tilt_delta": round(clamp(tilt_delta, -0.05, 0.05), 4),
        "behavioral_formation_preference": behav_form,
    }


def _compute_channel_coupling(
    our_channels: Dict[str, Any],
    opp_channels: Dict[str, Any],
    our_coach: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute 5-channel bidirectional leverage (`our_attack_share × opp_defensive_vulnerability`)
    strictly zero-centered (mean == 1.0 across active channels) so Pass 2 player redistribution
    conserves team xG budget (Anti-Double-Counting Invariant #3).
    """
    if not our_channels:
        return {
            "available": False,
            "channel_leverage": {k: 1.0 for k in CHANNEL_KEYS},
            "our_primary_exploit_channel": "Center",
            "opp_primary_counter_channel": "Center",
        }

    our_att = {k: max(float((our_channels.get(k) or {}).get("npxg_for", 0.0)), 0.01) for k in CHANNEL_KEYS}
    our_def = {k: max(float((our_channels.get(k) or {}).get("npxg_against", 0.0)), 0.01) for k in CHANNEL_KEYS}
    our_att_tot = sum(our_att.values())
    our_def_tot = sum(our_def.values())

    if opp_channels:
        opp_att = {k: max(float((opp_channels.get(k) or {}).get("npxg_for", 0.0)), 0.01) for k in CHANNEL_KEYS}
        opp_def = {k: max(float((opp_channels.get(k) or {}).get("npxg_against", 0.0)), 0.01) for k in CHANNEL_KEYS}
    else:
        opp_att = {k: 0.2 for k in CHANNEL_KEYS}
        opp_def = {k: 0.2 for k in CHANNEL_KEYS}
    opp_att_tot = sum(opp_att.values())
    opp_def_tot = sum(opp_def.values())

    base_share = {
        "Left_Wing": 0.07,
        "Left_HalfSpace": 0.11,
        "Center": 0.64,
        "Right_HalfSpace": 0.11,
        "Right_Wing": 0.07,
    }
    sv = (our_coach or {}).get("style_vector") or {}
    az = sv.get("attacking_zones_pct") or (our_coach or {}).get("attacking_zones_pct") or {}
    z_left = float(az["left"] if az.get("left") is not None else (az.get("left_pct") if az.get("left_pct") is not None else 33.3)) / 100.0
    z_center = float(az["center"] if az.get("center") is not None else (az.get("center_pct") if az.get("center_pct") is not None else 33.3)) / 100.0
    z_right = float(az["right"] if az.get("right") is not None else (az.get("right_pct") if az.get("right_pct") is not None else 33.3)) / 100.0
    zone_mult = {
        "Left_Wing": clamp(0.75 + 0.75 * z_left, 0.82, 1.18),
        "Left_HalfSpace": clamp(0.80 + 0.60 * z_left, 0.85, 1.15),
        "Center": clamp(0.80 + 0.60 * z_center, 0.85, 1.15),
        "Right_HalfSpace": clamp(0.80 + 0.60 * z_right, 0.85, 1.15),
        "Right_Wing": clamp(0.75 + 0.75 * z_right, 0.82, 1.18),
    }

    raw_exploit = {}
    raw_threat = {}
    for k in CHANNEL_KEYS:
        bs = base_share[k]
        our_att_lift = clamp((our_att[k] / our_att_tot) / bs, 0.45, 2.20) * zone_mult[k]
        opp_def_vuln = clamp((opp_def[k] / opp_def_tot) / bs, 0.45, 2.20)
        opp_att_lift = clamp((opp_att[k] / opp_att_tot) / bs, 0.45, 2.20)
        our_def_vuln = clamp((our_def[k] / our_def_tot) / bs, 0.45, 2.20)
        raw_exploit[k] = math.sqrt(our_att_lift * opp_def_vuln)
        raw_threat[k] = math.sqrt(opp_att_lift * our_def_vuln)

    # Strict zero-centered leverage (mean == 1.0 across all 5 channels, strictly inside [0.85, 1.15])
    mean_exp = max(sum(raw_exploit.values()) / 5.0, 1e-6)
    deltas = {k: 0.22 * ((raw_exploit[k] / mean_exp) - 1.0) for k in CHANNEL_KEYS}
    max_abs_d = max((abs(v) for v in deltas.values()), default=0.0)
    if max_abs_d > 0.145:
        scale_d = 0.145 / max_abs_d
        deltas = {k: v * scale_d for k, v in deltas.items()}
    mean_d = sum(deltas.values()) / 5.0
    leverage = {k: round(clamp(1.0 + deltas[k] - mean_d, 0.85, 1.15), 4) for k in CHANNEL_KEYS}
    # Final rounding balance onto Center so exact mean == 1.0000
    drift = round(5.0 - sum(leverage.values()), 4)
    leverage["Center"] = round(clamp(leverage["Center"] + drift, 0.85, 1.15), 4)

    # Non-center flank tie-break for richer tactical focus
    best_exploit = max(CHANNEL_KEYS, key=lambda k: raw_exploit[k])
    best_threat = max(CHANNEL_KEYS, key=lambda k: raw_threat[k])
    flanks = ("Left_Wing", "Left_HalfSpace", "Right_HalfSpace", "Right_Wing")
    sec_exploit = max(flanks, key=lambda k: raw_exploit[k])
    sec_threat = max(flanks, key=lambda k: raw_threat[k])

    return {
        "available": True,
        "channel_leverage": leverage,
        "our_primary_exploit_channel": best_exploit,
        "our_secondary_flank_exploit": sec_exploit,
        "opp_primary_counter_channel": best_threat,
        "opp_secondary_flank_counter": sec_threat,
        "raw_exploit_scores": {k: round(v, 4) for k, v in raw_exploit.items()},
        "raw_threat_scores": {k: round(v, 4) for k, v in raw_threat.items()},
    }


def _check_direct_h2h_coaches(
    conn,
    our_tid: int,
    opp_tid: int,
    our_cid: int,
    opp_cid: int,
    cutoff_utc: Optional[datetime],
) -> Dict[str, Any]:
    """Check if the same two coaches have previously met head-to-head before `cutoff_utc`."""
    if conn is None or opp_tid <= 0:
        return {"matches": 0}
    meta = StorageFacade(conn).tactical.get_team_tactical_meta(our_tid, before_utc=cutoff_utc)
    if meta.empty:
        return {"matches": 0}
    h2h = meta[meta["opp_team_id"].astype(int) == int(opp_tid)]
    same_coaches = (
        h2h[(h2h["coach_id"].astype(int) == int(our_cid)) & (h2h["opp_coach_id"].astype(int) == int(opp_cid))]
        if (our_cid > 0 and opp_cid > 0)
        else pd.DataFrame()
    )
    return {
        "team_h2h_matches": int(len(h2h)),
        "same_coach_h2h_matches": int(len(same_coaches)),
        "last_our_formation_vs_opp": str(h2h.iloc[0]["formation"]) if not h2h.empty else None,
        "last_opp_formation_vs_us": str(h2h.iloc[0]["opp_formation"]) if not h2h.empty else None,
    }


def build_cross_matchup_state(
    team_conn,
    cfg: Dict[str, Any],
    our_coach: Dict[str, Any],
    opp_coach: Dict[str, Any],
    environment_ctx: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    opponent_conn=None,
    corpus_conn=None,
    opponent_id: Optional[int] = None,
    cutoff_utc: Optional[datetime] = None,
    tactical_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[FactorContribution], List[Dict[str, Any]]]:
    """
    Pass 1 Symmetric Cross-Matchup Engine (Team A + Coach A <-> Team B + Coach B).
    Outputs:
      - Structured `tactical_field` payload (bounded residual modifiers, channel leverage,
        15m tempo weights, PPDA pressure scale, starting GKs, symmetric coach adaptations)
      - Orthogonal `FactorContribution[]` entries for the unified factor bus
      - Automatic What-If candidate specs (alternative formation + strategic rotation)
    """
    our_tid = int(cfg["fotmob_team_id"])
    opp_tid = int(opponent_id or 0)
    our_form = str(our_coach.get("primary_formation") or "3-4-2-1")
    opp_form = str(opp_coach.get("primary_formation") or "")
    our_fam = formation_family(our_form)
    opp_fam = formation_family(opp_form)

    our_styles = list(our_coach.get("style_codes") or [])
    opp_styles = list(opp_coach.get("style_codes") or [])

    # Symmetric 1D marginal adaptations (strictly residual-based)
    our_adapt = _compute_1d_marginal_adaptation(
        conn=team_conn,
        team_id=our_tid,
        target_opp_family=opp_fam,
        target_opp_style_codes=opp_styles,
        cutoff_utc=cutoff_utc,
        cfg=cfg,
        corpus_conn=corpus_conn,
        opponent_conn=opponent_conn,
        tactical_params=tactical_params,
    )
    opp_src_conn = opponent_conn if opponent_conn is not None else corpus_conn
    opp_adapt = _compute_1d_marginal_adaptation(
        conn=opp_src_conn,
        team_id=opp_tid,
        target_opp_family=our_fam,
        target_opp_style_codes=our_styles,
        cutoff_utc=cutoff_utc,
        cfg=cfg,
        corpus_conn=corpus_conn,
        opponent_conn=team_conn,
        tactical_params=tactical_params,
    )

    h2h_info = _check_direct_h2h_coaches(
        conn=team_conn,
        our_tid=our_tid,
        opp_tid=opp_tid,
        our_cid=int(our_coach.get("coach_id") or 0),
        opp_cid=int(opp_coach.get("coach_id") or 0),
        cutoff_utc=cutoff_utc,
    )

    # Structural style-clash residual (strictly bounded, mild structural prior when style data is confirmed)
    style_att_delta = 0.0
    style_def_delta = 0.0
    style_tilt_delta = 0.0
    clash_code = "BALANCED_TACTICAL_CLASH"

    opp_is_low_block = "LOW_BLOCK_COUNTER_ATTACK" in opp_styles or (
        opp_fam in ("3-back", "5-back") and float((opp_coach.get("style_vector") or {}).get("avg_possession_pct", 50.0)) <= 45.0
    )
    our_is_poss = "POSSESSION_TERRITORIAL_CONTROL" in our_styles
    opp_is_high_press = "HIGH_INTENSITY_PRESS" in opp_styles

    our_env_tier = str(((environment_ctx or {}).get("our_environment") or {}).get("competition_tier") or "")
    is_cross_league = our_env_tier in ("UEFA_UCL", "UEFA_SECONDARY_CUP")
    cross_league_scale = 0.55 if is_cross_league else 1.0

    if our_is_poss and opp_is_low_block:
        # Low-block compact 3/5-back compresses open-play box space slightly while conceding territory (tilt)
        clash_code = "POSSESSION_VS_COMPACT_LOW_BLOCK"
        style_att_delta -= 0.020 if is_cross_league else 0.035
        style_tilt_delta += 0.035
    elif our_is_poss and opp_is_high_press:
        clash_code = "POSSESSION_VS_HIGH_PRESS"
        style_att_delta += 0.02
        style_def_delta += 0.03
    elif "LOW_BLOCK_COUNTER_ATTACK" in our_styles and "POSSESSION_TERRITORIAL_CONTROL" in opp_styles:
        clash_code = "COUNTER_ATTACK_VS_POSSESSION"
        style_tilt_delta -= 0.035

    # Combine residual 1D adaptation (dampened across leagues) + structural clash (clamped to [0.85, 1.15])
    raw_att_mod = 1.0 + cross_league_scale * float(our_adapt.get("residual_attack_delta", 0.0)) + style_att_delta
    raw_def_mod = 1.0 + cross_league_scale * float(our_adapt.get("residual_defense_delta", 0.0)) + style_def_delta
    # If opponent historically over-performs in attack vs our formation family, reflect gently on our conceded mod
    opp_att_vs_us = cross_league_scale * float(opp_adapt.get("residual_attack_delta", 0.0))
    if abs(opp_att_vs_us) >= 0.01:
        raw_def_mod += 0.5 * opp_att_vs_us

    attack_mod = round(clamp(raw_att_mod, TACTICAL_MOD_MIN, TACTICAL_MOD_MAX), 4)
    defense_mod = round(clamp(raw_def_mod, TACTICAL_MOD_MIN, TACTICAL_MOD_MAX), 4)
    tilt_delta = round(clamp(float(our_adapt.get("residual_tilt_delta", 0.0)) + style_tilt_delta, -0.08, 0.08), 4)

    # Opponent pressing PPDA pressure transmission (non-xG turnover/dribbled-past scale — absorbs PR #6)
    opp_ppda = float((opp_coach.get("style_vector") or {}).get("avg_proxy_ppda", 10.0))
    if opp_coach.get("available") and opp_ppda < 7.0:
        opp_ppda_pressure_scale = round(clamp(1.0 + (7.0 - opp_ppda) * 0.03, 1.0, 1.10), 3)
        ppda_mod = 1.02
    elif opp_coach.get("available") and opp_ppda > 12.0:
        opp_ppda_pressure_scale = 0.96
        ppda_mod = 0.98
    else:
        opp_ppda_pressure_scale = 1.0
        ppda_mod = 1.0

    # 5-channel bidirectional coupling (zero-centered around 1.0)
    ch_coupling = _compute_channel_coupling(
        our_channels=our_coach.get("five_channels") or {},
        opp_channels=opp_coach.get("five_channels") or {},
        our_coach=our_coach,
    )

    # 15m tempo collision weights (blending our attacking tempo & opponent conceding vulnerability)
    our_t15 = (our_coach.get("tempo_15m") or {}).get("attack_shares")
    opp_con15 = (opp_coach.get("tempo_15m") or {}).get("concede_shares")
    opp_att15 = (opp_coach.get("tempo_15m") or {}).get("attack_shares")
    our_con15 = (our_coach.get("tempo_15m") or {}).get("concede_shares")

    def _blend_shares(a, b):
        if a and b and len(a) == 6 and len(b) == 6:
            comb = [0.6 * float(x) + 0.4 * float(y) for x, y in zip(a, b)]
            tot = max(sum(comb), 1e-6)
            return [round(v / tot, 4) for v in comb]
        return a if (a and len(a) == 6) else b

    our_tempo_weights = _blend_shares(our_t15, opp_con15)
    opp_tempo_weights = _blend_shares(opp_att15, our_con15)

    # Starting goalkeepers (unified single adjustment site in Pass 2 scoreline.py — NEVER in pre-shot defense_mod)
    our_gk = our_coach.get("starting_gk") or {}
    opp_gk = opp_coach.get("starting_gk") or {}
    starting_gks = {
        "our_gk_player_id": our_gk.get("player_id"),
        "our_gk_name": our_gk.get("player_name"),
        "our_gk_goals_prevented_p90": our_gk.get("goals_prevented_p90"),
        "our_gk_matches": int(our_gk.get("matches", 0)),
        "opp_gk_player_id": opp_gk.get("player_id"),
        "opp_gk_name": opp_gk.get("player_name"),
        "opp_gk_goals_prevented_p90": opp_gk.get("goals_prevented_p90"),
        "opp_gk_matches": int(opp_gk.get("matches", 0)),
    }

    # Projected formation decision (respecting active coach tenure + conditional adaptation)
    projected_our_form = our_form
    if our_adapt.get("vs_formation_family", {}).get("sample_n", 0) >= 3 and our_adapt.get("behavioral_formation_preference"):
        projected_our_form = str(our_adapt["behavioral_formation_preference"])

    # Emit orthogonal FactorContributions onto unified bus
    factors: List[FactorContribution] = []
    if abs(attack_mod - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"TACTICAL_ATTACK_{clash_code}",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_for",
                value=attack_mod,
                mode="multiplier",
                confidence=ConfidenceTier(our_coach.get("confidence", "LOW")),
                sample_n=int(our_adapt.get("vs_formation_family", {}).get("sample_n", 0)),
                unit="ratio",
                higher_is_better=True,
                evidence={
                    "our_formation": projected_our_form,
                    "opp_formation": opp_form,
                    "clash_code": clash_code,
                    "residual_delta": our_adapt.get("residual_attack_delta", 0.0),
                },
            )
        )
    if abs(defense_mod - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"TACTICAL_DEFENSE_{clash_code}",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_against",
                value=defense_mod,
                mode="multiplier",
                confidence=ConfidenceTier(our_coach.get("confidence", "LOW")),
                sample_n=int(opp_adapt.get("vs_formation_family", {}).get("sample_n", 0)),
                unit="ratio",
                higher_is_better=False,
                evidence={
                    "our_formation": projected_our_form,
                    "opp_formation": opp_form,
                    "opp_att_residual_vs_us": opp_att_vs_us,
                },
            )
        )
    if opp_ppda_pressure_scale != 1.0:
        opp_avg_tilt = round(float((opp_coach.get("style_vector") or {}).get("avg_half_pitch_tilt", 0.50)), 4)
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="OPP_PRESSURE_PPDA_TRANSMISSION",
                domain=FactorDomain.TACTICAL,
                target_metric="player_turnover_risk",
                value=opp_ppda_pressure_scale,
                mode="multiplier",
                confidence=ConfidenceTier(opp_coach.get("confidence", "LOW")),
                sample_n=int(opp_coach.get("sample_matches", 0)),
                unit="ratio",
                higher_is_better=False,
                evidence={"opp_avg_ppda": opp_ppda, "opp_avg_tilt": opp_avg_tilt},
            )
        )

    # Automatic What-If candidates (reusing Pass 0 priors inside Pass 2 Coordinator!)
    what_if_candidates: List[Dict[str, Any]] = []
    sec_form = our_coach.get("secondary_formation")
    if sec_form and sec_form != projected_our_form:
        # Alternative formation scenario (e.g., switching from 3-back to 4-back widens flank attack slightly)
        alt_is_4back = formation_family(sec_form) == "4-back"
        alt_td = {
            "attack_mod": round(clamp(attack_mod * (1.03 if (alt_is_4back and opp_is_low_block) else 0.99), TACTICAL_MOD_MIN, TACTICAL_MOD_MAX), 4),
            "defense_mod": round(clamp(defense_mod * (1.03 if alt_is_4back else 0.97), TACTICAL_MOD_MIN, TACTICAL_MOD_MAX), 4),
            "tilt_delta": tilt_delta,
            "ppda_mod": ppda_mod,
        }
        what_if_candidates.append(
            {
                "scenario_code": "ALT_COACH_SECONDARY_FORMATION",
                "tactical_deltas": alt_td,
                "env_deltas": (environment_ctx.get("environment_deltas") or {}),
                "meta": {"base_formation": projected_our_form, "alt_formation": sec_form},
            }
        )

    our_env = environment_ctx.get("our_environment") or {}
    env_posture = str(our_env.get("strategic_posture") or "FULL_STRENGTH")
    base_int = float((environment_ctx.get("environment_deltas") or {}).get("intensity_mod", 1.0))
    if env_posture in ("STRATEGIC_ROTATION_LIKELY", "MODERATE_ROTATION_WATCH"):
        # Compare projected rotation vs going full-strength anyway
        what_if_candidates.append(
            {
                "scenario_code": "FULL_STRENGTH_NO_ROTATION",
                "tactical_deltas": {"attack_mod": attack_mod, "defense_mod": defense_mod, "tilt_delta": tilt_delta, "ppda_mod": ppda_mod},
                "env_deltas": {"intensity_mod": min(1.03, base_int + 0.055)},
                "meta": {"posture_shift": f"{env_posture} -> FULL_STRENGTH"},
            }
        )
    else:
        # Compare full-strength vs 3-4 starter protective rotation
        rot_plan = (engine2_ml or {}).get("squad_readiness_bridge", {}).get("rotation_plan", {}) or {}
        rot_pool = list(rot_plan.get("rest_or_medical_red") or []) + list(rot_plan.get("sub_cap_60m_q2") or [])
        rot_names = [p.get("player_name") for p in rot_pool if p.get("player_name")][:3]
        what_if_candidates.append(
            {
                "scenario_code": "PROTECTIVE_ROTATION_3_STARTERS",
                "tactical_deltas": {"attack_mod": attack_mod, "defense_mod": defense_mod, "tilt_delta": tilt_delta, "ppda_mod": ppda_mod},
                "env_deltas": {"intensity_mod": max(0.90, base_int - 0.055)},
                "meta": {"rested_candidates": rot_names, "posture_shift": "FULL_STRENGTH -> ROTATION"},
            }
        )

    # V5.0: Individual team home/away/form splits context (strictly causal when cutoff_utc is set!)
    def _extract_splits_summary(c_conn, q_tid: int) -> Dict[str, Any]:
        if c_conn is None or int(q_tid) <= 0:
            return {"available": False}
        st_c = StorageFacade(c_conn)
        if cutoff_utc is not None:
            ctx_c = st_c.matches.get_team_recent_contexts(int(q_tid), limit=40, before_utc=cutoff_utc)
            if ctx_c.empty:
                return {"available": False}
            ctx_c = ctx_c.sort_values("kickoff_utc", ascending=True)
            def _agg_split(sub_df: pd.DataFrame) -> Dict[str, Any]:
                pl = max(int(len(sub_df)), 1)
                gf = int(sub_df["goals_for"].fillna(0).sum())
                ga = int(sub_df["goals_against"].fillna(0).sum())
                pts = int(sum(3 if int(r["goals_for"]) > int(r["goals_against"]) else (1 if int(r["goals_for"]) == int(r["goals_against"]) else 0) for _, r in sub_df.iterrows()))
                return {
                    "played": int(len(sub_df)),
                    "pts": pts,
                    "ppg": round(pts / pl, 2),
                    "gf_pm": round(gf / pl, 2),
                    "ga_pm": round(ga / pl, 2),
                }
            out_c: Dict[str, Any] = {
                "available": True,
                "competition_id": 0,
                "competition_name": "causal_all_comps",
                "all": _agg_split(ctx_c),
                "form": _agg_split(ctx_c.tail(5)),
            }
            h_df = ctx_c[ctx_c["is_home"].astype(bool)]
            a_df = ctx_c[~ctx_c["is_home"].astype(bool)]
            if not h_df.empty:
                out_c["home"] = _agg_split(h_df)
            if not a_df.empty:
                out_c["away"] = _agg_split(a_df)
            return out_c

        sp_df = st_c.environment.get_team_league_splits(int(q_tid))
        if sp_df.empty:
            return {"available": False}
        # Prefer domestic league table (largest played count or non-UEFA)
        by_cid = sp_df.groupby("competition_id")["played"].max().sort_values(ascending=False)
        dom_cid = int(by_cid.index[0])
        sub = sp_df[sp_df["competition_id"] == dom_cid]
        out: Dict[str, Any] = {
            "available": True,
            "competition_id": dom_cid,
            "competition_name": str(sub.iloc[0]["competition_name"] or ""),
        }
        for stype in ("all", "home", "away", "form"):
            sr = sub[sub["split_type"] == stype]
            if not sr.empty:
                r0 = sr.iloc[0]
                pl = max(int(r0["played"]), 1)
                out[stype] = {
                    "played": int(r0["played"]),
                    "pts": int(r0["pts"]),
                    "ppg": round(float(r0["pts"]) / pl, 2),
                    "gf_pm": round(float(r0["goals_for"]) / pl, 2),
                    "ga_pm": round(float(r0["goals_against"]) / pl, 2),
                }
        return out

    our_splits = _extract_splits_summary(team_conn, our_tid)
    opp_splits = _extract_splits_summary(opp_src_conn, opp_tid)
    if not opp_splits.get("available"):
        opp_splits = _extract_splits_summary(team_conn, opp_tid)

    tactical_field = {
        "available": True,
        "clash_code": clash_code,
        "projected_our_formation": projected_our_form,
        "projected_opp_formation": opp_form or "unknown",
        "expected_block_height": "LOW_BLOCK" if opp_is_low_block else ("HIGH_LINE" if opp_is_high_press else "MID_BLOCK"),
        "opp_ppda_pressure_scale": opp_ppda_pressure_scale,
        "opp_avg_tilt": round(float((opp_coach.get("style_vector") or {}).get("avg_half_pitch_tilt", 0.50)), 4),
        "tactical_deltas": {
            "attack_mod": attack_mod,
            "defense_mod": defense_mod,
            "tilt_delta": tilt_delta,
            "ppda_mod": ppda_mod,
        },
        "channel_coupling": ch_coupling,
        "our_tempo_weights_15m": our_tempo_weights,
        "opp_tempo_weights_15m": opp_tempo_weights,
        "starting_goalkeepers": starting_gks,
        "our_cross_adaptation": our_adapt,
        "opp_cross_adaptation": opp_adapt,
        "head_to_head_coaches": h2h_info,
        "venue_splits_context": {
            "our": our_splits,
            "opponent": opp_splits,
        },
    }
    return tactical_field, factors, what_if_candidates
