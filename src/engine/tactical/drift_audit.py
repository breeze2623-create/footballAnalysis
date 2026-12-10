from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.math_utils import CHANNEL_KEYS, compute_five_channels_from_shots
from src.storage.repositories import StorageFacade


_OFFENSIVE_ROLE_SCORE = {
    "GK": 0.0,
    "CB": 1.0,
    "WB_FB": 1.5,
    "CM_DM": 2.0,
    "AM_W": 3.0,
    "ST": 3.5,
}


def _channel_distribution_drift(
    expected_channels: Dict[str, Any],
    actual_channels: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute L1 distance & cosine similarity between expected season channel shares and actual match shares."""
    if not expected_channels or not actual_channels:
        return {"available": False}
    e_vec = [max(float((expected_channels.get(k) or {}).get("npxg_for", 0.0)), 0.0) for k in CHANNEL_KEYS]
    a_vec = [max(float((actual_channels.get(k) or {}).get("npxg_for", 0.0)), 0.0) for k in CHANNEL_KEYS]
    e_tot, a_tot = sum(e_vec), sum(a_vec)
    if e_tot <= 1e-6 or a_tot <= 1e-6:
        return {"available": False}
    e_sh = [v / e_tot for v in e_vec]
    a_sh = [v / a_tot for v in a_vec]
    l1_dist = round(0.5 * sum(abs(x - y) for x, y in zip(e_sh, a_sh)), 3)
    dot = sum(x * y for x, y in zip(e_sh, a_sh))
    ne = math.sqrt(sum(x * x for x in e_sh))
    na = math.sqrt(sum(y * y for y in a_sh))
    cos_sim = round(dot / max(ne * na, 1e-9), 3)

    deltas = {CHANNEL_KEYS[i]: round((a_sh[i] - e_sh[i]) * 100.0, 1) for i in range(5)}
    biggest_gain = max(CHANNEL_KEYS, key=lambda k: deltas[k])
    biggest_drop = min(CHANNEL_KEYS, key=lambda k: deltas[k])
    return {
        "available": True,
        "l1_share_drift": l1_dist,
        "cosine_similarity": cos_sim,
        "share_delta_pct": deltas,
        "biggest_gain_channel": biggest_gain,
        "biggest_drop_channel": biggest_drop,
    }


def _audit_coach_match_execution(
    meta_row: Optional[Dict[str, Any]],
    subs_df: pd.DataFrame,
    coach_profile: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit a single team's actual formation, H1->H2 attacking-zone shift, and substitution timing vs coach prior."""
    if not meta_row:
        return {"available": False}

    actual_form = str(meta_row.get("formation") or "")
    expected_form = str((coach_profile or {}).get("primary_formation") or "")
    form_changed = bool(actual_form and expected_form and actual_form != expected_form)

    h1 = {
        "left": round(float(meta_row.get("att_zone_h1_left") or 0.0), 1),
        "center": round(float(meta_row.get("att_zone_h1_center") or 0.0), 1),
        "right": round(float(meta_row.get("att_zone_h1_right") or 0.0), 1),
    }
    h2 = {
        "left": round(float(meta_row.get("att_zone_h2_left") or 0.0), 1),
        "center": round(float(meta_row.get("att_zone_h2_center") or 0.0), 1),
        "right": round(float(meta_row.get("att_zone_h2_right") or 0.0), 1),
    }
    h_shift = {k: round(h2[k] - h1[k], 1) for k in ("left", "center", "right")}
    has_zones = (sum(h1.values()) > 0) and (sum(h2.values()) > 0)
    dominant_shift_dir = max(("left", "center", "right"), key=lambda k: h_shift[k]) if has_zones else None
    max_abs_shift = round(max(abs(v) for v in h_shift.values()), 1) if has_zones else 0.0

    # Substitution execution audit
    sub_events: List[Dict[str, Any]] = []
    first_tact_min: Optional[int] = None
    off_shifts: List[float] = []
    if subs_df is not None and not subs_df.empty:
        for _, r in subs_df.iterrows():
            inj = bool(r["injured_out"])
            m = int(r["minute"])
            in_role = str(r["player_in_role"] or "")
            out_role = str(r["player_out_role"] or "")
            o_shift = _OFFENSIVE_ROLE_SCORE.get(in_role, 2.0) - _OFFENSIVE_ROLE_SCORE.get(out_role, 2.0)
            if not inj:
                if first_tact_min is None:
                    first_tact_min = m
                off_shifts.append(o_shift)
            sub_events.append(
                {
                    "minute": m,
                    "player_in": str(r["player_in_name"] or ""),
                    "player_in_role": in_role,
                    "player_out": str(r["player_out_name"] or ""),
                    "player_out_role": out_role,
                    "score_diff_at_sub": int(r["score_diff_at_sub"]),
                    "injured_out": inj,
                    "offensive_shift": round(o_shift, 2),
                }
            )

    hist_first = ((coach_profile or {}).get("substitution_habits") or {}).get("avg_first_tactical_sub_min")
    first_sub_delta = (
        round(float(first_tact_min) - float(hist_first), 1)
        if (first_tact_min is not None and hist_first is not None)
        else None
    )

    return {
        "available": True,
        "coach_name": str(meta_row.get("coach_name") or (coach_profile or {}).get("coach_name") or ""),
        "expected_formation": expected_form,
        "actual_formation": actual_form,
        "formation_changed": form_changed,
        "attacking_zones_h1": h1,
        "attacking_zones_h2": h2,
        "h1_to_h2_shift_pct": h_shift,
        "has_halftime_zone_data": has_zones,
        "dominant_h2_shift_corridor": dominant_shift_dir,
        "max_abs_h2_shift_pct": max_abs_shift,
        "tactical_subs_count": len(off_shifts),
        "first_tactical_sub_min": first_tact_min,
        "coach_hist_first_sub_min": hist_first,
        "first_sub_vs_habit_delta": first_sub_delta,
        "avg_sub_offensive_shift": round(sum(off_shifts) / len(off_shifts), 2) if off_shifts else 0.0,
        "substitutions": sub_events,
    }


def build_post_match_tactical_drift(
    team_conn,
    match_id: int,
    our_team_id: int,
    opp_team_id: int,
    our_coach_prior: Optional[Dict[str, Any]],
    opp_coach_prior: Optional[Dict[str, Any]],
    expected_channels: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Post-Match Tactical Execution & Coach Drift Audit for BOTH sides of `match_id`.
    Strictly pure numeric & semantic codes (zero Chinese prose).
    """
    if team_conn is None or int(match_id) <= 0:
        return {"available": False, "reason": "invalid_match_id"}

    store = StorageFacade(team_conn)
    meta_df = store.tactical.get_match_tactical_meta(int(match_id))
    subs_df = store.tactical.get_match_substitutions(int(match_id))
    shots_df = store.matches.get_match_shots(int(match_id))

    our_meta = None
    opp_meta = None
    if not meta_df.empty:
        om = meta_df[meta_df["team_id"].astype(int) == int(our_team_id)]
        if not om.empty:
            our_meta = om.iloc[0].to_dict()
        am = meta_df[meta_df["team_id"].astype(int) == int(opp_team_id)]
        if not am.empty:
            opp_meta = am.iloc[0].to_dict()

    our_subs = subs_df[subs_df["team_id"].astype(int) == int(our_team_id)] if not subs_df.empty else pd.DataFrame()
    opp_subs = subs_df[subs_df["team_id"].astype(int) == int(opp_team_id)] if not subs_df.empty else pd.DataFrame()

    our_exec = _audit_coach_match_execution(our_meta, our_subs, our_coach_prior)
    opp_exec = _audit_coach_match_execution(opp_meta, opp_subs, opp_coach_prior)

    actual_channels = compute_five_channels_from_shots(shots_df, int(our_team_id)) if not shots_df.empty else {}
    ch_drift = _channel_distribution_drift(expected_channels or {}, actual_channels)

    # Summary adherence code
    adherence_code = "EXECUTED_AS_PLANNED"
    if our_exec.get("formation_changed"):
        adherence_code = "PRE_MATCH_FORMATION_SWITCH"
    elif our_exec.get("max_abs_h2_shift_pct", 0.0) >= 10.0:
        adherence_code = "SIGNIFICANT_HALFTIME_CORRIDOR_PIVOT"
    elif ch_drift.get("available") and float(ch_drift.get("l1_share_drift", 0.0)) >= 0.25:
        adherence_code = "CHANNEL_EXECUTION_DRIFT"

    return {
        "available": bool(our_exec.get("available") or opp_exec.get("available")),
        "match_id": int(match_id),
        "adherence_code": adherence_code,
        "our_coach_execution": our_exec,
        "opp_coach_execution": opp_exec,
        "channel_drift": ch_drift,
    }


def decompose_player_two_stage_delta(
    season_baseline_metric: float,
    tactical_env_conditional_expected: float,
    actual_metric: float,
) -> Dict[str, float]:
    """
    Exact two-stage attribution identity:
      (actual - season_baseline) == (conditional_expected - season_baseline) + (actual - conditional_expected)
    Separates tactical/fatigue environment shift from genuine individual over/under-execution.
    """
    env_shift = float(tactical_env_conditional_expected) - float(season_baseline_metric)
    indiv_exec = float(actual_metric) - float(tactical_env_conditional_expected)
    total_delta = float(actual_metric) - float(season_baseline_metric)
    return {
        "season_baseline": round(float(season_baseline_metric), 3),
        "conditional_expected": round(float(tactical_env_conditional_expected), 3),
        "actual": round(float(actual_metric), 3),
        "environment_tactical_delta": round(env_shift, 3),
        "individual_execution_delta": round(indiv_exec, 3),
        "total_delta_vs_season": round(total_delta, 3),
    }
