"""Pure-engine Universal Football Offensive/Defensive Pattern & Net EV Analyzer.

Architectural invariants:
  - Zero raw SQL (reads exclusively through StorageFacade repositories).
  - Zero UI prose / HTML / SVG / network calls.
  - Strictly causal: historical aggregation enforces kickoff_utc < cutoff_utc.
  - Honest data grading: every pattern and metric carries measurement_mode
    ('direct' | 'proxy' | 'unavailable') and sample_n.
  - Rest-Defense <-> Rest-Attack symmetric coupling bound to projected XI IDs & 2D geometry.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.contracts.tactical_pattern_protocol import (
    CHANNELS_5,
    MeasurementMode,
    PatternDualTrackAudit,
    PatternNetEV,
    PatternRoleSlot,
    PatternSide,
    RecommendationCode,
    TACTICAL_PATTERN_PROTOCOL_VERSION,
    TacticalContextSlice,
    TacticalPatternRecord,
    VarianceAttributionCode,
    ZONES_4,
    bucket_effective_goal_diff,
    confidence_label_from_n,
)
from src.storage.repositories import StorageFacade


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _map_xy_to_5x4(x: float, y: float, pitch_len: float, pitch_w: float) -> Tuple[str, str]:
    """Map shot (x, y) normalized toward attacking right into (channel_5, zone_4)."""
    xr = _clamp(x / max(pitch_len, 1.0), 0.0, 1.0)
    yr = _clamp(y / max(pitch_w, 1.0), 0.0, 1.0)

    if yr < 0.20:
        ch = "Left_Wing"
    elif yr < 0.40:
        ch = "Left_HalfSpace"
    elif yr < 0.60:
        ch = "Center"
    elif yr < 0.80:
        ch = "Right_HalfSpace"
    else:
        ch = "Right_Wing"

    if xr < 0.33:
        zn = "Build"
    elif xr < 0.66:
        zn = "Mid"
    elif xr < 0.84:
        zn = "Final3rd"
    else:
        zn = "Box"
    return ch, zn


def _detect_pitch_dims(df_shots: pd.DataFrame) -> Tuple[float, float]:
    if df_shots.empty:
        return 105.0, 68.0
    xmax = _safe_float(df_shots["x"].max(), 105.0)
    ymax = _safe_float(df_shots["y"].max(), 68.0)
    pitch_len = 105.0 if xmax > 100.5 else 100.0
    pitch_w = 100.0 if ymax > 70.0 else 68.0
    return pitch_len, pitch_w


def _classify_shot_scenario(situation: str, is_penalty: bool) -> str:
    if is_penalty:
        return "penalty"
    s = str(situation or "").strip().lower()
    if any(tok in s for tok in ("corner", "freekick", "free_kick", "setpiece", "set_piece", "throw")):
        return "set_piece"
    if any(tok in s for tok in ("fastbreak", "fast_break", "counter")):
        return "transition"
    return "open_play"


def compute_spatial_grid_5x4(
    df_shots: pd.DataFrame,
    team_id: int,
    *,
    att_zone_meta: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Compute 5-channel x 4-zone spatial grid for both attack (for) and defense (against)."""
    empty_cell = lambda: {
        "shots_for": 0,
        "xg_for": 0.0,
        "share_for": 0.0,
        "shots_against": 0,
        "xg_against": 0.0,
        "share_against": 0.0,
        "set_piece_xg_for": 0.0,
        "fastbreak_xg_for": 0.0,
        "set_piece_xg_against": 0.0,
        "fastbreak_xg_against": 0.0,
    }
    grid: Dict[str, Dict[str, Dict[str, Any]]] = {
        zn: {ch: empty_cell() for ch in CHANNELS_5} for zn in ZONES_4
    }

    total_xg_for = 0.0
    total_xg_ag = 0.0
    total_shots_for = 0
    total_shots_ag = 0
    scenario_xg_for = {"open_play": 0.0, "transition": 0.0, "set_piece": 0.0, "penalty": 0.0}
    scenario_xg_ag = {"open_play": 0.0, "transition": 0.0, "set_piece": 0.0, "penalty": 0.0}
    scenario_cnt_for = {"open_play": 0, "transition": 0, "set_piece": 0, "penalty": 0}
    scenario_cnt_ag = {"open_play": 0, "transition": 0, "set_piece": 0, "penalty": 0}

    pitch_len, pitch_w = _detect_pitch_dims(df_shots)
    if not df_shots.empty:
        for _, row in df_shots.iterrows():
            is_pen = bool(row.get("is_penalty", False))
            scen = _classify_shot_scenario(str(row.get("situation") or ""), is_pen)
            xg = max(0.0, _safe_float(row.get("xg"), 0.0))
            is_for = _safe_int(row.get("team_id"), -1) == int(team_id)

            if is_for:
                scenario_xg_for[scen] += xg
                scenario_cnt_for[scen] += 1
            else:
                scenario_xg_ag[scen] += xg
                scenario_cnt_ag[scen] += 1

            if is_pen:
                continue

            ch, zn = _map_xy_to_5x4(
                _safe_float(row.get("x"), pitch_len * 0.85),
                _safe_float(row.get("y"), pitch_w * 0.5),
                pitch_len,
                pitch_w,
            )
            cell = grid[zn][ch]
            if is_for:
                cell["shots_for"] += 1
                cell["xg_for"] += xg
                total_xg_for += xg
                total_shots_for += 1
                if scen == "set_piece":
                    cell["set_piece_xg_for"] += xg
                elif scen == "transition":
                    cell["fastbreak_xg_for"] += xg
            else:
                cell["shots_against"] += 1
                cell["xg_against"] += xg
                total_xg_ag += xg
                total_shots_ag += 1
                if scen == "set_piece":
                    cell["set_piece_xg_against"] += xg
                elif scen == "transition":
                    cell["fastbreak_xg_against"] += xg

    # Normalize shares strictly (sum == 1.0 when total > 0)
    channel_totals_for = {ch: 0.0 for ch in CHANNELS_5}
    channel_totals_ag = {ch: 0.0 for ch in CHANNELS_5}
    for zn in ZONES_4:
        for ch in CHANNELS_5:
            cell = grid[zn][ch]
            cell["share_for"] = round(cell["xg_for"] / total_xg_for, 4) if total_xg_for > 1e-9 else 0.0
            cell["share_against"] = round(cell["xg_against"] / total_xg_ag, 4) if total_xg_ag > 1e-9 else 0.0
            channel_totals_for[ch] += cell["xg_for"]
            channel_totals_ag[ch] += cell["xg_against"]
            cell["xg_for"] = round(cell["xg_for"], 3)
            cell["xg_against"] = round(cell["xg_against"], 3)
            cell["set_piece_xg_for"] = round(cell["set_piece_xg_for"], 3)
            cell["fastbreak_xg_for"] = round(cell["fastbreak_xg_for"], 3)
            cell["set_piece_xg_against"] = round(cell["set_piece_xg_against"], 3)
            cell["fastbreak_xg_against"] = round(cell["fastbreak_xg_against"], 3)

    # Channel flow proxy combines direct shot shares with optional att_zone left/center/right shares
    corridor_left = _safe_float((att_zone_meta or {}).get("left"), 0.33)
    corridor_center = _safe_float((att_zone_meta or {}).get("center"), 0.34)
    corridor_right = _safe_float((att_zone_meta or {}).get("right"), 0.33)
    corridor_sum = max(corridor_left + corridor_center + corridor_right, 1e-6)
    corridor_prior = {
        "Left_Wing": 0.55 * (corridor_left / corridor_sum),
        "Left_HalfSpace": 0.45 * (corridor_left / corridor_sum) + 0.25 * (corridor_center / corridor_sum),
        "Center": 0.50 * (corridor_center / corridor_sum),
        "Right_HalfSpace": 0.45 * (corridor_right / corridor_sum) + 0.25 * (corridor_center / corridor_sum),
        "Right_Wing": 0.55 * (corridor_right / corridor_sum),
    }

    channel_flows: List[Dict[str, Any]] = []
    for ch in CHANNELS_5:
        sf = (channel_totals_for[ch] / total_xg_for) if total_xg_for > 1e-9 else 0.20
        sa = (channel_totals_ag[ch] / total_xg_ag) if total_xg_ag > 1e-9 else 0.20
        flow_w = 0.65 * sf + 0.35 * corridor_prior[ch]
        channel_flows.append(
            {
                "channel": ch,
                "xg_share_for": round(sf, 4),
                "xg_share_against": round(sa, 4),
                "net_threat_delta": round(sf - sa, 4),
                "flow_weight_proxy": round(flow_w, 4),
                "measurement_mode": MeasurementMode.PROXY.value,
            }
        )

    # Top attack & vulnerable defense channels for concise spatial chains
    top_att_ch = max(CHANNELS_5, key=lambda c: channel_totals_for[c]) if total_xg_for > 1e-9 else "Left_HalfSpace"
    top_def_vuln_ch = max(CHANNELS_5, key=lambda c: channel_totals_ag[c]) if total_xg_ag > 1e-9 else "Center"

    return {
        "channels": list(CHANNELS_5),
        "zones": list(ZONES_4),
        "grid": grid,
        "pitch_dims": {"length": pitch_len, "width": pitch_w},
        "totals": {
            "shots_for_np": total_shots_for,
            "shots_against_np": total_shots_ag,
            "xg_for_np": round(total_xg_for, 3),
            "xg_against_np": round(total_xg_ag, 3),
            "top_attack_channel": top_att_ch,
            "top_vulnerable_channel": top_def_vuln_ch,
        },
        "scenario_breakdown": {
            "xg_for": {k: round(v, 3) for k, v in scenario_xg_for.items()},
            "xg_against": {k: round(v, 3) for k, v in scenario_xg_ag.items()},
            "shots_for": scenario_cnt_for,
            "shots_against": scenario_cnt_ag,
        },
        "channel_flows": channel_flows,
        "measurement_mode": MeasurementMode.DIRECT.value if (total_shots_for + total_shots_ag) > 0 else MeasurementMode.UNAVAILABLE.value,
    }


def _pick_xi_role_player(
    xi: Sequence[Mapping[str, Any]],
    preferred_roles: Sequence[str],
    used_ids: set[int],
    *,
    sort_key: str = "pos_x",
    ascending: bool = False,
) -> Optional[Mapping[str, Any]]:
    candidates = [
        r for r in xi
        if r.get("player_id") is not None and _safe_int(r.get("player_id")) not in used_ids
    ]
    if not candidates:
        return None
    role_match = [
        r for r in candidates
        if str(r.get("expected_role") or r.get("role") or r.get("slot_code") or "").upper() in preferred_roles
    ]
    pool = role_match if role_match else candidates
    pool_sorted = sorted(
        pool,
        key=lambda r: _safe_float(r.get(sort_key), 0.5),
        reverse=not ascending,
    )
    chosen = pool_sorted[0]
    used_ids.add(_safe_int(chosen.get("player_id")))
    return chosen


def _bind_five_roles(
    xi: Sequence[Mapping[str, Any]],
    specs: Sequence[Tuple[str, str, Sequence[str], bool, str, bool]],
) -> Tuple[PatternRoleSlot, ...]:
    """Bind 5 canonical roles (including rest-defense / rest-attack) strictly to healthy XI slots."""
    used: set[int] = set()
    slots: List[PatternRoleSlot] = []
    for role_key, role_label, pref_roles, is_rest, skey, asc in specs:
        picked = _pick_xi_role_player(xi, pref_roles, used, sort_key=skey, ascending=asc)
        if picked is None:
            slots.append(
                PatternRoleSlot(
                    role_key=role_key,
                    role_label=role_label,
                    is_rest_role=is_rest,
                    player_id=None,
                    slot_code="",
                    pos_x=0.5,
                    pos_y=0.5,
                    contribution_score=0.0,
                )
            )
        else:
            slots.append(
                PatternRoleSlot(
                    role_key=role_key,
                    role_label=role_label,
                    is_rest_role=is_rest,
                    player_id=_safe_int(picked.get("player_id")),
                    slot_code=str(picked.get("slot_code") or ""),
                    pos_x=_safe_float(picked.get("pos_x"), 0.5),
                    pos_y=_safe_float(picked.get("pos_y"), 0.5),
                    contribution_score=_safe_float(picked.get("p_start"), 0.7),
                )
            )
    return tuple(slots)


def _recommend_from_net_ev(net_ev: float) -> str:
    if net_ev >= 0.05:
        return RecommendationCode.PRIMARY.value
    if net_ev <= -0.05:
        return RecommendationCode.AVOID.value
    return RecommendationCode.CAUTIOUS.value


def _build_dynamic_timeline_series(
    df_shots: pd.DataFrame,
    df_half_stats: pd.DataFrame,
    df_events: pd.DataFrame,
    team_id: int,
    *,
    is_home: bool = True,
    max_min: int = 95,
) -> Dict[str, Any]:
    """Build proxy bidirectional momentum curve from shot events + half stats + timeline markers."""
    bins = list(range(0, max_min, 5))
    bin_vals = [0.0 for _ in bins]

    h1_mom = 0.0
    h2_mom = 0.0
    late_mom = 0.0
    has_half_stats = False
    if not df_half_stats.empty:
        hs = df_half_stats.iloc[0]
        sign = 1.0 if is_home else -1.0
        h1_mom = _safe_float(hs.get("h1_momentum_mean"), 0.0) * sign
        h2_mom = _safe_float(hs.get("h2_momentum_mean"), 0.0) * sign
        late_mom = _safe_float(hs.get("late_momentum_75_90"), 0.0) * sign
        has_half_stats = True

    if has_half_stats:
        for idx, b0 in enumerate(bins):
            if b0 < 45:
                bin_vals[idx] += 0.35 * _clamp(h1_mom / 25.0, -1.0, 1.0)
            elif b0 < 75:
                bin_vals[idx] += 0.35 * _clamp(h2_mom / 25.0, -1.0, 1.0)
            else:
                bin_vals[idx] += 0.35 * _clamp(late_mom / 25.0, -1.0, 1.0)

    if not df_shots.empty:
        for _, s in df_shots.iterrows():
            m = _clamp(_safe_float(s.get("minute"), 0.0), 0.0, float(max_min - 1))
            idx = min(int(m // 5), len(bins) - 1)
            xg = max(0.02, _safe_float(s.get("xg"), 0.05))
            sgn = 1.0 if _safe_int(s.get("team_id"), -1) == int(team_id) else -1.0
            bin_vals[idx] += sgn * min(xg * 2.4, 1.2)

    bin_vals = [round(_clamp(v, -1.5, 1.5), 3) for v in bin_vals]

    markers: List[Dict[str, Any]] = []
    if not df_events.empty:
        for _, ev in df_events.iterrows():
            etype = str(ev.get("event_type") or "").upper()
            if any(k in etype for k in ("GOAL", "SUB", "CARD", "RED", "YELLOW")):
                markers.append(
                    {
                        "minute": round(_safe_float(ev.get("continuous_min") or ev.get("minute"), 0.0), 1),
                        "event_type": etype,
                        "is_our_team": _safe_int(ev.get("team_id"), -1) == int(team_id),
                        "home_score_after": _safe_int(ev.get("home_score_after"), 0),
                        "away_score_after": _safe_int(ev.get("away_score_after"), 0),
                    }
                )
    markers.sort(key=lambda x: x["minute"])

    # Dynamic phase segmentation driven by real sub/goal/red events rather than rigid equal slices
    split_points: List[float] = [0.0]
    for mk in markers:
        if any(k in mk["event_type"] for k in ("GOAL", "RED", "SUB")):
            if 10.0 <= mk["minute"] <= 85.0 and all(abs(mk["minute"] - sp) >= 8.0 for sp in split_points):
                split_points.append(mk["minute"])
    split_points.append(float(max(max_min, 90)))
    split_points = sorted(set(split_points))

    phases: List[Dict[str, Any]] = []
    for i in range(len(split_points) - 1):
        s0, s1 = split_points[i], split_points[i + 1]
        if s1 <= 20.0:
            p_label = "OPENING"
        elif s0 >= 75.0:
            p_label = "CLOSING"
        elif s0 >= 58.0:
            p_label = "FATIGUE_CRITICAL"
        elif i > 0 and any(mk["minute"] == s0 and "SUB" in mk["event_type"] for mk in markers):
            p_label = "SUB_SHIFT"
        else:
            p_label = "CONTESTED"
        phases.append({"start_min": round(s0, 1), "end_min": round(s1, 1), "phase_label": p_label})

    return {
        "bins_start_min": bins,
        "momentum_proxy": bin_vals,
        "markers": markers[:24],
        "phases": phases,
        "has_half_stats": has_half_stats,
        "measurement_mode": MeasurementMode.PROXY.value,
        "source_note": "shot_events_xg_plus_half_momentum_step",
    }


def build_tactical_patterns_payload(
    *,
    conn,
    our_team_id: int,
    opp_team_id: Optional[int],
    cutoff_utc: Optional[datetime],
    our_coach: Mapping[str, Any],
    opp_coach: Mapping[str, Any],
    env_ctx: Mapping[str, Any],
    tact_field: Mapping[str, Any],
    our_lineup: Mapping[str, Any],
    is_home: bool = True,
    mode: str = "preview",
    match_id: Optional[int] = None,
    aggregate_goal_diff_offset: int = 0,
    eb_k_shrink: float = 8.0,
) -> Dict[str, Any]:
    """Build complete L1_ADDITIVE tactical pattern & Net EV payload (strictly causal)."""
    store = StorageFacade(conn)

    # 1. Strictly causal historical matches & shots
    if cutoff_utc is not None:
        hist_m = store.matches.get_team_matches_before(our_team_id, cutoff_utc, ascending=False)
        hist_shots = store.matches.get_team_shots_before(our_team_id, cutoff_utc)
        hist_half = store.matches.get_team_half_stats(our_team_id, before_utc=cutoff_utc)
    else:
        hist_m = store.matches.get_team_matches(our_team_id, ascending=False)
        hist_shots = store.matches.get_team_shots(our_team_id)
        hist_half = store.matches.get_team_half_stats(our_team_id)

    valid_m = hist_m[hist_m["imputed_flag"] == 0] if (not hist_m.empty and "imputed_flag" in hist_m.columns) else hist_m
    sample_n = int(len(valid_m))
    eb_w = sample_n / (sample_n + max(float(eb_k_shrink), 1.0))

    # Extract historical tactical summary safely
    avg_poss = _safe_float(valid_m["possession_pct"].mean(), 50.0) if (not valid_m.empty and "possession_pct" in valid_m.columns) else 50.0
    avg_npxg_for = _safe_float(valid_m["npxg_for"].mean(), 1.25) if (not valid_m.empty and "npxg_for" in valid_m.columns) else 1.25
    avg_npxg_ag = _safe_float(valid_m["npxg_against"].mean(), 1.15) if (not valid_m.empty and "npxg_against" in valid_m.columns) else 1.15
    avg_tilt = _safe_float(our_coach.get("avg_half_pitch_tilt"), 0.50)
    avg_ppda = _safe_float(our_coach.get("avg_proxy_ppda"), 9.5)
    opp_ppda = _safe_float(opp_coach.get("avg_proxy_ppda"), 9.5)
    opp_style = str(opp_coach.get("style_code") or "UNKNOWN")
    opp_form_fam = str(opp_coach.get("primary_formation") or "UNKNOWN")

    # Corridor metadata from coach five channels (fallback balanced)
    c5 = our_coach.get("five_channels") or {}
    l_sh = _safe_float((c5.get("Left_Wing") or {}).get("npxg_for"), 0.15) + _safe_float((c5.get("Left_HalfSpace") or {}).get("npxg_for"), 0.18)
    m_sh = _safe_float((c5.get("Center") or {}).get("npxg_for"), 0.34)
    r_sh = _safe_float((c5.get("Right_Wing") or {}).get("npxg_for"), 0.15) + _safe_float((c5.get("Right_HalfSpace") or {}).get("npxg_for"), 0.18)
    att_zone_meta = {"left": l_sh, "center": m_sh, "right": r_sh}

    # Historical 5x4 spatial grid (strictly causal)
    spatial_hist = compute_spatial_grid_5x4(hist_shots, our_team_id, att_zone_meta=att_zone_meta)
    sb_for = spatial_hist["scenario_breakdown"]["xg_for"]
    sb_ag = spatial_hist["scenario_breakdown"]["xg_against"]
    tot_for_np = max(sum(v for k, v in sb_for.items() if k != "penalty"), 1e-6)
    tot_ag_np = max(sum(v for k, v in sb_ag.items() if k != "penalty"), 1e-6)

    # Empirical shares with EB smoothing toward balanced league priors
    raw_open_share = sb_for.get("open_play", 0.0) / tot_for_np if sample_n > 0 else 0.62
    raw_trans_share = sb_for.get("transition", 0.0) / tot_for_np if sample_n > 0 else 0.16
    raw_sp_share = sb_for.get("set_piece", 0.0) / tot_for_np if sample_n > 0 else 0.22

    open_share = eb_w * raw_open_share + (1.0 - eb_w) * 0.62
    trans_share = eb_w * raw_trans_share + (1.0 - eb_w) * 0.16
    sp_share = eb_w * raw_sp_share + (1.0 - eb_w) * 0.22
    s_norm = max(open_share + trans_share + sp_share, 1e-6)
    open_share, trans_share, sp_share = open_share / s_norm, trans_share / s_norm, sp_share / s_norm

    # Direct vs short possession split proxy based on possession & tilt
    direct_ratio = _clamp(0.45 - 0.008 * (avg_poss - 50.0) - 0.25 * (avg_tilt - 0.50), 0.14, 0.55)
    high_press_ratio = _clamp(0.55 - 0.035 * (avg_ppda - 8.5), 0.18, 0.72)

    # Tactical deltas from cross_matchup (aligned with match_simulation, NO double counting)
    td = tact_field.get("tactical_deltas") or {}
    tact_att_mod = _clamp(_safe_float(td.get("att_mod"), 1.0), 0.85, 1.15)
    tact_def_mod = _clamp(_safe_float(td.get("def_mod"), 1.0), 0.85, 1.15)
    pers_att_mod = _clamp(_safe_float(td.get("personnel_att_mod"), 1.0), 0.85, 1.15)
    pers_def_mod = _clamp(_safe_float(td.get("personnel_def_mod"), 1.0), 0.85, 1.15)
    combined_att_mod = tact_att_mod * pers_att_mod
    combined_def_mod = tact_def_mod * pers_def_mod

    top_att_ch = spatial_hist["totals"]["top_attack_channel"]
    top_def_ch = spatial_hist["totals"]["top_vulnerable_channel"]

    # Bind roles strictly to projected healthy XI
    xi = list(our_lineup.get("projected_xi") or [])

    # === 5 Canonical Attack Patterns ===
    att_w_short = open_share * (1.0 - direct_ratio)
    att_w_direct = open_share * direct_ratio
    att_w_high_tr = trans_share * high_press_ratio
    att_w_low_tr = trans_share * (1.0 - high_press_ratio)
    att_w_sp = sp_share

    def _make_att_pattern(
        pid: str,
        scen_key: str,
        label_zh: str,
        sub_phase: str,
        triggers: Tuple[str, ...],
        chain: Tuple[str, ...],
        weight: float,
        base_gain: float,
        base_risk: float,
        rest_code: str,
        role_specs: Sequence[Tuple[str, str, Sequence[str], bool, str, bool]],
        metrics: Dict[str, Any],
        metric_modes: Dict[str, str],
        mode_tag: str = MeasurementMode.PROXY.value,
    ) -> TacticalPatternRecord:
        gain = max(0.0, base_gain * combined_att_mod)
        risk = max(0.0, base_risk / max(combined_def_mod, 0.85))
        net = gain - risk
        return TacticalPatternRecord(
            pattern_id=pid,
            side=PatternSide.ATTACK.value,
            scenario_key=scen_key,
            label_zh=label_zh,
            sub_phase=sub_phase,
            trigger_codes=triggers,
            spatial_chain=chain,
            covered_scenarios=(scen_key,),
            frequency_rate=weight,
            frequency_share=weight,
            sample_n=sample_n,
            confidence_tier=confidence_label_from_n(sample_n),
            measurement_mode=mode_tag,
            roles=_bind_five_roles(xi, role_specs),
            metrics=metrics,
            metric_modes=metric_modes,
            net_ev=PatternNetEV(
                expected_gain=gain,
                expected_risk=risk,
                net_ev=net,
                weight=weight,
                recommendation=_recommend_from_net_ev(net),
                rest_coupling_code=rest_code,
                rest_coupling_risk=risk,
                measurement_mode=mode_tag,
            ),
            data_sources=("fact_shot_events", "fact_matches_all_comps", "lineup_projector"),
        )

    att_patterns: List[TacticalPatternRecord] = [
        _make_att_pattern(
            "ATT_SHORT_BUILD",
            "possession_short",
            "POSSESSION_SHORT_BUILD",
            "BUILD_TO_MID_TO_FINAL3RD",
            ("TRIGGER_BAIT_PRESS", "TRIGGER_WEAK_SIDE_SWITCH"),
            (f"Build:Center", f"Mid:{top_att_ch}", f"Box:{top_att_ch}"),
            att_w_short,
            avg_npxg_for * att_w_short,
            avg_npxg_ag * 0.28 * att_w_short,
            "REST_DEF_2CB_1DM",
            [
                ("organizer", "ORGANIZER", ("CM_DM",), False, "pos_x", True),
                ("decoy_runner", "DECOY_RUNNER", ("AM_W", "WB_FB"), False, "pos_y", True),
                ("connector", "CONNECTOR", ("CM_DM", "AM_W"), False, "pos_x", False),
                ("finisher", "FINISHER", ("ST", "AM_W"), False, "pos_x", False),
                ("rest_defense", "REST_DEFENSE_ANCHOR", ("CB",), True, "pos_x", True),
            ],
            {
                "npxg_share": round(att_w_short, 3),
                "avg_possession_pct": round(avg_poss, 1),
                "half_pitch_tilt": round(avg_tilt, 3),
                "line_breaking_passes": None,
            },
            {
                "npxg_share": MeasurementMode.PROXY.value,
                "avg_possession_pct": MeasurementMode.DIRECT.value,
                "half_pitch_tilt": MeasurementMode.DIRECT.value,
                "line_breaking_passes": MeasurementMode.UNAVAILABLE.value,
            },
        ),
        _make_att_pattern(
            "ATT_DIRECT_LONG",
            "possession_direct",
            "DIRECT_LONG_SECOND_BALL",
            "DIRECT_TO_PIVOT_SECOND_BALL",
            ("TRIGGER_OPP_HIGH_LINE", "TRIGGER_HIGH_PRESS_BYPASS") if opp_ppda < 9.5 else ("TRIGGER_DIRECT_CHANNEL",),
            ("Build:Center", f"Final3rd:{top_att_ch}", "Box:Center"),
            att_w_direct,
            avg_npxg_for * att_w_direct,
            avg_npxg_ag * 0.22 * att_w_direct,
            "REST_DEF_BACKLINE_HOLD",
            [
                ("launcher", "LAUNCHER", ("CB", "GK"), False, "pos_x", True),
                ("target_pivot", "TARGET_PIVOT", ("ST",), False, "pos_x", False),
                ("second_ball", "SECOND_BALL_HUNTER", ("CM_DM", "AM_W"), False, "pos_x", False),
                ("runner_behind", "RUNNER_BEHIND", ("AM_W", "ST"), False, "pos_x", False),
                ("rest_defense", "BACKLINE_GUARD", ("CB",), True, "pos_x", True),
            ],
            {
                "npxg_share": round(att_w_direct, 3),
                "opp_ppda": round(opp_ppda, 2),
                "second_ball_recovery_rate": None,
            },
            {
                "npxg_share": MeasurementMode.PROXY.value,
                "opp_ppda": MeasurementMode.DIRECT.value,
                "second_ball_recovery_rate": MeasurementMode.UNAVAILABLE.value,
            },
        ),
        _make_att_pattern(
            "ATT_HIGH_TRANSITION",
            "transition_high",
            "HIGH_TRANSITION_COUNTERPRESS",
            "HIGH_WIN_DIRECT_BOX",
            ("TRIGGER_COUNTERPRESS_WIN", "TRIGGER_UNSETTLED_BLOCK"),
            (f"Final3rd:{top_att_ch}", f"Box:{top_att_ch}"),
            att_w_high_tr,
            avg_npxg_for * att_w_high_tr,
            avg_npxg_ag * 0.30 * att_w_high_tr,
            "REST_DEF_MID_COVER",
            [
                ("presser", "PRESSER", ("AM_W", "ST", "CM_DM"), False, "pos_x", False),
                ("decoy_runner", "FORWARD_DECOY", ("AM_W", "WB_FB"), False, "pos_y", False),
                ("finisher", "FINISHER", ("ST", "AM_W"), False, "pos_x", False),
                ("connector", "SUPPORT_CONNECTOR", ("CM_DM",), False, "pos_x", False),
                ("rest_defense", "MID_BACK_COVER", ("CB", "CM_DM"), True, "pos_x", True),
            ],
            {
                "npxg_share": round(att_w_high_tr, 3),
                "fastbreak_xg_hist": round(sb_for.get("transition", 0.0), 3),
                "box_entry_5s_rate": None,
            },
            {
                "npxg_share": MeasurementMode.PROXY.value,
                "fastbreak_xg_hist": MeasurementMode.DIRECT.value,
                "box_entry_5s_rate": MeasurementMode.UNAVAILABLE.value,
            },
        ),
        _make_att_pattern(
            "ATT_LOW_COUNTER",
            "transition_low",
            "MID_LOW_FAST_COUNTER",
            "DEEP_WIN_VERTICAL_WEAKSIDE",
            ("TRIGGER_CLEAR_FIRST_OUTLET", "TRIGGER_WIDE_SPACE_EXPLOIT"),
            ("Build:Center", f"Mid:{top_att_ch}", f"Box:{top_att_ch}"),
            att_w_low_tr,
            avg_npxg_for * att_w_low_tr,
            avg_npxg_ag * 0.20 * att_w_low_tr,
            "REST_DEF_DEEP_SWEEP",
            [
                ("first_outlet", "FIRST_OUTLET", ("GK", "CB", "CM_DM"), False, "pos_x", True),
                ("counter_pivot", "COUNTER_PIVOT", ("ST", "CM_DM"), False, "pos_x", False),
                ("sprinter", "SPRINT_FINISHER", ("AM_W", "ST"), False, "pos_y", True),
                ("weak_side", "WEAKSIDE_RUNNER", ("AM_W", "WB_FB"), False, "pos_y", False),
                ("rest_defense", "REST_DEFENSE_SWEEP", ("CB",), True, "pos_x", True),
            ],
            {
                "npxg_share": round(att_w_low_tr, 3),
                "fastbreak_shots_hist": int(spatial_hist["scenario_breakdown"]["shots_for"].get("transition", 0)),
                "counter_speed_mps": None,
            },
            {
                "npxg_share": MeasurementMode.PROXY.value,
                "fastbreak_shots_hist": MeasurementMode.DIRECT.value,
                "counter_speed_mps": MeasurementMode.UNAVAILABLE.value,
            },
        ),
        _make_att_pattern(
            "ATT_SET_PIECE",
            "set_piece_np",
            "SET_PIECE_ATTACK_NP",
            "CORNER_FK_NEAR_FAR_EDGE",
            ("TRIGGER_SET_PIECE_ROUTINE",),
            ("Final3rd:Left_Wing", "Box:Center"),
            att_w_sp,
            avg_npxg_for * att_w_sp,
            avg_npxg_ag * 0.14 * att_w_sp,
            "REST_DEF_EDGE_AND_DEEP",
            [
                ("taker", "SET_PIECE_TAKER", ("AM_W", "CM_DM", "WB_FB"), False, "pos_y", True),
                ("screener", "SCREENER", ("ST", "CB"), False, "pos_x", False),
                ("target", "AERIAL_TARGET", ("CB", "ST"), False, "pos_x", False),
                ("edge_guard", "EDGE_GUARD", ("CM_DM",), True, "pos_x", True),
                ("rest_defense", "COUNTER_GUARD", ("WB_FB", "CB"), True, "pos_x", True),
            ],
            {
                "set_piece_xg_hist": round(sb_for.get("set_piece", 0.0), 3),
                "set_piece_shots_hist": int(spatial_hist["scenario_breakdown"]["shots_for"].get("set_piece", 0)),
                "set_piece_share": round(att_w_sp, 3),
            },
            {
                "set_piece_xg_hist": MeasurementMode.DIRECT.value,
                "set_piece_shots_hist": MeasurementMode.DIRECT.value,
                "set_piece_share": MeasurementMode.PROXY.value,
            },
            mode_tag=MeasurementMode.DIRECT.value if sample_n >= 3 else MeasurementMode.PROXY.value,
        ),
    ]

    # === 5 Canonical Defense Patterns ===
    raw_def_trans = sb_ag.get("transition", 0.0) / tot_ag_np if sample_n > 0 else 0.18
    raw_def_sp = sb_ag.get("set_piece", 0.0) / tot_ag_np if sample_n > 0 else 0.22
    raw_def_open = max(0.20, 1.0 - raw_def_trans - raw_def_sp)
    def_open = eb_w * raw_def_open + (1.0 - eb_w) * 0.60
    def_trans = eb_w * raw_def_trans + (1.0 - eb_w) * 0.18
    def_sp = eb_w * raw_def_sp + (1.0 - eb_w) * 0.22
    d_norm = max(def_open + def_trans + def_sp, 1e-6)
    def_open, def_trans, def_sp = def_open / d_norm, def_trans / d_norm, def_sp / d_norm

    hp_w = def_open * _clamp(high_press_ratio * 0.72, 0.16, 0.48)
    mb_w = def_open * 0.42
    lb_w = max(0.08, def_open - hp_w - mb_w)

    def _make_def_pattern(
        pid: str,
        scen_key: str,
        label_zh: str,
        sub_phase: str,
        triggers: Tuple[str, ...],
        chain: Tuple[str, ...],
        weight: float,
        base_gain: float,
        base_risk: float,
        rest_code: str,
        role_specs: Sequence[Tuple[str, str, Sequence[str], bool, str, bool]],
        metrics: Dict[str, Any],
        metric_modes: Dict[str, str],
        mode_tag: str = MeasurementMode.PROXY.value,
    ) -> TacticalPatternRecord:
        gain = max(0.0, base_gain * combined_att_mod)
        risk = max(0.0, base_risk / max(combined_def_mod, 0.85))
        net = gain - risk
        return TacticalPatternRecord(
            pattern_id=pid,
            side=PatternSide.DEFENSE.value,
            scenario_key=scen_key,
            label_zh=label_zh,
            sub_phase=sub_phase,
            trigger_codes=triggers,
            spatial_chain=chain,
            covered_scenarios=(scen_key,),
            frequency_rate=weight,
            frequency_share=weight,
            sample_n=sample_n,
            confidence_tier=confidence_label_from_n(sample_n),
            measurement_mode=mode_tag,
            roles=_bind_five_roles(xi, role_specs),
            metrics=metrics,
            metric_modes=metric_modes,
            net_ev=PatternNetEV(
                expected_gain=gain,
                expected_risk=risk,
                net_ev=net,
                weight=weight,
                recommendation=_recommend_from_net_ev(net),
                rest_coupling_code=rest_code,
                rest_coupling_risk=risk,
                measurement_mode=mode_tag,
            ),
            data_sources=("fact_shot_events", "fact_matches_all_comps", "coach_profiler"),
        )

    def_patterns: List[TacticalPatternRecord] = [
        _make_def_pattern(
            "DEF_HIGH_PRESS",
            "high_press",
            "HIGH_PRESS_TRAP",
            "BLOCK_CENTER_WIDE_TRAP",
            ("TRIGGER_BACKPASS_GK", "TRIGGER_WIDE_TRAP"),
            ("Final3rd:Center", f"Mid:{top_att_ch}", f"Build:{top_def_ch}"),
            hp_w,
            avg_npxg_for * att_w_high_tr * 0.85,
            avg_npxg_ag * hp_w,
            "REST_ATT_HIGH_OUTLET",
            [
                ("first_press", "FIRST_PRESSER", ("ST", "AM_W"), False, "pos_x", False),
                ("cover_press", "COVER_PRESSER", ("AM_W", "CM_DM"), False, "pos_x", False),
                ("offside_cb", "OFFSIDE_CB", ("CB",), False, "pos_x", False),
                ("sweeper_gk", "SWEEPER_GK", ("GK",), False, "pos_x", True),
                ("rest_attack", "REST_ATTACK_FINISH", ("ST", "AM_W"), True, "pos_x", False),
            ],
            {"proxy_ppda": round(avg_ppda, 2), "xga_share": round(hp_w, 3), "forced_long_ball_rate": None},
            {
                "proxy_ppda": MeasurementMode.DIRECT.value,
                "xga_share": MeasurementMode.PROXY.value,
                "forced_long_ball_rate": MeasurementMode.UNAVAILABLE.value,
            },
        ),
        _make_def_pattern(
            "DEF_MID_BLOCK",
            "mid_block",
            "MID_BLOCK_TRAP",
            "COMPACT_HALFSPACE_TRAP",
            ("TRIGGER_MID_THIRD_ENTRY",),
            ("Mid:Center", f"Mid:{top_def_ch}"),
            mb_w,
            avg_npxg_for * att_w_low_tr * 0.55,
            avg_npxg_ag * mb_w,
            "REST_ATT_SPLIT_STRIKER",
            [
                ("screen_fwd", "SCREEN_FORWARD", ("ST",), False, "pos_x", False),
                ("interceptor", "MID_INTERCEPTOR", ("CM_DM",), False, "pos_x", True),
                ("wide_trap", "WIDE_TRAPPER", ("WB_FB", "AM_W"), False, "pos_y", True),
                ("line_leader", "LINE_LEADER", ("CB",), False, "pos_x", True),
                ("rest_attack", "REST_ATTACK_OUTLET", ("AM_W", "ST"), True, "pos_x", False),
            ],
            {"xga_share": round(mb_w, 3), "compactness_proxy": round(_clamp(1.0 - abs(avg_tilt - 0.5), 0.3, 0.95), 3)},
            {"xga_share": MeasurementMode.PROXY.value, "compactness_proxy": MeasurementMode.PROXY.value},
        ),
        _make_def_pattern(
            "DEF_LOW_BLOCK",
            "low_block",
            "LOW_BLOCK_BOX_PROTECT",
            "LOCK_BOX_ARC_LIMIT_CROSS",
            ("TRIGGER_OPP_FINAL3RD_SETTLED",),
            (f"Final3rd:{top_def_ch}", "Box:Center"),
            lb_w,
            avg_npxg_for * att_w_low_tr * 0.45,
            avg_npxg_ag * lb_w,
            "REST_ATT_TARGET_PIVOT",
            [
                ("aerial_core", "AERIAL_CORE", ("CB",), False, "pos_x", True),
                ("duel_stopper", "WIDE_DUEL_STOPPER", ("WB_FB",), False, "pos_y", True),
                ("weak_tuck", "WEAKSIDE_TUCK", ("WB_FB", "CM_DM"), False, "pos_y", False),
                ("gk_anchor", "GK_ANCHOR", ("GK",), False, "pos_x", True),
                ("rest_attack", "REST_ATTACK_PIVOT", ("ST",), True, "pos_x", False),
            ],
            {"xga_share": round(lb_w, 3), "np_xga_pm": round(avg_npxg_ag, 3)},
            {"xga_share": MeasurementMode.PROXY.value, "np_xga_pm": MeasurementMode.DIRECT.value},
        ),
        _make_def_pattern(
            "DEF_TRANSITION",
            "transition_defense",
            "TRANSITION_DEFENSE_DELAY",
            "COUNTERPRESS_THEN_DELAY",
            ("TRIGGER_POSSESSION_LOSS", "TRIGGER_COUNTER_RISK"),
            (f"Mid:{top_def_ch}", f"Box:{top_def_ch}"),
            def_trans,
            avg_npxg_for * att_w_high_tr * 0.20,
            avg_npxg_ag * def_trans,
            "REST_ATT_HOLD_OUTLET",
            [
                ("counterpress", "COUNTERPRESSER", ("AM_W", "CM_DM"), False, "pos_x", False),
                ("delayer", "DELAYER", ("CM_DM",), False, "pos_x", True),
                ("recovery_run", "RECOVERY_RUNNER", ("WB_FB", "CB"), False, "pos_y", True),
                ("tactical_foul", "TACTICAL_FOULER", ("CM_DM", "CB"), False, "pos_x", True),
                ("rest_attack", "REST_ATTACK_HOLD", ("ST",), True, "pos_x", False),
            ],
            {
                "fastbreak_xga_hist": round(sb_ag.get("transition", 0.0), 3),
                "fastbreak_shots_ag": int(spatial_hist["scenario_breakdown"]["shots_against"].get("transition", 0)),
            },
            {
                "fastbreak_xga_hist": MeasurementMode.DIRECT.value,
                "fastbreak_shots_ag": MeasurementMode.DIRECT.value,
            },
        ),
        _make_def_pattern(
            "DEF_SET_PIECE",
            "set_piece_defense",
            "SET_PIECE_DEFENSE",
            "ZONAL_MAN_MIX_NEAR_POST",
            ("TRIGGER_OPP_SET_PIECE",),
            ("Final3rd:Right_Wing", "Box:Center"),
            def_sp,
            avg_npxg_for * att_w_low_tr * 0.15,
            avg_npxg_ag * def_sp,
            "REST_ATT_HALFWAY_OUTLET",
            [
                ("zonal_core", "ZONAL_CORE", ("CB",), False, "pos_x", True),
                ("marker", "MAN_MARKER", ("CB", "ST"), False, "pos_x", False),
                ("post_edge", "POST_EDGE_GUARD", ("CM_DM", "WB_FB"), False, "pos_x", True),
                ("gk_claim", "GK_CLAIM", ("GK",), False, "pos_x", True),
                ("rest_attack", "REST_ATTACK_AMBUSH", ("AM_W", "ST"), True, "pos_x", False),
            ],
            {
                "set_piece_xga_hist": round(sb_ag.get("set_piece", 0.0), 3),
                "set_piece_shots_ag": int(spatial_hist["scenario_breakdown"]["shots_against"].get("set_piece", 0)),
            },
            {
                "set_piece_xga_hist": MeasurementMode.DIRECT.value,
                "set_piece_shots_ag": MeasurementMode.DIRECT.value,
            },
            mode_tag=MeasurementMode.DIRECT.value if sample_n >= 3 else MeasurementMode.PROXY.value,
        ),
    ]

    # === Aggregate Net EV Summary (aligned with expected npxG differential) ===
    att_net_total = sum(p.net_ev.net_ev for p in att_patterns if p.net_ev is not None)
    def_net_total = sum(p.net_ev.net_ev for p in def_patterns if p.net_ev is not None)
    overall_net_ev = 0.55 * att_net_total + 0.45 * def_net_total

    all_ranked = sorted(
        att_patterns + def_patterns,
        key=lambda p: abs(p.net_ev.net_ev if p.net_ev is not None else 0.0),
        reverse=True,
    )
    key_levers = [
        {
            "pattern_id": p.pattern_id,
            "side": p.side,
            "label_zh": p.label_zh,
            "net_ev": p.net_ev.net_ev if p.net_ev is not None else 0.0,
            "recommendation": p.net_ev.recommendation if p.net_ev is not None else "CAUTIOUS",
            "sample_n": p.sample_n,
        }
        for p in all_ranked[:3]
    ]

    # === Match-Specific Context, Spatial Actuals & Dual-Track Audit (Review Mode) ===
    comp_format = "KNOCKOUT_TWO_LEG" if aggregate_goal_diff_offset != 0 else "LEAGUE_SINGLE"
    weather_tag = "NORMAL"
    timeline_series: Dict[str, Any] = {"bins_start_min": [], "momentum_proxy": [], "markers": [], "phases": [], "measurement_mode": MeasurementMode.UNAVAILABLE.value}
    spatial_actual: Optional[Dict[str, Any]] = None
    dual_track_audits: List[PatternDualTrackAudit] = []
    dual_track_summary: Dict[str, Any] = {"available": False}

    if match_id is not None and mode == "review":
        m_shots = store.matches.get_match_shots(int(match_id))
        m_half = store.matches.get_team_half_stats(our_team_id, before_utc=None)
        if not m_half.empty and "match_id" in m_half.columns:
            m_half = m_half[m_half["match_id"] == int(match_id)]
        m_events = store.matches.get_match_timeline_events(int(match_id))
        w_info = store.matches.get_match_weather(int(match_id))
        if w_info and (_safe_float(w_info.get("precip_mm"), 0.0) >= 2.0 or _safe_float(w_info.get("wind_kph"), 0.0) >= 30.0):
            weather_tag = "ADVERSE"

        spatial_actual = compute_spatial_grid_5x4(m_shots, our_team_id, att_zone_meta=att_zone_meta)
        timeline_series = _build_dynamic_timeline_series(m_shots, m_half, m_events, our_team_id, is_home=is_home)

        # Compute actual match metrics per pattern bucket
        act_sb_for = spatial_actual["scenario_breakdown"]["xg_for"]
        act_sb_ag = spatial_actual["scenario_breakdown"]["xg_against"]
        act_goals_for = 0
        act_goals_ag = 0
        if not m_shots.empty:
            for _, s in m_shots.iterrows():
                if bool(s.get("is_goal", False)):
                    if _safe_int(s.get("team_id"), -1) == int(our_team_id):
                        act_goals_for += 1
                    else:
                        act_goals_ag += 1

        # Separate attribution across process vs result
        for p in att_patterns + def_patterns:
            exp_net = p.net_ev.net_ev if p.net_ev is not None else 0.0
            if p.side == "attack":
                if p.scenario_key == "set_piece_np":
                    proc_v = _safe_float(act_sb_for.get("set_piece"), 0.0)
                    res_v = proc_v + (act_goals_for - sum(act_sb_for.values())) * p.frequency_share
                elif "transition" in p.scenario_key:
                    proc_v = _safe_float(act_sb_for.get("transition"), 0.0) * (0.6 if p.scenario_key == "transition_high" else 0.4)
                    res_v = proc_v + (act_goals_for - sum(act_sb_for.values())) * p.frequency_share
                else:
                    proc_v = _safe_float(act_sb_for.get("open_play"), 0.0) * (p.frequency_share / max(open_share, 0.1))
                    res_v = proc_v + (act_goals_for - sum(act_sb_for.values())) * p.frequency_share
                proc_delta = proc_v - (p.net_ev.expected_gain if p.net_ev is not None else 0.0)
                res_delta = res_v - (p.net_ev.expected_gain if p.net_ev is not None else 0.0)
            else:
                if p.scenario_key == "set_piece_defense":
                    risk_act = _safe_float(act_sb_ag.get("set_piece"), 0.0)
                elif p.scenario_key == "transition_defense":
                    risk_act = _safe_float(act_sb_ag.get("transition"), 0.0)
                else:
                    risk_act = _safe_float(act_sb_ag.get("open_play"), 0.0) * (p.frequency_share / max(def_open, 0.1))
                proc_v = -risk_act
                res_v = proc_v - (act_goals_ag - sum(act_sb_ag.values())) * p.frequency_share
                proc_delta = risk_act - (p.net_ev.expected_risk if p.net_ev is not None else 0.0)
                proc_delta = -proc_delta  # positive means conceded less risk than expected
                res_delta = res_v - (-(p.net_ev.expected_risk if p.net_ev is not None else 0.0))

            proc_hit = proc_delta >= -0.06
            res_hit = res_delta >= -0.10
            if not proc_hit and abs(proc_delta) >= 0.12 and opp_style != "UNKNOWN":
                attr = VarianceAttributionCode.OPPONENT_COUNTERED.value
            elif not proc_hit:
                attr = VarianceAttributionCode.EXECUTION_OR_FATIGUE_DROP.value
            else:
                attr = VarianceAttributionCode.RANDOM_VARIANCE.value

            dual_track_audits.append(
                PatternDualTrackAudit(
                    pattern_id=p.pattern_id,
                    side=p.side,
                    label_zh=p.label_zh,
                    expected_net_ev=exp_net,
                    actual_process_value=proc_v,
                    actual_result_value=res_v,
                    process_delta=proc_delta,
                    result_delta=res_delta,
                    process_hit=proc_hit,
                    result_hit=res_hit,
                    sample_n=p.sample_n,
                    attribution_code=attr,
                    measurement_mode=p.measurement_mode,
                    notes=(f"mode={p.measurement_mode}", f"n={p.sample_n}"),
                )
            )

        max_dev = max(dual_track_audits, key=lambda a: abs(a.result_delta), default=None)
        dual_track_summary = {
            "available": True,
            "process_hit_count": sum(1 for a in dual_track_audits if a.process_hit),
            "result_hit_count": sum(1 for a in dual_track_audits if a.result_hit),
            "total_patterns": len(dual_track_audits),
            "max_deviation_pattern": max_dev.pattern_id if max_dev else None,
            "max_deviation_label": max_dev.label_zh if max_dev else None,
            "max_deviation_attribution": max_dev.attribution_code if max_dev else None,
        }
    else:
        # Preview mode: synthetic dynamic phase skeleton (0->20->58->75->90)
        timeline_series = {
            "bins_start_min": list(range(0, 90, 5)),
            "momentum_proxy": [0.0 for _ in range(18)],
            "markers": [],
            "phases": [
                {"start_min": 0.0, "end_min": 20.0, "phase_label": "OPENING"},
                {"start_min": 20.0, "end_min": 58.0, "phase_label": "CONTESTED"},
                {"start_min": 58.0, "end_min": 75.0, "phase_label": "FATIGUE_CRITICAL"},
                {"start_min": 75.0, "end_min": 90.0, "phase_label": "CLOSING"},
            ],
            "has_half_stats": False,
            "measurement_mode": MeasurementMode.PROXY.value,
            "source_note": "pre_match_phase_skeleton",
        }

    ctx_slice = TacticalContextSlice(
        competition_format=comp_format,
        effective_goal_diff=int(aggregate_goal_diff_offset),
        score_bucket=bucket_effective_goal_diff(int(aggregate_goal_diff_offset)).value,
        phase_label="OPENING" if mode == "preview" else "CONTESTED",
        start_min=0.0,
        end_min=90.0,
        man_diff=0,
        is_home=bool(is_home),
        opponent_style_code=opp_style,
        opp_formation_family=opp_form_fam,
        weather_tag=weather_tag,
    )

    # === Concrete Per-Pattern Hard-Action Expected & Actual Outcomes ===
    def _count_shot_outcomes(df_s: pd.DataFrame, tid_filter: int, *, is_our: bool) -> Dict[str, Dict[str, int]]:
        buckets = {
            "open_play": {"shots": 0, "sot": 0, "goals": 0, "contested_off": 0},
            "transition": {"shots": 0, "sot": 0, "goals": 0, "contested_off": 0},
            "set_piece": {"shots": 0, "sot": 0, "goals": 0, "contested_off": 0},
        }
        if df_s.empty:
            return buckets
        for _, s in df_s.iterrows():
            if bool(s.get("is_penalty", False)):
                continue
            sid = _safe_int(s.get("team_id"), -1)
            if (is_our and sid != int(tid_filter)) or ((not is_our) and sid == int(tid_filter)):
                continue
            sc = _classify_shot_scenario(str(s.get("situation") or ""), False)
            if sc not in buckets:
                sc = "open_play"
            is_g = bool(s.get("is_goal", False))
            is_sot = (_safe_float(s.get("xgot"), 0.0) > 0.0) or is_g
            buckets[sc]["shots"] += 1
            if is_sot:
                buckets[sc]["sot"] += 1
            else:
                buckets[sc]["contested_off"] += 1
            if is_g:
                buckets[sc]["goals"] += 1
        return buckets

    hist_att_b = _count_shot_outcomes(hist_shots, our_team_id, is_our=True)
    hist_def_b = _count_shot_outcomes(hist_shots, our_team_id, is_our=False)

    if cutoff_utc is not None:
        df_hp_def = store.players.get_team_player_history_before(our_team_id, cutoff_utc, only_played=True)
    else:
        df_hp_def = store.players.get_team_appearances(our_team_id, only_played=True)
    n_def_m = int(df_hp_def["match_id"].nunique()) if not df_hp_def.empty else 0
    if n_def_m > 0:
        hist_stops_pm = float(
            (
                df_hp_def["tackles_won"].clip(lower=0).sum()
                + df_hp_def["interceptions"].clip(lower=0).sum()
                + df_hp_def["recoveries"].clip(lower=0).sum()
            )
            / float(n_def_m)
        )
        hist_blocks_pm = float(df_hp_def["blocks"].clip(lower=0).sum() / float(n_def_m))
    else:
        hist_stops_pm = 58.0
        hist_blocks_pm = 3.2

    denom_n = float(max(sample_n, 1))
    open_split_short = att_w_short / max(att_w_short + att_w_direct, 1e-6)
    open_split_direct = 1.0 - open_split_short
    tr_split_high = att_w_high_tr / max(att_w_high_tr + att_w_low_tr, 1e-6)
    tr_split_low = 1.0 - tr_split_high

    def _att_bucket_and_split(scen_key: str) -> Tuple[str, float]:
        if scen_key == "possession_short":
            return "open_play", open_split_short
        if scen_key == "possession_direct":
            return "open_play", open_split_direct
        if scen_key == "transition_high":
            return "transition", tr_split_high
        if scen_key == "transition_low":
            return "transition", tr_split_low
        return "set_piece", 1.0

    def_open_sum = max(hp_w + mb_w + lb_w, 1e-6)
    def_total_w = max(hp_w + mb_w + lb_w + def_trans + def_sp, 1e-6)

    def _def_bucket_and_split(scen_key: str, w_pat: float) -> Tuple[str, float, float]:
        w_norm = w_pat / def_total_w
        if scen_key == "high_press":
            return "open_play", hp_w / def_open_sum, w_norm
        if scen_key == "mid_block":
            return "open_play", mb_w / def_open_sum, w_norm
        if scen_key == "low_block":
            return "open_play", lb_w / def_open_sum, w_norm
        if scen_key == "transition_defense":
            return "transition", 1.0, w_norm
        return "set_piece", 1.0, w_norm

    act_att_b: Optional[Dict[str, Dict[str, int]]] = None
    act_def_b: Optional[Dict[str, Dict[str, int]]] = None
    act_stops_tot: Optional[float] = None
    act_blocks_tot: Optional[float] = None
    if match_id is not None and mode == "review":
        m_shots_o = store.matches.get_match_shots(int(match_id))
        act_att_b = _count_shot_outcomes(m_shots_o, our_team_id, is_our=True)
        act_def_b = _count_shot_outcomes(m_shots_o, our_team_id, is_our=False)
        df_mp_def = store.players.get_match_players(int(match_id), team_id=our_team_id, only_played=True)
        if not df_mp_def.empty:
            act_stops_tot = float(
                df_mp_def["tackles_won"].clip(lower=0).sum()
                + df_mp_def["interceptions"].clip(lower=0).sum()
                + df_mp_def["recoveries"].clip(lower=0).sum()
            )
            act_blocks_tot = float(df_mp_def["blocks"].clip(lower=0).sum())
        else:
            act_stops_tot, act_blocks_tot = 0.0, 0.0

    att_outcome_rows: List[Dict[str, Any]] = []
    for p in att_patterns:
        b_key, split_f = _att_bucket_and_split(p.scenario_key)
        if sample_n > 0:
            exp_sh = (hist_att_b[b_key]["shots"] / denom_n) * split_f * combined_att_mod
            exp_sot = (hist_att_b[b_key]["sot"] / denom_n) * split_f * combined_att_mod
            exp_g = (hist_att_b[b_key]["goals"] / denom_n) * split_f * combined_att_mod
            # Blend historical goals with expected xG so 0-goal small buckets remain realistic
            exp_g = 0.55 * (p.net_ev.expected_gain if p.net_ev is not None else exp_g) + 0.45 * exp_g
        else:
            exp_sh = 13.0 * p.frequency_share * combined_att_mod
            exp_sot = 4.6 * p.frequency_share * combined_att_mod
            exp_g = (p.net_ev.expected_gain if p.net_ev is not None else 1.25 * p.frequency_share)
        row_o: Dict[str, Any] = {
            "pattern_id": p.pattern_id,
            "scenario_key": p.scenario_key,
            "sample_n": p.sample_n,
            "measurement_mode": MeasurementMode.DIRECT.value if (p.scenario_key == "set_piece_np" and sample_n > 0) else MeasurementMode.PROXY.value,
            "exp_shots": round(max(0.0, exp_sh), 2),
            "exp_shots_on_target": round(max(0.0, min(exp_sot, exp_sh)), 2),
            "exp_goals": round(max(0.0, exp_g), 2),
        }
        if act_att_b is not None:
            a_sh = round(float(act_att_b[b_key]["shots"]) * split_f, 2)
            a_sot = round(float(act_att_b[b_key]["sot"]) * split_f, 2)
            a_g = round(float(act_att_b[b_key]["goals"]) * split_f, 2)
            row_o.update(
                {
                    "act_shots": a_sh,
                    "act_shots_on_target": a_sot,
                    "act_goals": a_g,
                    "delta_shots": round(a_sh - row_o["exp_shots"], 2),
                    "delta_shots_on_target": round(a_sot - row_o["exp_shots_on_target"], 2),
                    "delta_goals": round(a_g - row_o["exp_goals"], 2),
                }
            )
        att_outcome_rows.append(row_o)

    def_outcome_rows: List[Dict[str, Any]] = []
    for p in def_patterns:
        b_key, b_split, w_norm = _def_bucket_and_split(p.scenario_key, p.frequency_share)
        exp_stops = hist_stops_pm * w_norm
        exp_blk = hist_blocks_pm * w_norm
        if sample_n > 0:
            exp_cont = (hist_def_b[b_key]["contested_off"] / denom_n) * b_split
        else:
            exp_cont = 6.5 * w_norm
        row_d: Dict[str, Any] = {
            "pattern_id": p.pattern_id,
            "scenario_key": p.scenario_key,
            "sample_n": p.sample_n,
            "measurement_mode": MeasurementMode.PROXY.value,
            "exp_attacks_stopped": round(max(0.0, exp_stops), 2),
            "exp_shots_blocked": round(max(0.0, exp_blk), 2),
            "exp_shots_contested": round(max(0.0, exp_cont), 2),
        }
        if act_def_b is not None and act_stops_tot is not None and act_blocks_tot is not None:
            a_stops = round(act_stops_tot * w_norm, 2)
            a_blk = round(act_blocks_tot * w_norm, 2)
            a_cont = round(float(act_def_b[b_key]["contested_off"]) * b_split, 2)
            row_d.update(
                {
                    "act_attacks_stopped": a_stops,
                    "act_shots_blocked": a_blk,
                    "act_shots_contested": a_cont,
                    "delta_attacks_stopped": round(a_stops - row_d["exp_attacks_stopped"], 2),
                    "delta_shots_blocked": round(a_blk - row_d["exp_shots_blocked"], 2),
                    "delta_shots_contested": round(a_cont - row_d["exp_shots_contested"], 2),
                }
            )
        def_outcome_rows.append(row_d)

    pattern_outcomes: Dict[str, Any] = {
        "attack": att_outcome_rows,
        "defense": def_outcome_rows,
        "totals": {
            "exp_attack_shots": round(sum(r["exp_shots"] for r in att_outcome_rows), 2),
            "exp_attack_sot": round(sum(r["exp_shots_on_target"] for r in att_outcome_rows), 2),
            "exp_attack_goals": round(sum(r["exp_goals"] for r in att_outcome_rows), 2),
            "exp_def_attacks_stopped": round(sum(r["exp_attacks_stopped"] for r in def_outcome_rows), 2),
            "exp_def_shots_blocked": round(sum(r["exp_shots_blocked"] for r in def_outcome_rows), 2),
            "exp_def_shots_contested": round(sum(r["exp_shots_contested"] for r in def_outcome_rows), 2),
            "act_attack_shots": round(sum(r.get("act_shots", 0.0) for r in att_outcome_rows), 2) if act_att_b is not None else None,
            "act_attack_sot": round(sum(r.get("act_shots_on_target", 0.0) for r in att_outcome_rows), 2) if act_att_b is not None else None,
            "act_attack_goals": round(sum(r.get("act_goals", 0.0) for r in att_outcome_rows), 2) if act_att_b is not None else None,
            "act_def_attacks_stopped": round(act_stops_tot, 2) if act_stops_tot is not None else None,
            "act_def_shots_blocked": round(act_blocks_tot, 2) if act_blocks_tot is not None else None,
            "act_def_shots_contested": round(sum(r.get("act_shots_contested", 0.0) for r in def_outcome_rows), 2) if act_def_b is not None else None,
        },
    }

    return {
        "available": True,
        "protocol_version": TACTICAL_PATTERN_PROTOCOL_VERSION,
        "mode": mode,
        "sample_n": sample_n,
        "confidence_tier": confidence_label_from_n(sample_n),
        "context_slice": ctx_slice.to_dict(),
        "attack_patterns": [p.to_dict() for p in att_patterns],
        "defense_patterns": [p.to_dict() for p in def_patterns],
        "pattern_outcomes": pattern_outcomes,
        "net_ev_summary": {
            "attack_net_ev": round(att_net_total, 4),
            "defense_net_ev": round(def_net_total, 4),
            "overall_net_ev": round(overall_net_ev, 4),
            "key_levers": key_levers,
            "measurement_mode": MeasurementMode.PROXY.value,
        },
        "spatial_grid_5x4": spatial_hist,
        "spatial_grid_5x4_actual": spatial_actual,
        "timeline_series": timeline_series,
        "dual_track_audits": [a.to_dict() for a in dual_track_audits],
        "dual_track_summary": dual_track_summary,
        "data_transparency": {
            "direct_fields": ["fact_shot_events", "fact_match_timeline_events", "fact_player_match(pos_x,pos_y,tackles_won,interceptions,recoveries,blocks)", "proxy_ppda", "half_pitch_tilt"],
            "proxy_fields": ["pattern_shares", "pattern_defense_allocation", "channel_flows", "timeline_momentum_proxy", "net_ev"],
            "unavailable_fields": ["line_breaking_passes", "box_entry_5s_rate", "second_ball_recovery_rate", "forced_long_ball_rate", "counter_speed_mps"],
        },
    }
