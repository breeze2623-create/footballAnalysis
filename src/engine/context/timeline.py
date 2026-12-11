from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _to_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return int(round(float(val)))
    except Exception:
        return default


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return float(val)
    except Exception:
        return default


def _as_event_dicts(timeline_events: Any) -> List[Dict[str, Any]]:
    if timeline_events is None:
        return []
    if hasattr(timeline_events, "to_dict"):
        if len(timeline_events) == 0:
            return []
        return list(timeline_events.to_dict("records"))
    if isinstance(timeline_events, (list, tuple)):
        return [dict(e) for e in timeline_events if isinstance(e, Mapping)]
    return []


def _period_bounds(period: int, events: Sequence[Dict[str, Any]], total_mins: int) -> Tuple[float, float]:
    """Return (start_min, end_min) for a specific match period including its observed stoppage."""
    if period == 1:
        base_start, base_end = 0.0, 45.0
    elif period == 2:
        base_start, base_end = 45.0, 90.0
    elif period == 3:
        base_start, base_end = 90.0, 105.0
    else:
        base_start, base_end = 105.0, float(max(total_mins, 120))

    max_ov = 0
    for ev in events:
        if _to_int(ev.get("period"), 1) == period:
            ov = _to_int(ev.get("overload_minute"), 0)
            if ov > max_ov:
                max_ov = ov
    return base_start, base_end + float(max_ov)


def _leverage_weight_for_gd(gd: int) -> float:
    """Asymmetric leverage weight: close games=1.0, 2-goal=0.65, 3+ goal garbage time=0.30."""
    agd = abs(int(gd))
    if agd <= 1:
        return 1.0
    if agd == 2:
        return 0.65
    return 0.30


def _build_period_segments(
    events: Sequence[Dict[str, Any]],
    is_home: bool,
    total_mins: int = 90,
    exclude_player_goal_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Build piecewise-constant state segments strictly separated by period
    (period 1: [0, 45+add1], period 2: [45, 90+add2], ET1/ET2 when total_mins > 90).
    H1 stoppage time (e.g. 45+7) never bleeds into H2 minute 46.
    Supports Leave-Player-Goal-Out (exclude_player_goal_id) to remove own-goal endogeneity.
    """
    n_periods = 4 if int(total_mins) > 90 else 2
    sorted_evs = sorted(
        events,
        key=lambda e: (
            _to_int(e.get("period"), 1),
            _to_int(e.get("minute"), 0),
            _to_int(e.get("overload_minute"), 0),
            _to_int(e.get("event_seq"), 0),
        ),
    )

    # Pre-collect goal and red-card transitions per period
    cur_h = 0
    cur_a = 0
    red_for = 0
    red_ag = 0
    excl_pid = int(exclude_player_goal_id) if exclude_player_goal_id is not None and int(exclude_player_goal_id) > 0 else None

    by_period: Dict[int, List[Dict[str, Any]]] = {p: [] for p in range(1, n_periods + 1)}
    for ev in sorted_evs:
        p = min(max(_to_int(ev.get("period"), 1), 1), n_periods)
        by_period[p].append(ev)

    segments: List[Dict[str, Any]] = []
    for p in range(1, n_periods + 1):
        p_start, p_end = _period_bounds(p, by_period[p], total_mins)
        t_cursor = p_start

        for ev in by_period[p]:
            etype = str(ev.get("event_type") or "").upper()
            if etype not in ("GOAL", "RED_CARD", "YELLOW_RED"):
                continue
            ev_t = _to_float(ev.get("continuous_min"), float(_to_int(ev.get("minute"), 0) + _to_int(ev.get("overload_minute"), 0)))
            ev_t = min(max(ev_t, p_start), p_end)

            if ev_t > t_cursor + 1e-9:
                gd = (cur_h - cur_a) if is_home else (cur_a - cur_h)
                man_diff = red_ag - red_for
                segments.append({
                    "period": p,
                    "t0": t_cursor,
                    "t1": ev_t,
                    "gd": gd,
                    "man_diff": man_diff,
                })
                t_cursor = ev_t

            ev_is_home = bool(ev.get("is_home"))
            if etype == "GOAL":
                ev_pid = _to_int(ev.get("player_id"), 0)
                is_own = bool(ev.get("is_own_goal"))
                # Leave-Player-Goal-Out: skip goals scored by the evaluated player on their own team
                if excl_pid is not None and ev_pid == excl_pid and (ev_is_home == is_home) and not is_own:
                    continue
                if excl_pid is not None:
                    # Recompute score incrementally when excluding a player's goals
                    if ev_is_home:
                        cur_h += 1
                    else:
                        cur_a += 1
                else:
                    hs = ev.get("home_score_after")
                    as_ = ev.get("away_score_after")
                    if hs is not None and as_ is not None:
                        cur_h = _to_int(hs, cur_h)
                        cur_a = _to_int(as_, cur_a)
                    else:
                        if ev_is_home:
                            cur_h += 1
                        else:
                            cur_a += 1
            elif etype in ("RED_CARD", "YELLOW_RED"):
                if ev_is_home == is_home:
                    red_for += 1
                else:
                    red_ag += 1

        if p_end > t_cursor + 1e-9:
            gd = (cur_h - cur_a) if is_home else (cur_a - cur_h)
            man_diff = red_ag - red_for
            segments.append({
                "period": p,
                "t0": t_cursor,
                "t1": p_end,
                "gd": gd,
                "man_diff": man_diff,
            })

    return segments


def _player_period_window(
    period: int,
    p_start: float,
    p_end: float,
    sub_on_min: int,
    sub_off_min: int,
    is_starter: bool,
    total_mins: int,
) -> Optional[Tuple[float, float]]:
    """Map (sub_on_min, sub_off_min) cleanly onto period-specific interval [w0, w1]."""
    s_on = 0 if is_starter else max(int(sub_on_min), 0)
    s_off = max(int(sub_off_min), s_on)

    # Half-time substitution (sub_on_min == 46) maps cleanly to start of period 2 (t = 45.0)
    if period == 1:
        if s_on >= 46:
            return None
        w0 = p_start if is_starter or s_on <= 1 else float(s_on)
        w1 = p_end if s_off >= 45 else min(float(s_off), p_end)
    elif period == 2:
        if s_off <= 45:
            return None
        w0 = p_start if (s_on <= 46) else min(float(s_on), p_end)
        w1 = p_end if s_off >= 90 else min(float(s_off), p_end)
    elif period == 3:
        if total_mins <= 90 or s_off <= 90:
            return None
        w0 = p_start if s_on <= 91 else min(float(s_on), p_end)
        w1 = p_end if s_off >= 105 else min(float(s_off), p_end)
    else:
        if total_mins <= 90 or s_off <= 105:
            return None
        w0 = p_start if s_on <= 106 else min(float(s_on), p_end)
        w1 = p_end if s_off >= total_mins else min(float(s_off), p_end)

    if w1 <= w0 + 1e-9:
        return None
    return w0, w1


def _resolve_entry_gd(
    events: Sequence[Dict[str, Any]],
    is_home: bool,
    is_starter: bool,
    sub_on_min: int,
    player_id: Optional[int],
    segments: Sequence[Dict[str, Any]],
) -> int:
    """
    Resolve strictly exogenous entry goal differential `GD(t_on)`:
      - Starters always enter at 0-0 -> entry_gd = 0.
      - Substitutes read native `home_score_after - away_score_after` from matching SUBSTITUTION event
        (eliminating same-minute event ordering ambiguity), with segment fallback.
    """
    if is_starter or int(sub_on_min) <= 0:
        return 0

    pid = int(player_id) if player_id is not None and int(player_id) > 0 else None
    if pid is not None:
        for ev in events:
            if str(ev.get("event_type") or "").upper() == "SUBSTITUTION":
                if _to_int(ev.get("player_id"), 0) == pid and bool(ev.get("is_home")) == is_home:
                    hs = ev.get("home_score_after")
                    as_ = ev.get("away_score_after")
                    if hs is not None and as_ is not None:
                        h_v, a_v = _to_int(hs, 0), _to_int(as_, 0)
                        return (h_v - a_v) if is_home else (a_v - h_v)

    # Fallback: evaluate segment containing entry timestamp
    target_p = 1 if sub_on_min <= 45 else (2 if sub_on_min <= 90 else (3 if sub_on_min <= 105 else 4))
    target_t = 45.0 if (target_p == 2 and sub_on_min == 46) else float(sub_on_min)
    for seg in segments:
        if seg["period"] == target_p and seg["t0"] - 1e-6 <= target_t <= seg["t1"] + 1e-6:
            return int(seg["gd"])
    return int(segments[-1]["gd"]) if segments else 0


def integrate_player_timeline(
    timeline_events: Any,
    *,
    is_home: bool,
    sub_on_min: int,
    sub_off_min: int,
    minutes_played: int,
    total_mins: int = 90,
    is_starter: bool = True,
    player_id: Optional[int] = None,
    exclude_player_goal_id: Optional[int] = None,
    fallback_goals_for: Optional[int] = None,
    fallback_goals_against: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pure per-period match timeline integrator for a single player appearance.
    Returns normalized on-pitch game-state, phase, manpower shares, exogenous `entry_gd`,
    and asymmetric garbage-time leverage weight.
    """
    events = _as_event_dicts(timeline_events)
    tot = max(int(total_mins or 90), 90)
    mins = max(int(minutes_played or 0), 0)

    if mins <= 0:
        return {
            "w_lead2_plus": 0.0,
            "w_lead1": 0.0,
            "w_draw": 1.0,
            "w_trail1": 0.0,
            "w_trail2_plus": 0.0,
            "w_trail": 0.0,
            "w_early": 0.0,
            "w_mid": 0.0,
            "w_late": 0.0,
            "w_lead1_late": 0.0,
            "w_11v11": 1.0,
            "w_man_up": 0.0,
            "w_man_down": 0.0,
            "entry_gd": 0,
            "entry_min": int(sub_on_min or 0),
            "on_pitch_mins_integrated": 0.0,
            "mean_gd_on": 0.0,
            "leverage_weight": 1.0,
            "timeline_source": "unused",
        }

    # If no timeline events exist (e.g. minimal synthetic fixture), construct neutral fallback
    if not events:
        s_on = 0 if is_starter else max(int(sub_on_min or max(tot - mins, 0)), 0)
        s_off = max(int(sub_off_min or min(s_on + mins, tot)), s_on + mins)
        dur = max(float(s_off - s_on), 1.0)
        early = max(0.0, min(s_off, 30) - max(s_on, 0)) / dur
        mid = max(0.0, min(s_off, 65) - max(s_on, 30)) / dur
        late = max(0.0, s_off - max(s_on, 65)) / dur
        fg_diff = 0
        if fallback_goals_for is not None and fallback_goals_against is not None:
            fg_diff = int(fallback_goals_for) - int(fallback_goals_against)
        entry_gd = 0 if is_starter else fg_diff
        w_l2 = 1.0 if (not is_starter and fg_diff >= 2) else 0.0
        w_l1 = 1.0 if (not is_starter and fg_diff == 1) else 0.0
        w_t1 = 1.0 if (not is_starter and fg_diff == -1) else 0.0
        w_t2 = 1.0 if (not is_starter and fg_diff <= -2) else 0.0
        w_dr = max(0.0, 1.0 - (w_l2 + w_l1 + w_t1 + w_t2))
        return {
            "w_lead2_plus": round(w_l2, 4),
            "w_lead1": round(w_l1, 4),
            "w_draw": round(w_dr, 4),
            "w_trail1": round(w_t1, 4),
            "w_trail2_plus": round(w_t2, 4),
            "w_trail": round(w_t1 + w_t2, 4),
            "w_early": round(early, 4),
            "w_mid": round(mid, 4),
            "w_late": round(late, 4),
            "w_lead1_late": round(w_l1 * late, 4),
            "w_11v11": 1.0,
            "w_man_up": 0.0,
            "w_man_down": 0.0,
            "entry_gd": int(entry_gd),
            "entry_min": int(s_on),
            "on_pitch_mins_integrated": round(dur, 2),
            "mean_gd_on": round(float(entry_gd), 3),
            "leverage_weight": round(_leverage_weight_for_gd(entry_gd), 4),
            "timeline_source": "fallback_no_events",
        }

    segments = _build_period_segments(
        events,
        is_home=is_home,
        total_mins=tot,
        exclude_player_goal_id=exclude_player_goal_id,
    )
    # Build full (unexcluded) segments for exact entry_gd lookup if needed
    full_segments = (
        _build_period_segments(events, is_home=is_home, total_mins=tot, exclude_player_goal_id=None)
        if exclude_player_goal_id is not None
        else segments
    )

    s_on = 0 if is_starter else max(int(sub_on_min or 0), 0)
    s_off = int(sub_off_min or 0)
    if s_off <= s_on:
        s_off = min(s_on + mins, tot)

    # Precompute per-period bounds
    n_periods = 4 if tot > 90 else 2
    p_bounds: Dict[int, Tuple[float, float]] = {}
    for p in range(1, n_periods + 1):
        p_evs = [e for e in events if _to_int(e.get("period"), 1) == p]
        p_bounds[p] = _period_bounds(p, p_evs, tot)

    acc_tot = 0.0
    acc_l2 = 0.0
    acc_l1 = 0.0
    acc_dr = 0.0
    acc_t1 = 0.0
    acc_t2 = 0.0
    acc_early = 0.0
    acc_mid = 0.0
    acc_late = 0.0
    acc_l1_late = 0.0
    acc_11 = 0.0
    acc_mu = 0.0
    acc_md = 0.0
    acc_gd = 0.0
    acc_lev = 0.0

    for seg in segments:
        p = int(seg["period"])
        p_start, p_end = p_bounds[p]
        win = _player_period_window(p, p_start, p_end, s_on, s_off, is_starter, tot)
        if win is None:
            continue
        w0, w1 = win
        a = max(float(seg["t0"]), w0)
        b = min(float(seg["t1"]), w1)
        if b <= a + 1e-9:
            continue
        dt = b - a
        gd = int(seg["gd"])
        mdiff = int(seg["man_diff"])

        acc_tot += dt
        acc_gd += gd * dt
        acc_lev += _leverage_weight_for_gd(gd) * dt

        if gd >= 2:
            acc_l2 += dt
        elif gd == 1:
            acc_l1 += dt
        elif gd == 0:
            acc_dr += dt
        elif gd == -1:
            acc_t1 += dt
        else:
            acc_t2 += dt

        if mdiff > 0:
            acc_mu += dt
        elif mdiff < 0:
            acc_md += dt
        else:
            acc_11 += dt

        # Match phase overlap strictly within period (period 1 <= 45+add1: early=[0,30], mid=[30,45+add1]; period 2: mid=[45,65], late=[65,90+add2])
        if p == 1:
            e_ov = max(0.0, min(b, 30.0) - max(a, 0.0))
            m_ov = max(0.0, b - max(a, 30.0))
            l_ov = 0.0
        elif p == 2:
            e_ov = 0.0
            m_ov = max(0.0, min(b, 65.0) - max(a, 45.0))
            l_ov = max(0.0, b - max(a, 65.0))
        else:
            e_ov = 0.0
            m_ov = 0.0
            l_ov = dt

        acc_early += e_ov
        acc_mid += m_ov
        acc_late += l_ov
        if gd == 1 and l_ov > 0.0:
            acc_l1_late += l_ov

    denom = max(acc_tot, 1e-6)
    entry_gd = _resolve_entry_gd(events, is_home, is_starter, s_on, player_id, full_segments)
    return {
        "w_lead2_plus": round(acc_l2 / denom, 4),
        "w_lead1": round(acc_l1 / denom, 4),
        "w_draw": round(acc_dr / denom, 4),
        "w_trail1": round(acc_t1 / denom, 4),
        "w_trail2_plus": round(acc_t2 / denom, 4),
        "w_trail": round((acc_t1 + acc_t2) / denom, 4),
        "w_early": round(acc_early / denom, 4),
        "w_mid": round(acc_mid / denom, 4),
        "w_late": round(acc_late / denom, 4),
        "w_lead1_late": round(acc_l1_late / denom, 4),
        "w_11v11": round(acc_11 / denom, 4),
        "w_man_up": round(acc_mu / denom, 4),
        "w_man_down": round(acc_md / denom, 4),
        "entry_gd": int(entry_gd),
        "entry_min": int(s_on),
        "on_pitch_mins_integrated": round(acc_tot, 2),
        "mean_gd_on": round(acc_gd / denom, 3),
        "leverage_weight": round(acc_lev / denom, 4),
        "timeline_source": "fact_match_timeline_events",
    }


def integrate_team_timeline(
    timeline_events: Any,
    *,
    is_home: bool,
    total_mins: int = 90,
) -> Dict[str, Any]:
    """Full-match team game-state summary (used by tactical drift & team post-match narration)."""
    res = integrate_player_timeline(
        timeline_events,
        is_home=is_home,
        sub_on_min=0,
        sub_off_min=int(total_mins or 90),
        minutes_played=int(total_mins or 90),
        total_mins=int(total_mins or 90),
        is_starter=True,
    )
    tot_on = float(res["on_pitch_mins_integrated"])
    res["lead2_plus_mins"] = round(float(res["w_lead2_plus"]) * tot_on, 1)
    res["lead_any_mins"] = round((float(res["w_lead2_plus"]) + float(res["w_lead1"])) * tot_on, 1)
    res["trail_any_mins"] = round(float(res["w_trail"]) * tot_on, 1)
    return res


def integrate_mc_player_context(
    mc_timeline_15m: Mapping[str, Any],
    *,
    is_starter: bool,
    expected_mins: float,
    sub_on_min_est: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute pre-match expected game-state / phase occupancy weights from
    `compute_mc_timeline_15m(...)` 15-minute bins (zero post-match leakage).
    Also returns per-bin probability weights so callers can evaluate E[exp(beta'W)]
    without Jensen distortion.
    """
    bins = mc_timeline_15m.get("bins") or mc_timeline_15m.get("segments_15m") or []
    exp_m = min(max(float(expected_mins or 0.0), 0.0), 90.0)
    if exp_m <= 0.0 or not bins:
        return {
            "w_lead2_plus": 0.0,
            "w_lead1": 0.0,
            "w_draw": 1.0,
            "w_trail1": 0.0,
            "w_trail2_plus": 0.0,
            "w_trail": 0.0,
            "w_early": 0.3333,
            "w_mid": 0.3889,
            "w_late": 0.2778,
            "w_lead1_late": 0.0,
            "w_11v11": 1.0,
            "w_man_up": 0.0,
            "w_man_down": 0.0,
            "entry_gd": 0.0,
            "entry_min": 0.0 if is_starter else float(sub_on_min_est or max(90.0 - exp_m, 45.0)),
        }

    s_on = 0.0 if is_starter else float(sub_on_min_est if sub_on_min_est is not None else max(90.0 - exp_m, 45.0))
    s_off = min(90.0, s_on + exp_m)
    if s_off <= s_on + 1e-6:
        s_off = min(90.0, s_on + max(exp_m, 1.0))

    # Each bin covers 15 minutes: 0-15, 15-30, 30-45, 45-60, 60-75, 75-90
    tot_w = 0.0
    p_l2 = 0.0
    p_l1 = 0.0
    p_dr = 0.0
    p_t1 = 0.0
    p_t2 = 0.0
    e_m = 0.0
    m_m = 0.0
    l_m = 0.0
    l1_late = 0.0
    entry_gd_exp = 0.0

    for idx, b in enumerate(bins[:6]):
        b0 = float(idx * 15)
        b1 = float((idx + 1) * 15)
        ov = max(0.0, min(s_off, b1) - max(s_on, b0))
        # Derive 5-bucket score distribution from bin's leading/drawing/trailing or exact buckets if present
        if "p_lead2_plus" in b:
            bl2 = float(b["p_lead2_plus"])
            bl1 = float(b["p_lead1"])
            bdr = float(b["p_draw"])
            bt1 = float(b["p_trail1"])
            bt2 = float(b["p_trail2_plus"])
        else:
            p_lead = float(b.get("p_leading", 0.33))
            p_draw = float(b.get("p_drawing", 0.34))
            p_trail = float(b.get("p_trailing", 0.33))
            # Time-progressive split of lead/trail into 1-goal vs 2+ goal share
            prog = min(max((b0 + 7.5) / 90.0, 0.05), 1.0)
            two_plus_share = min(0.15 + 0.35 * prog, 0.50)
            bl2 = p_lead * two_plus_share
            bl1 = p_lead * (1.0 - two_plus_share)
            bdr = p_draw
            bt2 = p_trail * two_plus_share
            bt1 = p_trail * (1.0 - two_plus_share)

        if not is_starter and b0 <= s_on < b1:
            if b.get("entry_gd_mean") is not None:
                entry_gd_exp = float(b["entry_gd_mean"])
            else:
                entry_gd_exp = 2.3 * bl2 + 1.0 * bl1 - 1.0 * bt1 - 2.3 * bt2

        if ov <= 0.0:
            continue
        tot_w += ov
        p_l2 += bl2 * ov
        p_l1 += bl1 * ov
        p_dr += bdr * ov
        p_t1 += bt1 * ov
        p_t2 += bt2 * ov

        a, c = max(s_on, b0), min(s_off, b1)
        ov_e = max(0.0, min(c, 30.0) - max(a, 0.0))
        ov_m = max(0.0, min(c, 65.0) - max(a, 30.0))
        ov_l = max(0.0, c - max(a, 65.0))
        e_m += ov_e
        m_m += ov_m
        l_m += ov_l
        l1_late += bl1 * ov_l

    denom = max(tot_w, 1e-6)
    return {
        "w_lead2_plus": round(p_l2 / denom, 4),
        "w_lead1": round(p_l1 / denom, 4),
        "w_draw": round(p_dr / denom, 4),
        "w_trail1": round(p_t1 / denom, 4),
        "w_trail2_plus": round(p_t2 / denom, 4),
        "w_trail": round((p_t1 + p_t2) / denom, 4),
        "w_early": round(e_m / denom, 4),
        "w_mid": round(m_m / denom, 4),
        "w_late": round(l_m / denom, 4),
        "w_lead1_late": round(l1_late / denom, 4),
        "w_11v11": 1.0,
        "w_man_up": 0.0,
        "w_man_down": 0.0,
        "entry_gd": round(0.0 if is_starter else entry_gd_exp, 3),
        "entry_min": round(s_on, 1),
    }
