from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.common.math_utils import clamp

# 6-tier tactical role priors (strictly non-penalty xG & xA per 90m)
TACTICAL_ROLE_PRIORS: Dict[str, Dict[str, float]] = {
    "GK": {"xg_p90": 0.00, "xa_p90": 0.00, "chances_p90": 0.05, "rating": 6.95, "xgot_minus_xg": 0.0},
    "CB": {"xg_p90": 0.06, "xa_p90": 0.03, "chances_p90": 0.30, "rating": 6.85, "xgot_minus_xg": 0.0},
    "WB_FB": {"xg_p90": 0.09, "xa_p90": 0.14, "chances_p90": 1.15, "rating": 6.88, "xgot_minus_xg": 0.0},
    "CM_DM": {"xg_p90": 0.10, "xa_p90": 0.13, "chances_p90": 1.25, "rating": 6.90, "xgot_minus_xg": 0.0},
    "AM_W": {"xg_p90": 0.25, "xa_p90": 0.22, "chances_p90": 1.95, "rating": 6.95, "xgot_minus_xg": 0.0},
    "ST": {"xg_p90": 0.42, "xa_p90": 0.12, "chances_p90": 1.15, "rating": 6.92, "xgot_minus_xg": 0.0},
}


def resolve_budget_role(tactical_role: Optional[str], position_line: Optional[str]) -> str:
    tr = str(tactical_role or "").strip()
    if tr in TACTICAL_ROLE_PRIORS:
        return tr
    ln = str(position_line or "MID").strip().upper()
    return {"GK": "GK", "DEF": "CB", "MID": "CM_DM", "FWD": "ST"}.get(ln, "CM_DM")


def compute_player_eb_rates_and_consistency(
    player_matches_df: Optional[pd.DataFrame],
    penalty_xg_map: Optional[Mapping[Tuple[int, int], float]] = None,
    tactical_role: Optional[str] = None,
    position_line: Optional[str] = None,
    k_mins: float = 360.0,
    cap_xg_per_match: float = 1.00,
    cap_xa_per_match: float = 0.75,
    fallback_xg_p90: Optional[float] = None,
    fallback_xa_p90: Optional[float] = None,
    fallback_chances_p90: Optional[float] = None,
    fallback_rating: Optional[float] = None,
    fallback_mins: float = 0.0,
) -> Dict[str, Any]:
    """
    Pure numeric Empirical-Bayes shrinkage + fixed-cap Winsorization + attacking consistency kernel.
    Zero SQL, zero UI prose, strictly non-penalty npxG with graceful fallback when shotmap is empty.
    """
    role = resolve_budget_role(tactical_role, position_line)
    pri = TACTICAL_ROLE_PRIORS[role]
    pen_map = penalty_xg_map or {}

    if player_matches_df is None or player_matches_df.empty:
        m_fb = max(float(fallback_mins or 0.0), 0.0)
        xg_r = float(fallback_xg_p90) if fallback_xg_p90 is not None else pri["xg_p90"]
        xa_r = float(fallback_xa_p90) if fallback_xa_p90 is not None else pri["xa_p90"]
        ch_r = float(fallback_chances_p90) if fallback_chances_p90 is not None else pri["chances_p90"]
        rt_r = float(fallback_rating) if (fallback_rating is not None and fallback_rating > 0.1) else pri["rating"]
        eb_xg = (m_fb * xg_r + k_mins * pri["xg_p90"]) / (m_fb + k_mins)
        eb_xa = (m_fb * xa_r + k_mins * pri["xa_p90"]) / (m_fb + k_mins)
        eb_ch = (m_fb * ch_r + k_mins * pri["chances_p90"]) / (m_fb + k_mins)
        eb_rt = (m_fb * rt_r + 270.0 * pri["rating"]) / (m_fb + 270.0)
        return {
            "tactical_role": role,
            "total_mins": round(m_fb, 1),
            "raw_npxg_p90": round(xg_r, 4),
            "raw_xa_p90": round(xa_r, 4),
            "eb_npxg_p90": round(max(0.0, eb_xg), 4),
            "eb_xa_p90": round(max(0.0, eb_xa), 4),
            "eb_chances_p90": round(max(0.0, eb_ch), 4),
            "eb_rating": round(eb_rt, 2),
            "total_npxg": 0.0,
            "total_xa": 0.0,
            "total_goals": 0,
            "total_assists": 0,
            "n_apps_30m": 0,
            "hit_rate": 0.50,
            "top3_xg_share": 0.0,
            "low_xg_match_rate": 0.0,
            "high_concentration_volatility": False,
            "consistency_score": 0.55,
        }

    played = player_matches_df[player_matches_df["minutes_played"].astype(float) > 0].copy()
    if played.empty:
        return compute_player_eb_rates_and_consistency(
            None,
            penalty_xg_map=pen_map,
            tactical_role=role,
            position_line=position_line,
            k_mins=k_mins,
            fallback_xg_p90=fallback_xg_p90,
            fallback_xa_p90=fallback_xa_p90,
            fallback_chances_p90=fallback_chances_p90,
            fallback_rating=fallback_rating,
            fallback_mins=fallback_mins,
        )

    tot_mins = float(played["minutes_played"].astype(float).sum())
    p90 = max(tot_mins / 90.0, 1e-6)

    match_npxgs: List[float] = []
    match_xas: List[float] = []
    match_win_npxgs: List[float] = []
    match_win_xas: List[float] = []
    n_apps_30m = 0
    hit_count_30m = 0
    low_xg_30m = 0
    valid_ratings: List[float] = []

    for _, r in played.iterrows():
        mid = int(r.get("match_id") or 0)
        pid = int(r.get("player_id") or 0)
        mins_m = float(r.get("minutes_played") or 0.0)
        raw_xg_m = max(0.0, float(r.get("xg") or 0.0))
        pen_xg_m = max(0.0, float(pen_map.get((mid, pid), 0.0)))
        npxg_m = max(0.0, raw_xg_m - pen_xg_m)
        xa_m = max(0.0, float(r.get("xa") or 0.0))
        rt_m = float(r.get("rating") or 0.0)

        match_npxgs.append(npxg_m)
        match_xas.append(xa_m)
        match_win_npxgs.append(min(npxg_m, cap_xg_per_match))
        match_win_xas.append(min(xa_m, cap_xa_per_match))

        if rt_m > 0.1:
            valid_ratings.append(rt_m)

        if mins_m >= 30.0:
            n_apps_30m += 1
            eff_rate_p90 = (npxg_m + xa_m) / (mins_m / 90.0)
            if eff_rate_p90 >= 0.25 or rt_m >= 7.0:
                hit_count_30m += 1
            if npxg_m < 0.15:
                low_xg_30m += 1

    tot_npxg = float(sum(match_npxgs))
    tot_xa = float(sum(match_xas))
    tot_chances = float(played["chances_created"].astype(float).sum()) if "chances_created" in played.columns else 0.0
    tot_goals = int(played["goals"].astype(float).sum()) if "goals" in played.columns else 0
    tot_assists = int(played["assists"].astype(float).sum()) if "assists" in played.columns else 0

    raw_npxg_p90 = tot_npxg / p90
    raw_xa_p90 = tot_xa / p90
    win_npxg_p90 = float(sum(match_win_npxgs)) / p90
    win_xa_p90 = float(sum(match_win_xas)) / p90
    raw_ch_p90 = tot_chances / p90

    # 60% Winsorized + 40% Raw blend curbs blowout stat-padding without crushing elite strikers
    robust_npxg_p90 = 0.60 * win_npxg_p90 + 0.40 * raw_npxg_p90
    robust_xa_p90 = 0.60 * win_xa_p90 + 0.40 * raw_xa_p90

    # Empirical-Bayes shrinkage toward 6-tier tactical role prior (k_mins = 360m = 4 full matches)
    eb_npxg_p90 = (tot_mins * robust_npxg_p90 + k_mins * pri["xg_p90"]) / (tot_mins + k_mins)
    eb_xa_p90 = (tot_mins * robust_xa_p90 + k_mins * pri["xa_p90"]) / (tot_mins + k_mins)
    eb_ch_p90 = (tot_mins * raw_ch_p90 + k_mins * pri["chances_p90"]) / (tot_mins + k_mins)

    if valid_ratings:
        avg_r = float(sum(valid_ratings)) / len(valid_ratings)
        eb_rating = (len(valid_ratings) * avg_r + 3.0 * pri["rating"]) / (len(valid_ratings) + 3.0)
    else:
        eb_rating = pri["rating"]

    # Beta(2, 2)-smoothed hit rate (minutes-adjusted effective output rate)
    hit_rate = (hit_count_30m + 2.0) / (n_apps_30m + 4.0)

    # Concentration & volatility guard (strictly gated on n_apps_30m >= 6)
    sorted_npxgs = sorted(match_npxgs, reverse=True)
    top3_share = (sum(sorted_npxgs[:3]) / tot_npxg) if (n_apps_30m >= 6 and tot_npxg > 0.5) else 0.0
    low_xg_rate = (low_xg_30m / n_apps_30m) if n_apps_30m > 0 else 0.0
    high_vol = bool(n_apps_30m >= 6 and top3_share >= 0.55 and low_xg_rate >= 0.45)

    conc_stability = clamp(1.0 - max(0.0, top3_share - 0.35), 0.25, 1.0) if n_apps_30m >= 6 else 0.75
    floor_stability = clamp(1.0 - low_xg_rate, 0.20, 1.0) if n_apps_30m >= 4 else 0.65
    consistency = 0.60 * hit_rate + 0.25 * conc_stability + 0.15 * floor_stability
    if high_vol:
        consistency *= 0.85
    consistency = clamp(consistency, 0.15, 0.98)

    return {
        "tactical_role": role,
        "total_mins": round(tot_mins, 1),
        "raw_npxg_p90": round(raw_npxg_p90, 4),
        "raw_xa_p90": round(raw_xa_p90, 4),
        "eb_npxg_p90": round(max(0.0, eb_npxg_p90), 4),
        "eb_xa_p90": round(max(0.0, eb_xa_p90), 4),
        "eb_chances_p90": round(max(0.0, eb_ch_p90), 4),
        "eb_rating": round(eb_rating, 2),
        "total_npxg": round(tot_npxg, 2),
        "total_xa": round(tot_xa, 2),
        "total_goals": tot_goals,
        "total_assists": tot_assists,
        "n_apps_30m": n_apps_30m,
        "hit_rate": round(hit_rate, 3),
        "top3_xg_share": round(top3_share, 3),
        "low_xg_match_rate": round(low_xg_rate, 3),
        "high_concentration_volatility": high_vol,
        "consistency_score": round(consistency, 3),
    }


def estimate_causal_xa_to_npxg_ratio(
    team_players_df: Optional[pd.DataFrame],
    penalty_xg_map: Optional[Mapping[Tuple[int, int], float]] = None,
    prior_ratio: float = 0.72,
    prior_xg: float = 10.0,
) -> float:
    """Empirical-Bayes causal team xA/npxG ratio shrunk toward 0.72 (bounded to [0.55, 0.90])."""
    if team_players_df is None or team_players_df.empty:
        return round(prior_ratio, 3)
    pen_map = penalty_xg_map or {}
    tot_npxg = 0.0
    tot_xa = 0.0
    for _, r in team_players_df.iterrows():
        mid = int(r.get("match_id") or 0)
        pid = int(r.get("player_id") or 0)
        xg = max(0.0, float(r.get("xg") or 0.0))
        pen = max(0.0, float(pen_map.get((mid, pid), 0.0)))
        tot_npxg += max(0.0, xg - pen)
        tot_xa += max(0.0, float(r.get("xa") or 0.0))
    ratio = (tot_xa + prior_xg * prior_ratio) / max(tot_npxg + prior_xg, 1e-6)
    return round(clamp(ratio, 0.55, 0.90), 3)


def allocate_990m_five_sub_minutes(
    starters: Sequence[Dict[str, Any]],
    bench: Sequence[Dict[str, Any]],
    max_subs: int = 5,
) -> Tuple[List[int], List[int]]:
    """
    IFAB <= 5-substitution 990-minute exact physical conservation allocator.
    Returns `(starter_mins, bench_mins)` with:
      - GK starter strictly 90m; unused bench GKs strictly 0m.
      - At most `min(max_subs, 5)` outfield subs receive positive minutes, paired 1-to-1
        with subbed-off outfield starters so `starter_m + sub_m == 90`.
      - Exact identity `sum(starter_mins) + sum(bench_mins) == 90 * len(starters)` (990m for 11 starters).
    """
    n_st = len(starters)
    n_bn = len(bench)
    st_mins = [90] * n_st
    bn_mins = [0] * n_bn

    if n_st == 0 or n_bn == 0:
        return st_mins, bn_mins

    def _is_gk(p: Dict[str, Any]) -> bool:
        return (
            str(p.get("tactical_role") or p.get("ml_tactical_role") or "").upper() == "GK"
            or str(p.get("position_line") or p.get("line") or "").upper() == "GK"
            or str(p.get("slot_code") or "").upper() == "GK"
        )

    outfield_st_indices = [i for i, p in enumerate(starters) if not _is_gk(p)]
    outfield_bn_indices = [i for i, p in enumerate(bench) if not _is_gk(p)]
    k_sub = min(int(max_subs), 5, len(outfield_st_indices), len(outfield_bn_indices))
    if k_sub <= 0:
        return st_mins, bn_mins

    # Score outfield starters by sub-off likelihood (RL governance -> fatigue tier -> high-drain role -> ATL/age -> low p_start)
    def _sub_off_priority(idx: int) -> Tuple[float, int]:
        p = starters[idx]
        role = resolve_budget_role(p.get("ml_tactical_role") or p.get("tactical_role"), p.get("line") or p.get("position_line"))
        risk = str(p.get("ml_risk_tier") or p.get("risk_tier") or "GREEN_READY")
        quad = str(p.get("ml_quadrant") or p.get("quadrant") or "Q1_FRESH_STRONG")
        rl_act = str(p.get("rl_recommended_action") or p.get("rl_recommended_action_base") or "")
        prot_rank = p.get("ifab_protection_rank")
        atl = float(p.get("atl_eq") or 0.0)
        age = float(p.get("age") or 26.0)
        p_st = float(p.get("p_start") if p.get("p_start") is not None else 0.85)
        score = 0.0
        if prot_rank is not None and int(prot_rank) <= 3:
            score += 36.0 - 4.0 * float(int(prot_rank) - 1)
        if rl_act in ("A0_REST", "A1_BENCH_SUB"):
            score += 28.0
        elif rl_act == "A2_STARTER_TACTICAL_CAP":
            score += 22.0
        if risk == "RED_HIGH_RISK" or quad == "Q3_FATIGUE_COLLAPSE":
            score += 42.0
        elif quad == "Q2_OVERLOAD_RISK":
            score += 30.0
        elif quad == "Q4_NON_LOAD_DECLINE":
            score += 24.0
        if role in ("AM_W", "ST"):
            score += 14.0
        elif role == "WB_FB":
            score += 12.0
        elif role == "CM_DM":
            score += 7.0
        elif role == "CB":
            score -= 8.0
        score += clamp(atl / 15.0, 0.0, 12.0)
        score += clamp((age - 28.0) * 1.6, 0.0, 12.0)
        score += (1.0 - p_st) * 10.0
        return (score, -idx)

    subbed_st_indices = sorted(outfield_st_indices, key=_sub_off_priority, reverse=True)[:k_sub]

    # Rank outfield bench impact subs (prioritize rotated-out starters, seniority, eb_rating & role impact)
    def _bench_impact_priority(idx: int) -> Tuple[float, int]:
        b = bench[idx]
        role = resolve_budget_role(b.get("ml_tactical_role") or b.get("tactical_role"), b.get("line") or b.get("position_line"))
        is_rot = 1.0 if bool(b.get("is_strategic_rotated_starter")) else 0.0
        eb_rt = float(b.get("eb_rating") or 0.0)
        raw_rt = float(b.get("rating_avg") or b.get("rating_avg_15m") or 0.0)
        rt = eb_rt if eb_rt > 0.1 else (raw_rt if raw_rt > 0.1 else 6.65)
        w_mins = float(b.get("window_mins") or b.get("minutes_played") or 0.0)
        seniority = clamp(w_mins / 450.0, 0.0, 1.0)
        rec = float(b.get("recent_start_affinity") or 0.0)
        role_boost = {"ST": 5.0, "AM_W": 5.0, "CM_DM": 3.2, "WB_FB": 2.8, "CB": 0.4}.get(role, 2.0)
        return (is_rot * 18.0 + role_boost + (rt - 6.5) * 6.0 + rec * 5.0 + seniority * 4.5, -idx)

    # Role compatibility matrix for realistic 1-to-1 substitution pairing
    _SUB_ROLE_COMPAT: Dict[Tuple[str, str], float] = {
        ("ST", "ST"): 10.0, ("ST", "AM_W"): 7.0, ("AM_W", "AM_W"): 10.0, ("AM_W", "ST"): 7.0,
        ("AM_W", "WB_FB"): 5.0, ("AM_W", "CM_DM"): 4.5, ("WB_FB", "WB_FB"): 10.0, ("WB_FB", "AM_W"): 5.5,
        ("WB_FB", "CM_DM"): 4.0, ("WB_FB", "CB"): 3.0, ("CM_DM", "CM_DM"): 10.0, ("CM_DM", "AM_W"): 5.5,
        ("CM_DM", "WB_FB"): 4.0, ("CM_DM", "CB"): 2.5, ("CB", "CB"): 10.0, ("CB", "WB_FB"): 4.5,
    }

    # Select up to k_sub bench subs matched to compatible subbed-off starters (never sub a CB onto RAM/ST!)
    chosen_pairs: List[Tuple[int, int]] = []
    remaining_bn = list(outfield_bn_indices)
    for s_idx in subbed_st_indices:
        if not remaining_bn:
            break
        s_p = starters[s_idx]
        s_role = resolve_budget_role(s_p.get("ml_tactical_role") or s_p.get("tactical_role"), s_p.get("line") or s_p.get("position_line"))
        s_rep_name = str(s_p.get("replacement_player_name") or "").strip().lower()

        def _pair_score(b_idx: int) -> Tuple[float, int]:
            b = bench[b_idx]
            b_role = resolve_budget_role(b.get("ml_tactical_role") or b.get("tactical_role"), b.get("line") or b.get("position_line"))
            compat = _SUB_ROLE_COMPAT.get((s_role, b_role), -12.0 if (b_role == "CB" and s_role in ("ST", "AM_W")) else 0.5)
            # Honor Pass-1 designated positional backup when available
            rep_bonus = 16.0 if (s_rep_name and str(b.get("player_name") or "").strip().lower() == s_rep_name) else 0.0
            base_prio = _bench_impact_priority(b_idx)[0]
            return (compat * 2.2 + rep_bonus + base_prio, -b_idx)

        best_b = max(remaining_bn, key=_pair_score)
        remaining_bn.remove(best_b)
        chosen_pairs.append((s_idx, best_b))

    # Assign realistic sub-off minutes (60..82m) and exact 1-to-1 complementary bench minutes
    for rank_i, (s_idx, b_idx) in enumerate(chosen_pairs):
        p = starters[s_idx]
        role = resolve_budget_role(p.get("ml_tactical_role") or p.get("tactical_role"), p.get("line") or p.get("position_line"))
        risk = str(p.get("ml_risk_tier") or p.get("risk_tier") or "GREEN_READY")
        quad = str(p.get("ml_quadrant") or p.get("quadrant") or "Q1_FRESH_STRONG")
        rl_act = str(p.get("rl_recommended_action") or p.get("rl_recommended_action_base") or "")
        if risk == "RED_HIGH_RISK" or quad == "Q3_FATIGUE_COLLAPSE" or rl_act in ("A0_REST", "A1_BENCH_SUB"):
            s_min = 60
        elif quad in ("Q2_OVERLOAD_RISK", "Q4_NON_LOAD_DECLINE") or rl_act == "A2_STARTER_TACTICAL_CAP":
            s_min = 63
        elif rank_i == 0:
            s_min = 66 if role in ("WB_FB", "AM_W", "ST") else 70
        elif rank_i == 1:
            s_min = 70
        elif rank_i == 2:
            s_min = 74
        elif rank_i == 3:
            s_min = 78
        else:
            s_min = 82
        st_mins[s_idx] = s_min
        bn_mins[b_idx] = 90 - s_min

    return st_mins, bn_mins


def _hamilton_apportion(
    weights: Sequence[float],
    target_total: float,
    decimals: int = 2,
) -> List[float]:
    """Largest-Remainder (Hamilton) exact rounding apportionment to `decimals` places."""
    n = len(weights)
    if n == 0 or target_total <= 0.0:
        return [0.0] * n
    w_sum = sum(max(0.0, float(w)) for w in weights)
    if w_sum <= 1e-9:
        return [0.0] * n
    scale = 10 ** decimals
    target_units = int(round(max(0.0, float(target_total)) * scale))
    exact = [target_units * (max(0.0, float(w)) / w_sum) for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    rem = target_units - sum(floors)
    order = sorted(range(n), key=lambda i: (exact[i] - floors[i], exact[i]), reverse=True)
    for k in range(max(0, rem)):
        floors[order[k % n]] += 1
    return [round(u / scale, decimals) for u in floors]


def conserve_team_xg_xa_budget(
    players: Sequence[Dict[str, Any]],
    target_npxg: float,
    target_xa: float,
    scale_mins: float = 1.0,
    xg_key: str = "exp_xg",
    xa_key: str = "exp_xa",
    mins_key: str = "expected_mins",
) -> Tuple[List[float], List[float]]:
    """
    Hamilton largest-remainder conservation of team npxG and xA across all active outfield players.
    Guarantees |SUM(exp_xg) - round(target_npxg * scale_mins, 2)| <= 0.01 (zero inflation, zero div-by-zero).
    """
    n = len(players)
    if n == 0:
        return [], []

    eff_xg_target = max(0.0, float(target_npxg) * max(0.0, float(scale_mins)))
    eff_xa_target = max(0.0, float(target_xa) * max(0.0, float(scale_mins)))

    active_idx: List[int] = []
    xg_weights: List[float] = []
    xa_weights: List[float] = []
    prior_xg_weights: List[float] = []
    prior_xa_weights: List[float] = []

    for i, p in enumerate(players):
        role = resolve_budget_role(p.get("ml_tactical_role") or p.get("tactical_role"), p.get("line") or p.get("position_line"))
        mins = float(p.get(mins_key) or 0.0)
        if role == "GK" or mins <= 0.0:
            continue
        active_idx.append(i)
        xg_weights.append(max(0.0, float(p.get(xg_key) or 0.0)))
        xa_weights.append(max(0.0, float(p.get(xa_key) or 0.0)))
        pri = TACTICAL_ROLE_PRIORS[role]
        prior_xg_weights.append(max(pri["xg_p90"], 0.02) * (mins / 90.0))
        prior_xa_weights.append(max(pri["xa_p90"], 0.02) * (mins / 90.0))

    out_xg = [0.0] * n
    out_xa = [0.0] * n
    if not active_idx:
        return out_xg, out_xa

    use_xg_w = xg_weights if sum(xg_weights) > 0.05 else prior_xg_weights
    use_xa_w = xa_weights if sum(xa_weights) > 0.05 else prior_xa_weights

    alloc_xg = _hamilton_apportion(use_xg_w, eff_xg_target, decimals=2)
    alloc_xa = _hamilton_apportion(use_xa_w, eff_xa_target, decimals=2)

    for idx, vx, va in zip(active_idx, alloc_xg, alloc_xa):
        out_xg[idx] = vx
        out_xa[idx] = va
    return out_xg, out_xa
