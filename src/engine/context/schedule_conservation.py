from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


# Known competition IDs for objective tier weighting (fallback uses name heuristics; never locks leagues)
_UCL_IDS = {42}
_TOP5_LEAGUE_IDS = {47, 53, 54, 55, 87}
_UEL_IDS = {73}
_UECL_IDS = {10216}


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return float(val)
    except Exception:
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return int(round(float(val)))
    except Exception:
        return default


def infer_competition_tier_weight(
    competition_id: int = 0,
    competition_name: str = "",
    is_knockout: bool = False,
) -> float:
    """
    Objective competition tier score in [0.40, 1.00]:
      - Champions League: 0.95 (knockout 1.00)
      - Top-5 domestic leagues: 0.85
      - Europa League: 0.72 (knockout 0.88)
      - Conference League: 0.62 (knockout 0.76)
      - Other domestic leagues: 0.75
      - Domestic cups: 0.55 (late knockout 0.72)
    """
    cid = _to_int(competition_id, 0)
    cname = str(competition_name or "").strip().lower()

    if cid in _UCL_IDS or "champions league" in cname:
        return 1.00 if is_knockout else 0.94
    if cid in _TOP5_LEAGUE_IDS or any(
        tok in cname for tok in ("serie a", "premier league", "laliga", "la liga", "bundesliga", "ligue 1")
    ):
        return 0.85
    if cid in _UEL_IDS or "europa league" in cname:
        return 0.88 if is_knockout else 0.72
    if cid in _UECL_IDS or "conference league" in cname:
        return 0.76 if is_knockout else 0.62
    if any(tok in cname for tok in ("coppa", "cup", "copa", "pokal", "coupe", "taça", "trophy", "super")):
        return 0.72 if is_knockout else 0.55
    return 0.75


def compute_fixture_importance(
    competition_id: int = 0,
    competition_name: str = "",
    opp_strength_pct: float = 0.50,
    is_home: bool = True,
    stakes_score: float = 0.50,
    is_knockout: bool = False,
) -> float:
    """
    Symmetric objective fixture importance weight u in [0.0, 1.0] computed identically
    for current match (u_curr) and next match (u_next).
    """
    tier = infer_competition_tier_weight(competition_id, competition_name, is_knockout=is_knockout)
    opp_s = min(max(float(opp_strength_pct), 0.0), 1.0)
    stakes = min(max(float(stakes_score), 0.0), 1.0)
    away_bump = 0.05 if not bool(is_home) else 0.0
    u = 0.48 * tier + 0.30 * opp_s + 0.17 * stakes + away_bump
    return round(min(max(u, 0.05), 1.0), 4)


def compute_injury_excluded_start_share(
    player_rows: pd.DataFrame,
    unavail_rows: Optional[pd.DataFrame],
    team_id: int,
    *,
    before_utc: Optional[datetime] = None,
    competition_id: Optional[int] = None,
    min_team_matches: int = 3,
) -> Dict[int, float]:
    """
    Pure Stage-0 SSoT calculation of injury-excluded starting share `league_start_share_i`
    (downward-reusable by both ScheduleConservation and Engine 3.5 lineup_projector).

    Denominator excludes matches where the player was officially listed in `fact_player_unavailable`,
    preventing injured regulars from being misclassified as fringe youth players.
    """
    if player_rows is None or player_rows.empty:
        return {}

    df = player_rows.copy()
    if "team_id" in df.columns:
        df = df[df["team_id"] == int(team_id)]
    if df.empty:
        return {}

    if before_utc is not None and "kickoff_utc" in df.columns:
        cut = before_utc.replace(tzinfo=None)
        ko = pd.to_datetime(df["kickoff_utc"]).dt.tz_localize(None)
        df = df[ko < cut]
    if df.empty:
        return {}

    if competition_id is not None and int(competition_id) > 0 and "competition_id" in df.columns:
        comp_sub = df[df["competition_id"].fillna(0).astype(int) == int(competition_id)]
        if comp_sub["match_id"].nunique() >= int(min_team_matches):
            df = comp_sub

    team_mids = set(int(m) for m in df["match_id"].dropna().unique().tolist())
    n_team_matches = len(team_mids)
    if n_team_matches == 0:
        return {}

    unavail_mids_by_pid: Dict[int, set[int]] = {}
    if unavail_rows is not None and not unavail_rows.empty:
        udf = unavail_rows
        if "team_id" in udf.columns:
            udf = udf[udf["team_id"] == int(team_id)]
        for _, r in udf.iterrows():
            mid = _to_int(r.get("match_id"), 0)
            pid = _to_int(r.get("player_id"), 0)
            if pid > 0 and mid in team_mids:
                unavail_mids_by_pid.setdefault(pid, set()).add(mid)

    out: Dict[int, float] = {}
    for pid, grp in df.groupby("player_id"):
        pid_i = int(pid)
        starts = int(grp["is_starter"].fillna(False).astype(bool).sum())
        n_unavail = len(unavail_mids_by_pid.get(pid_i, set()))
        avail_denom = max(n_team_matches - n_unavail, 1)
        out[pid_i] = round(min(max(starts / float(avail_denom), 0.0), 1.0), 4)
    return out


def rebuild_causal_standings_and_strength(
    matches_df: pd.DataFrame,
    before_utc: datetime,
    *,
    competition_id: Optional[int] = None,
    bayesian_k: float = 5.0,
    prior_npxg: float = 1.32,
    prior_npxga: float = 1.32,
    total_season_rounds: Optional[int] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, float]]:
    """
    Strictly causal (< before_utc) reconstruction of league standings and Bayesian-smoothed
    team net NPxG strength percentiles. Never reads static end-of-season tables.

    Returns:
      - standings_by_team: {team_id: {rank, total_teams, played, pts, gd, stakes_score, is_dead_rubber}}
      - strength_pct_by_team: {team_id: strength_percentile in [0.0, 1.0]}
    """
    if matches_df is None or matches_df.empty:
        return {}, {}

    cut = before_utc.replace(tzinfo=None)
    df = matches_df.copy()
    ko = pd.to_datetime(df["kickoff_utc"]).dt.tz_localize(None)
    df = df[ko < cut]
    if df.empty:
        return {}, {}

    # 1. Bayesian-smoothed team net NPxG strength across all valid prior matches
    valid_xg = df[df["imputed_flag"].fillna(0).astype(int) == 0] if "imputed_flag" in df.columns else df
    net_by_team: Dict[int, float] = {}
    for tid, grp in valid_xg.groupby("team_id"):
        tid_i = int(tid)
        n = len(grp)
        xf = grp["npxg_for"].fillna(grp["xg_for"]).fillna(prior_npxg).astype(float).sum() if "npxg_for" in grp.columns else grp["xg_for"].fillna(prior_npxg).astype(float).sum()
        xa = grp["npxg_against"].fillna(grp["xg_against"]).fillna(prior_npxga).astype(float).sum() if "npxg_against" in grp.columns else grp["xg_against"].fillna(prior_npxga).astype(float).sum()
        sm_f = (xf + bayesian_k * prior_npxg) / (n + bayesian_k)
        sm_a = (xa + bayesian_k * prior_npxga) / (n + bayesian_k)
        net_by_team[tid_i] = float(sm_f - sm_a)

    strength_pct: Dict[int, float] = {}
    if net_by_team:
        ordered_strength = sorted(net_by_team.items(), key=lambda kv: kv[1])
        denom = float(max(len(ordered_strength) - 1, 1))
        for idx, (tid_i, _) in enumerate(ordered_strength):
            strength_pct[tid_i] = round(idx / denom if len(ordered_strength) > 1 else 0.50, 4)

    # 2. Causal competition standings (filtered by competition_id when provided)
    st_df = df
    if competition_id is not None and int(competition_id) > 0 and "competition_id" in df.columns:
        comp_sub = df[df["competition_id"].fillna(0).astype(int) == int(competition_id)]
        if not comp_sub.empty:
            st_df = comp_sub

    table_rows: List[Dict[str, Any]] = []
    for tid, grp in st_df.groupby("team_id"):
        tid_i = int(tid)
        gf = grp["goals_for"].fillna(0).astype(int)
        ga = grp["goals_against"].fillna(0).astype(int)
        wins = int((gf > ga).sum())
        draws = int((gf == ga).sum())
        losses = int((gf < ga).sum())
        played = wins + draws + losses
        pts = 3 * wins + draws
        gd = int((gf - ga).sum())
        table_rows.append({
            "team_id": tid_i,
            "played": played,
            "pts": pts,
            "gd": gd,
            "gf": int(gf.sum()),
        })

    if not table_rows:
        return {}, strength_pct

    table_rows.sort(key=lambda r: (-r["pts"], -r["gd"], -r["gf"], r["team_id"]))
    n_teams = len(table_rows)
    eff_total_rounds = int(total_season_rounds) if total_season_rounds else (
        (n_teams - 1) * 2 if 10 <= n_teams <= 24 else 8
    )

    pts_at = lambda r_1idx: table_rows[min(max(r_1idx - 1, 0), n_teams - 1)]["pts"]
    p1 = pts_at(1)
    p4 = pts_at(4) if n_teams >= 4 else p1
    p_rel = pts_at(max(n_teams - 2, 1)) if n_teams >= 6 else pts_at(n_teams)

    standings_out: Dict[int, Dict[str, Any]] = {}
    for idx, r in enumerate(table_rows, 1):
        played = int(r["played"])
        rem = max(eff_total_rounds - played, 0)
        max_possible_pts = r["pts"] + 3 * rem

        # Early-season guardrail: first 5 rounds have neutral stakes & zero dead-rubber
        if played < 5 or n_teams < 6:
            stakes = 0.50
            is_dead = False
        else:
            d_title = abs(r["pts"] - p1)
            d_top4 = abs(r["pts"] - p4)
            d_rel = abs(r["pts"] - p_rel)
            min_gap = min(d_title, d_top4, d_rel)
            stakes = max(0.20, min(1.0, 0.95 - 0.055 * float(min_gap)))
            # Mathematically dead rubber when team cannot catch top4/title AND cannot fall to relegation
            safe_above_rel = (r["pts"] - p_rel) > (3 * rem)
            cannot_reach_top4 = max_possible_pts < p4
            locked_champion = (idx == 1) and ((r["pts"] - pts_at(2)) > (3 * rem)) if n_teams >= 2 else False
            locked_relegated = (idx > n_teams - 3) and (max_possible_pts < pts_at(max(n_teams - 3, 1)))
            is_dead = bool((safe_above_rel and cannot_reach_top4) or locked_champion or locked_relegated)

        standings_out[int(r["team_id"])] = {
            "rank": idx,
            "total_teams": n_teams,
            "played": played,
            "remaining_games": rem,
            "pts": int(r["pts"]),
            "gd": int(r["gd"]),
            "pts_to_top1": int(r["pts"] - p1),
            "pts_to_top4": int(r["pts"] - p4),
            "pts_to_relegation": int(r["pts"] - p_rel),
            "stakes_score": round(stakes, 4),
            "is_dead_rubber": is_dead,
        }

    return standings_out, strength_pct


def compute_player_conservation_elasticity(
    role: str,
    league_start_share: float,
    *,
    load_pressure: float = 0.50,
    age: float = 26.0,
    injury_return_risk: float = 0.0,
) -> float:
    """
    Asset-protection & squad-hierarchy multiplicative elasticity e_i in [0.0, 1.35]:
      - GK is strictly exempt (e_GK = 0.0)
      - Fringe healthy youth subs (start_share ~ 0, no RTP risk) -> e_i ~ 0.0
      - Return-to-play (RTP) regulars receive protective floor 0.65 * injury_return_risk
      - Older cores (age > 29) and high 28d load_pressure scale upward cleanly
    """
    if str(role or "").strip().upper() == "GK":
        return 0.0
    s_share = min(max(_to_float(league_start_share, 0.0), 0.0), 1.0)
    rtp = min(max(_to_float(injury_return_risk, 0.0), 0.0), 1.0)
    s_eff = max(s_share, 0.65 * rtp)
    if s_eff <= 1e-6:
        return 0.0
    lp = min(max(_to_float(load_pressure, 0.50), 0.0), 1.5)
    age_term = max(0.0, (_to_float(age, 26.0) - 29.0) / 10.0)
    raw = (s_eff ** 0.8) * (0.65 + 0.35 * lp + 0.30 * age_term + 0.35 * rtp)
    return round(min(max(raw, 0.0), 1.35), 4)


def compute_schedule_conservation(
    *,
    u_curr: float,
    u_next: float,
    hours_to_next: Optional[float],
    upcoming_matches_10d: int = 1,
    w_lead2_plus: float = 0.0,
    w_lead1: float = 0.0,
    w_trail: float = 0.0,
    is_dead_rubber: bool = False,
    player_elasticity: float = 1.0,
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """
    SSoT bilinearly identifiable bidirectional schedule conservation index C_sched in [0, 1].
    Locks theta_safe = 1.0 - theta_base to eliminate bilinear scale redundancy with *_cons_beta.
    """
    p = params or {}
    window_h = max(_to_float(p.get("sched_window_hours"), 120.0), 72.0)
    alpha_curr = min(max(_to_float(p.get("sched_alpha_curr"), 0.55), 0.10), 1.00)
    theta_base = min(max(_to_float(p.get("sched_base_conserv"), 0.32), 0.10), 0.50)
    theta_safe = 1.0 - theta_base
    theta_dead = min(max(_to_float(p.get("sched_dead_rubber_conserv"), 0.45), 0.0), 0.80)

    if hours_to_next is None or float(hours_to_next) <= 0.0:
        u_time = 0.0
    else:
        h = float(hours_to_next)
        base_t = (window_h - h) / max(window_h - 48.0, 24.0)
        # 10-day fixture congestion cluster bonus (3+ matches in 10d)
        cluster_bonus = 0.12 if int(upcoming_matches_10d or 0) >= 3 and h <= window_h else 0.0
        u_time = min(max(base_t + cluster_bonus, 0.0), 1.0)

    uc = min(max(_to_float(u_curr, 0.50), 0.0), 1.0)
    un = min(max(_to_float(u_next, 0.50), 0.0), 1.0)
    g_rel = min(max(un - alpha_curr * uc, 0.0), 1.0)
    u_safe = min(max(_to_float(w_lead2_plus, 0.0) + 0.10 * _to_float(w_lead1, 0.0), 0.0), 1.0)
    trail_gate = min(max(1.0 - _to_float(w_trail, 0.0), 0.0), 1.0)

    raw_team = (
        u_time * g_rel * theta_base
        + u_time * un * theta_safe * u_safe
        + theta_dead * (1.0 if bool(is_dead_rubber) else 0.0)
    ) * trail_gate
    c_team = min(max(raw_team, 0.0), 1.0)
    e_i = max(_to_float(player_elasticity, 1.0), 0.0)
    c_player = min(max(raw_team * e_i, 0.0), 1.0)

    return {
        "u_time": round(u_time, 4),
        "g_rel": round(g_rel, 4),
        "u_safe": round(u_safe, 4),
        "c_sched_team": round(c_team, 4),
        "c_sched_player": round(c_player, 4),
    }
