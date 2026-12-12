"""Pure-engine Causal Real-World Action Metrics & Factual Story Signals.

Architectural invariants:
  - Zero raw SQL (reads exclusively via StorageFacade).
  - Zero CJK UI prose / zero HTML / zero network calls.
  - Strictly causal: historical baselines enforce kickoff_utc < cutoff_utc.
  - Covers the 9 concrete match actions requested for pre-match expectation & post-match audit:
      shots, shots_on_target, assists, key_passes, tackles_won,
      possession_lost, dribbled_past, errors_led_shot, misplaced_passes.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.storage.repositories import StorageFacade

ACTION_KEYS: Tuple[str, ...] = (
    "shots",
    "shots_on_target",
    "assists",
    "key_passes",
    "tackles_won",
    "possession_lost",
    "dribbled_past",
    "errors_led_shot",
    "misplaced_passes",
)

# Mild position-line per-90 priors calibrated to FotMob box-score semantics (possession_lost = dispossessed)
_LINE_P90_PRIORS: Dict[str, Dict[str, float]] = {
    "GK": {"shots": 0.0, "shots_on_target": 0.0, "assists": 0.01, "key_passes": 0.02, "tackles_won": 0.05, "possession_lost": 0.05, "dribbled_past": 0.02, "errors_led_shot": 0.04, "misplaced_passes": 8.2},
    "DEF": {"shots": 0.45, "shots_on_target": 0.14, "assists": 0.05, "key_passes": 0.35, "tackles_won": 1.80, "possession_lost": 0.40, "dribbled_past": 0.58, "errors_led_shot": 0.03, "misplaced_passes": 5.8},
    "MID": {"shots": 1.20, "shots_on_target": 0.42, "assists": 0.14, "key_passes": 1.25, "tackles_won": 1.60, "possession_lost": 0.95, "dribbled_past": 0.78, "errors_led_shot": 0.03, "misplaced_passes": 6.2},
    "FWD": {"shots": 2.40, "shots_on_target": 0.95, "assists": 0.18, "key_passes": 1.30, "tackles_won": 0.85, "possession_lost": 1.40, "dribbled_past": 0.72, "errors_led_shot": 0.02, "misplaced_passes": 5.4},
}


def _sf(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _si(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _sot_map_from_shots(df_shots: pd.DataFrame, team_id: int) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Return (sot_by_match_id, sot_by_player_id) from fact_shot_events for team_id."""
    by_match: Dict[int, int] = {}
    by_player: Dict[int, int] = {}
    if df_shots.empty:
        return by_match, by_player
    sub = df_shots[df_shots["team_id"].astype(int) == int(team_id)]
    for _, s in sub.iterrows():
        is_sot = (_sf(s.get("xgot")) > 0.0) or bool(s.get("is_goal", False))
        if not is_sot:
            continue
        mid = _si(s.get("match_id"), 0)
        pid = _si(s.get("player_id"), 0)
        if mid > 0:
            by_match[mid] = by_match.get(mid, 0) + 1
        if pid > 0:
            by_player[pid] = by_player.get(pid, 0) + 1
    return by_match, by_player


def _row_actions(r: Mapping[str, Any], sot_override: Optional[int] = None) -> Dict[str, float]:
    shots = max(0.0, _sf(r.get("shots_in_box")) + _sf(r.get("shots_out_box")))
    p_tot = max(0.0, _sf(r.get("passes_total")))
    p_acc = max(0.0, _sf(r.get("passes_accurate")))
    misplaced = max(0.0, p_tot - p_acc)
    if sot_override is not None:
        sot = float(max(0, sot_override))
    else:
        sot = 1.0 if (_sf(r.get("xgot")) > 0.0 and shots > 0) else 0.0
    return {
        "shots": shots,
        "shots_on_target": min(sot, shots) if shots > 0 else sot,
        "assists": max(0.0, _sf(r.get("assists"))),
        "key_passes": max(0.0, _sf(r.get("chances_created"))),
        "tackles_won": max(0.0, _sf(r.get("tackles_won"))),
        "possession_lost": max(0.0, _sf(r.get("possession_lost"))),
        "dribbled_past": max(0.0, _sf(r.get("dribbled_past"))),
        "errors_led_shot": max(0.0, _sf(r.get("errors_led_shot"))),
        "misplaced_passes": misplaced,
    }


def _aggregate_player_causal_rates(
    df_hist_p: pd.DataFrame,
    sot_by_player: Mapping[int, int],
) -> Dict[int, Dict[str, Any]]:
    """Compute EB-shrunk causal per-90 rates for every player strictly from prior matches."""
    if df_hist_p.empty:
        return {}
    out: Dict[int, Dict[str, Any]] = {}
    k_mins = 270.0
    for pid_raw, grp in df_hist_p.groupby("player_id"):
        pid = _si(pid_raw, 0)
        if pid <= 0:
            continue
        mins = float(grp["minutes_played"].clip(lower=0).sum())
        line = str(grp.iloc[-1].get("position_line") or "MID").upper()
        priors = _LINE_P90_PRIORS.get(line, _LINE_P90_PRIORS["MID"])

        sums = {k: 0.0 for k in ACTION_KEYS}
        for _, r in grp.iterrows():
            ra = _row_actions(r, sot_override=0)
            for k in ACTION_KEYS:
                if k != "shots_on_target":
                    sums[k] += ra[k]
        sums["shots_on_target"] = float(sot_by_player.get(pid, 0))
        if sums["shots"] > 0 and sums["shots_on_target"] > sums["shots"]:
            sums["shots_on_target"] = sums["shots"]

        denom_90 = (mins + k_mins) / 90.0
        rates_p90: Dict[str, float] = {}
        for k in ACTION_KEYS:
            prior_count = priors[k] * (k_mins / 90.0)
            rates_p90[k] = max(0.0, (sums[k] + prior_count) / max(denom_90, 0.5))

        # Blend historical assists with causal xA for smoother pre-match assist expectation
        if "xa" in grp.columns:
            xa_sum = float(grp["xa"].clip(lower=0).sum())
            xa_p90 = (xa_sum + priors["assists"] * (k_mins / 90.0)) / max(denom_90, 0.5)
            rates_p90["assists"] = 0.65 * xa_p90 + 0.35 * rates_p90["assists"]

        out[pid] = {
            "player_id": pid,
            "player_name": str(grp.iloc[-1].get("player_name") or ""),
            "line": line,
            "prior_mins": int(mins),
            "prior_matches": int(len(grp)),
            "rates_p90": rates_p90,
        }
    return out


def build_action_metrics_payload(
    *,
    conn,
    our_team_id: int,
    cutoff_utc: Optional[datetime],
    our_lineup: Mapping[str, Any],
    tact_field: Mapping[str, Any],
    mode: str = "preview",
    match_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute strictly causal expected & actual real-world action metrics (team + player)."""
    store = StorageFacade(conn)
    if cutoff_utc is not None:
        df_hist_p = store.players.get_team_player_history_before(our_team_id, cutoff_utc, only_played=True)
        df_hist_shots = store.matches.get_team_shots_before(our_team_id, cutoff_utc)
    else:
        df_hist_p = store.players.get_team_appearances(our_team_id, only_played=True)
        df_hist_shots = store.matches.get_team_shots(our_team_id)

    # Exclude imputed friendlies (missing box-score shot/pass stats) whenever competitive matches exist
    if not df_hist_p.empty:
        valid_mids = None
        if "imputed_flag" in df_hist_p.columns:
            df_comp = df_hist_p[df_hist_p["imputed_flag"].fillna(0).astype(int) == 0]
            if not df_comp.empty:
                df_hist_p = df_comp
                valid_mids = set(df_hist_p["match_id"].dropna().astype(int).tolist())
        else:
            df_m_all = (
                store.matches.get_team_matches_before(our_team_id, cutoff_utc)
                if cutoff_utc is not None
                else store.matches.get_team_matches(our_team_id)
            )
            if not df_m_all.empty and "imputed_flag" in df_m_all.columns:
                comp_mids = set(
                    df_m_all[df_m_all["imputed_flag"].fillna(0).astype(int) == 0]["match_id"]
                    .dropna()
                    .astype(int)
                    .tolist()
                )
                df_comp = df_hist_p[df_hist_p["match_id"].astype(int).isin(comp_mids)]
                if not df_comp.empty:
                    df_hist_p = df_comp
                    valid_mids = comp_mids
        if valid_mids is not None and not df_hist_shots.empty and "match_id" in df_hist_shots.columns:
            df_hist_shots = df_hist_shots[df_hist_shots["match_id"].astype(int).isin(valid_mids)]

    sot_by_match, sot_by_player = _sot_map_from_shots(df_hist_shots, our_team_id)
    player_rates = _aggregate_player_causal_rates(df_hist_p, sot_by_player)

    # Team historical per-match action averages (strictly causal)
    team_hist_n = int(df_hist_p["match_id"].nunique()) if not df_hist_p.empty else 0
    team_base: Dict[str, float] = {k: 0.0 for k in ACTION_KEYS}
    if team_hist_n > 0:
        for mid_raw, grp in df_hist_p.groupby("match_id"):
            mid = _si(mid_raw, 0)
            for _, r in grp.iterrows():
                ra = _row_actions(r, sot_override=0)
                for k in ACTION_KEYS:
                    if k != "shots_on_target":
                        team_base[k] += ra[k]
            team_base["shots_on_target"] += float(sot_by_match.get(mid, 0))
        for k in ACTION_KEYS:
            team_base[k] = team_base[k] / float(team_hist_n)
    else:
        team_base = {
            "shots": 13.0,
            "shots_on_target": 4.6,
            "assists": 1.0,
            "key_passes": 9.8,
            "tackles_won": 11.5,
            "possession_lost": 115.0,
            "dribbled_past": 7.5,
            "errors_led_shot": 0.4,
            "misplaced_passes": 78.0,
        }

    # Orthogonal scaling from Engine 3 tactical field
    td = tact_field.get("tactical_deltas") or {}
    att_scale = _clamp(_sf(td.get("attack_mod"), 1.0) * _sf(td.get("personnel_att_mod"), 1.0), 0.80, 1.25)
    press_scale = _clamp(_sf(tact_field.get("opp_ppda_pressure_scale"), 1.0), 0.90, 1.15)
    def_scale = _clamp(_sf(td.get("defense_mod"), 1.0), 0.85, 1.15)

    team_expected: Dict[str, float] = {}
    for k in ACTION_KEYS:
        if k in ("shots", "shots_on_target", "assists", "key_passes"):
            val = team_base[k] * att_scale
        elif k in ("possession_lost", "misplaced_passes"):
            val = team_base[k] * press_scale
        elif k in ("dribbled_past", "errors_led_shot"):
            val = team_base[k] * def_scale
        else:
            val = team_base[k]
        team_expected[k] = round(max(0.0, val), 2)
    if team_expected["shots_on_target"] > team_expected["shots"]:
        team_expected["shots_on_target"] = team_expected["shots"]

    # Build player expected table (preview: projected XI + top bench; review: all played players)
    player_rows: List[Dict[str, Any]] = []
    team_actual: Optional[Dict[str, float]] = None
    team_delta: Optional[Dict[str, float]] = None

    if mode == "review" and match_id is not None:
        df_mp = store.players.get_match_players(int(match_id), team_id=our_team_id, only_played=True)
        df_ms = store.matches.get_match_shots(int(match_id))
        _, act_sot_by_player = _sot_map_from_shots(df_ms, our_team_id)

        t_act = {k: 0.0 for k in ACTION_KEYS}
        if not df_mp.empty:
            df_mp = df_mp.sort_values(by=["is_starter", "minutes_played"], ascending=[False, False])
            for _, r in df_mp.iterrows():
                pid = _si(r.get("player_id"), 0)
                mins = max(1.0, _sf(r.get("minutes_played"), 0.0))
                line = str(r.get("position_line") or "MID").upper()
                ra = _row_actions(r, sot_override=act_sot_by_player.get(pid, 0))
                for k in ACTION_KEYS:
                    t_act[k] += ra[k]

                pr = player_rates.get(pid)
                rates = pr["rates_p90"] if pr else _LINE_P90_PRIORS.get(line, _LINE_P90_PRIORS["MID"])
                exp_m: Dict[str, float] = {}
                del_m: Dict[str, float] = {}
                for k in ACTION_KEYS:
                    sc = att_scale if k in ("shots", "shots_on_target", "assists", "key_passes") else (press_scale if k in ("possession_lost", "misplaced_passes") else 1.0)
                    ev = round(max(0.0, rates[k] * (mins / 90.0) * sc), 2)
                    exp_m[k] = ev
                    del_m[k] = round(ra[k] - ev, 2)
                player_rows.append(
                    {
                        "player_id": pid,
                        "player_name": str(r.get("player_name") or ""),
                        "line": line,
                        "is_starter": bool(r.get("is_starter", False)),
                        "minutes": int(mins),
                        "expected": exp_m,
                        "actual": {k: round(ra[k], 2) for k in ACTION_KEYS},
                        "delta": del_m,
                        "prior_matches": int(pr["prior_matches"]) if pr else 0,
                    }
                )
        team_actual = {k: round(t_act[k], 2) for k in ACTION_KEYS}
        team_delta = {k: round(team_actual[k] - team_expected[k], 2) for k in ACTION_KEYS}
    else:
        xi_list = list(our_lineup.get("projected_xi") or [])
        bench_list = list(our_lineup.get("projected_bench") or [])[:5]
        for idx, r in enumerate(xi_list + bench_list):
            is_st = idx < len(xi_list)
            pid = _si(r.get("player_id"), 0)
            line = str(r.get("position_line") or r.get("line_group") or "MID").upper()
            exp_mins = 90.0 if (is_st and line == "GK") else (76.0 if is_st else 22.0)
            pr = player_rates.get(pid)
            rates = pr["rates_p90"] if pr else _LINE_P90_PRIORS.get(line, _LINE_P90_PRIORS["MID"])
            exp_m = {}
            for k in ACTION_KEYS:
                sc = att_scale if k in ("shots", "shots_on_target", "assists", "key_passes") else (press_scale if k in ("possession_lost", "misplaced_passes") else 1.0)
                exp_m[k] = round(max(0.0, rates[k] * (exp_mins / 90.0) * sc), 2)
            if exp_m["shots_on_target"] > exp_m["shots"]:
                exp_m["shots_on_target"] = exp_m["shots"]
            player_rows.append(
                {
                    "player_id": pid,
                    "player_name": str(r.get("player_name") or ""),
                    "line": line,
                    "slot_code": str(r.get("slot_code") or ""),
                    "is_starter": is_st,
                    "expected_mins": int(exp_mins),
                    "expected": exp_m,
                    "prior_matches": int(pr["prior_matches"]) if pr else 0,
                }
            )

    return {
        "available": True,
        "mode": mode,
        "sample_n": team_hist_n,
        "action_keys": list(ACTION_KEYS),
        "measurement_mode": "direct" if team_hist_n > 0 else "proxy",
        "team_expected": team_expected,
        "team_actual": team_actual,
        "team_delta": team_delta,
        "players": player_rows,
    }


def _summarize_recent_form(conn, team_id: int, cutoff_utc: Optional[datetime], limit: int = 5) -> Dict[str, Any]:
    if conn is None or team_id <= 0:
        return {"available": False}
    store = StorageFacade(conn)
    df = (
        store.matches.get_team_matches_before(team_id, cutoff_utc, ascending=False)
        if cutoff_utc is not None
        else store.matches.get_team_matches(team_id, ascending=False)
    )
    if df.empty:
        return {"available": False}
    sub = df.head(limit)
    results: List[str] = []
    win_streak = 0
    unbeaten_streak = 0
    loss_streak = 0
    clean_sheet_streak = 0
    still_w = still_u = still_l = still_cs = True
    for _, r in sub.iterrows():
        gf = _si(r.get("goals_for"), 0)
        ga = _si(r.get("goals_against"), 0)
        res = "W" if gf > ga else ("D" if gf == ga else "L")
        results.append(res)
        if still_w and res == "W":
            win_streak += 1
        else:
            still_w = False
        if still_u and res in ("W", "D"):
            unbeaten_streak += 1
        else:
            still_u = False
        if still_l and res == "L":
            loss_streak += 1
        else:
            still_l = False
        if still_cs and ga == 0:
            clean_sheet_streak += 1
        else:
            still_cs = False

    last = sub.iloc[0]
    return {
        "available": True,
        "sample_n": len(results),
        "results": results,
        "wins": results.count("W"),
        "draws": results.count("D"),
        "losses": results.count("L"),
        "win_streak": win_streak,
        "unbeaten_streak": unbeaten_streak,
        "loss_streak": loss_streak,
        "clean_sheet_streak": clean_sheet_streak,
        "last_opponent": str(last.get("opponent_name") or ""),
        "last_competition": str(last.get("competition") or ""),
        "last_is_home": bool(last.get("is_home", True)),
        "last_goals_for": _si(last.get("goals_for"), 0),
        "last_goals_against": _si(last.get("goals_against"), 0),
    }


def _extract_standings_snapshot(conn, team_id: int, cutoff_utc: Optional[datetime]) -> Dict[str, Any]:
    if conn is None or team_id <= 0:
        return {}
    try:
        df = StorageFacade(conn).environment.get_team_standings(team_id, cutoff_utc=cutoff_utc)
    except Exception:
        return {}
    if df.empty:
        return {}
    # Pick domestic league row first (exclude UEFA cup keywords)
    dom_row = None
    euro_row = None
    for _, r in df.iterrows():
        cn = str(r.get("competition_name") or "")
        cl = cn.lower()
        if any(tok in cl for tok in ("champions", "europa", "conference")):
            if euro_row is None:
                euro_row = r
        else:
            if dom_row is None:
                dom_row = r
    out: Dict[str, Any] = {}
    if dom_row is not None:
        rk = _si(dom_row.get("rank_idx"), 0)
        tot = _si(dom_row.get("total_teams"), 20) or 20
        out["domestic"] = {
            "competition_name": str(dom_row.get("competition_name") or ""),
            "rank": rk,
            "total_teams": tot,
            "played": _si(dom_row.get("played"), 0),
            "pts": _si(dom_row.get("pts"), 0),
            "in_relegation_zone": bool(rk > 0 and rk >= max(tot - 2, 1)),
            "in_top4": bool(0 < rk <= 4),
        }
    if euro_row is not None:
        out["european"] = {
            "competition_name": str(euro_row.get("competition_name") or ""),
            "rank": _si(euro_row.get("rank_idx"), 0),
            "played": _si(euro_row.get("played"), 0),
            "pts": _si(euro_row.get("pts"), 0),
        }
    return out


def build_story_facts_payload(
    *,
    conn,
    opp_conn,
    cfg: Mapping[str, Any],
    our_team_id: int,
    opp_team_id: Optional[int],
    cutoff_utc: Optional[datetime],
    tact_field: Mapping[str, Any],
    our_lineup: Mapping[str, Any],
    opp_lineup: Mapping[str, Any],
    env_ctx: Mapping[str, Any],
    is_home: bool,
) -> Dict[str, Any]:
    """Extract 100% factual, strictly causal story signals from DuckDB for news-style desk leads."""
    h2h = tact_field.get("head_to_head_coaches") or {}
    h2h_n = _si(h2h.get("team_h2h_matches"), 0)
    our_unavail_n = len(our_lineup.get("unavailable_ledger") or [])
    opp_unavail_n = len(opp_lineup.get("unavailable_ledger") or [])
    our_env = (env_ctx or {}).get("our_environment") or {}
    stadium_name = str((cfg.get("home_stadium") or {}).get("name") or "")

    return {
        "available": True,
        "home_stadium_name": stadium_name,
        "is_home": bool(is_home),
        "h2h_matches": h2h_n,
        "is_first_recorded_meeting": bool(h2h_n == 0),
        "our_recent_form": _summarize_recent_form(conn, our_team_id, cutoff_utc),
        "opp_recent_form": _summarize_recent_form(opp_conn, int(opp_team_id or 0), cutoff_utc),
        "our_standings": _extract_standings_snapshot(conn, our_team_id, cutoff_utc),
        "opp_standings": _extract_standings_snapshot(opp_conn, int(opp_team_id or 0), cutoff_utc),
        "our_unavailable_count": our_unavail_n,
        "opp_unavailable_count": opp_unavail_n,
        "combined_unavailable_count": our_unavail_n + opp_unavail_n,
        "next_fixture_7d": our_env.get("next_fixture_7d"),
        "rotation_propensity": _sf(our_env.get("rotation_propensity"), 0.0),
        "strategic_posture": str(our_env.get("strategic_posture") or "FULL_STRENGTH"),
    }
