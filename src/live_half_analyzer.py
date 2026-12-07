import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.engine1_talent import _slice_channel
from src.fetcher_fotmob import (
    FotMobFetcher,
    _map_pos_line,
    _parse_ratio,
    _pget,
    _pick,
    _pstat_val,
    _to_float,
    _to_int,
)
from src.matchup_sim import _dixon_coles_grid

RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _flatten_period_stats(match_json: Dict[str, Any], period: str = "FirstHalf") -> Dict[str, Tuple[Any, Any]]:
    out: Dict[str, Tuple[Any, Any]] = {}
    periods = match_json.get("content", {}).get("stats", {}).get("Periods", {}) or {}
    pdata = periods.get(period) or periods.get("All") or {}
    for group in pdata.get("stats", []) or []:
        for item in group.get("stats", []) or []:
            vals = item.get("stats")
            if isinstance(vals, list) and len(vals) == 2 and (vals[0] is not None or vals[1] is not None):
                for k in (item.get("key"), item.get("title")):
                    if k:
                        out[str(k).strip().lower()] = (vals[0], vals[1])
    return out


def _parse_stat_count_pct(val: Any) -> Tuple[int, Optional[float]]:
    """Parse FotMob team stats like '311 (90%)' or '4 (19%)' -> (count, pct)."""
    if val is None:
        return 0, None
    s = str(val).strip()
    if "(" in s and "%" in s:
        left = s.split("(")[0].strip()
        right = s.split("(")[1].split("%")[0].strip()
        return _to_int(left, 0), _to_float(right, 0.0)
    return _to_int(s, 0), None


def _summarize_2h_grid(
    grid: np.ndarray,
    lam_h_2h: float,
    lam_a_2h: float,
    ht_h: int = 0,
    ht_a: int = 0,
) -> Dict[str, Any]:
    """Summarize exact Dixon-Coles 2H remaining-goal grid shifted by HT score (ht_h, ht_a)."""
    max_g = grid.shape[0] - 1
    p_home = p_draw = p_away = 0.0
    p_o05 = p_o15 = p_o25 = p_o35 = 0.0
    p_btts = 0.0
    p_home_cs = p_away_cs = 0.0
    p_home_win_by_1 = p_home_win_2plus = 0.0
    scorelines: List[Tuple[str, float]] = []

    for dh in range(max_g + 1):
        for da in range(max_g + 1):
            p = float(grid[dh, da])
            fh, fa = ht_h + dh, ht_a + da
            scorelines.append((f"{fh}-{fa}", p))
            if fh > fa:
                p_home += p
                if fh - fa == 1:
                    p_home_win_by_1 += p
                elif fh - fa >= 2:
                    p_home_win_2plus += p
            elif fh == fa:
                p_draw += p
            else:
                p_away += p
            tot = fh + fa
            if tot >= 1:
                p_o05 += p
            if tot >= 2:
                p_o15 += p
            if tot >= 3:
                p_o25 += p
            if tot >= 4:
                p_o35 += p
            if fh >= 1 and fa >= 1:
                p_btts += p
            if fa == 0:
                p_home_cs += p
            if fh == 0:
                p_away_cs += p

    scorelines.sort(key=lambda x: -x[1])
    h_idx = np.arange(max_g + 1)[:, None]
    a_idx = np.arange(max_g + 1)[None, :]
    exp_dh = float((grid * h_idx).sum())
    exp_da = float((grid * a_idx).sum())

    return {
        "lambda_2h_home": round(lam_h_2h, 3),
        "lambda_2h_away": round(lam_a_2h, 3),
        "expected_ft_home": round(ht_h + exp_dh, 2),
        "expected_ft_away": round(ht_a + exp_da, 2),
        "expected_ft_total": round(ht_h + ht_a + exp_dh + exp_da, 2),
        "probs_1x2_pct": {
            "home_win": round(100.0 * p_home, 1),
            "draw": round(100.0 * p_draw, 1),
            "away_win": round(100.0 * p_away, 1),
        },
        "fair_decimal_odds": {
            "home_win": round(1.0 / max(p_home, 1e-6), 2),
            "draw": round(1.0 / max(p_draw, 1e-6), 2),
            "away_win": round(1.0 / max(p_away, 1e-6), 2),
        },
        "markets_pct": {
            "over_0_5": round(100.0 * p_o05, 1),
            "over_1_5": round(100.0 * p_o15, 1),
            "over_2_5": round(100.0 * p_o25, 1),
            "over_3_5": round(100.0 * p_o35, 1),
            "btts_yes": round(100.0 * p_btts, 1),
            "home_clean_sheet": round(100.0 * p_home_cs, 1),
            "away_clean_sheet": round(100.0 * p_away_cs, 1),
            "home_win_by_1": round(100.0 * p_home_win_by_1, 1),
            "home_win_by_2_plus": round(100.0 * p_home_win_2plus, 1),
        },
        "top_8_ft_scorelines": [{"score": s, "prob_pct": round(100.0 * p, 2)} for s, p in scorelines[:8]],
    }


def _mc_second_half(
    lam_h_2h: float,
    lam_a_2h: float,
    seg_weights_h: np.ndarray,
    seg_weights_a: np.ndarray,
    ht_h: int = 0,
    ht_a: int = 0,
    n_sims: int = 100000,
    seed: int = 202612062,
) -> Dict[str, Any]:
    buckets = ["46-60", "61-75", "76-90+"]
    w_h = seg_weights_h / seg_weights_h.sum()
    w_a = seg_weights_a / seg_weights_a.sum()

    rng = np.random.default_rng(seed)
    g_h = rng.poisson(lam_h_2h * w_h, size=(n_sims, 3))
    g_a = rng.poisson(lam_a_2h * w_a, size=(n_sims, 3))
    cum_h = ht_h + np.cumsum(g_h, axis=1)
    cum_a = ht_a + np.cumsum(g_a, axis=1)

    segs = []
    for i, b in enumerate(buckets):
        segs.append({
            "segment": b,
            "exp_goals_home": round(float(lam_h_2h * w_h[i]), 3),
            "exp_goals_away": round(float(lam_a_2h * w_a[i]), 3),
            "p_home_scores_in_seg_pct": round(100.0 * float((g_h[:, i] > 0).mean()), 1),
            "p_away_scores_in_seg_pct": round(100.0 * float((g_a[:, i] > 0).mean()), 1),
            "p_home_leading_at_end_pct": round(100.0 * float((cum_h[:, i] > cum_a[:, i]).mean()), 1),
            "p_level_at_end_pct": round(100.0 * float((cum_h[:, i] == cum_a[:, i]).mean()), 1),
            "p_away_leading_at_end_pct": round(100.0 * float((cum_h[:, i] < cum_a[:, i]).mean()), 1),
        })

    level_60 = cum_h[:, 0] == cum_a[:, 0]
    still_0_0_60 = (cum_h[:, 0] == 0) & (cum_a[:, 0] == 0)
    ft_h_win = cum_h[:, 2] > cum_a[:, 2]
    ft_draw = cum_h[:, 2] == cum_a[:, 2]
    ft_0_0 = (cum_h[:, 2] == 0) & (cum_a[:, 2] == 0)

    has_2h_h = g_h.sum(axis=1) > 0
    has_2h_a = g_a.sum(axis=1) > 0
    any_2h = has_2h_h | has_2h_a
    first_h = np.where(has_2h_h, np.argmax(g_h > 0, axis=1), 99)
    first_a = np.where(has_2h_a, np.argmax(g_a > 0, axis=1), 99)
    r_h = lam_h_2h * w_h
    r_a = lam_a_2h * w_a
    p_next_h_arr = np.zeros(n_sims, dtype=float)
    p_next_h_arr[any_2h & (first_h < first_a)] = 1.0
    tie = any_2h & (first_h == first_a)
    p_next_h_arr[tie] = r_h[first_h[tie]] / (r_h[first_h[tie]] + r_a[first_h[tie]])

    return {
        "n_simulations": n_sims,
        "segments": segs,
        "conditional_2h_scripts_pct": {
            "p_home_scores_in_61_75_kill_zone": round(100.0 * float((g_h[:, 1] > 0).mean()), 1),
            "p_home_wins_given_level_at_60": round(100.0 * float(ft_h_win[level_60].mean()), 1),
            "p_draw_given_level_at_60": round(100.0 * float(ft_draw[level_60].mean()), 1),
            "p_0_0_ft_given_0_0_at_60": round(100.0 * float(ft_0_0[still_0_0_60].mean()), 1) if still_0_0_60.any() else 0.0,
            "p_next_goal_home_among_non_0_0_2h": round(100.0 * float(p_next_h_arr[any_2h].mean()), 1),
        },
    }


def _extract_team_1h_metrics(
    smap: Dict[str, Tuple[Any, Any]],
    shots_team: List[Dict[str, Any]],
    idx_for: int,
    idx_ag: int,
    pre_e1: Dict[str, Any],
    pre_expected_1h_xg: float,
) -> Dict[str, Any]:
    xg = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_for))
    npxg = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_for), xg)
    op_xg = _to_float(_pick(smap, ["expected_goals_open_play", "xg open play"], idx_for), npxg)
    sp_xg = _to_float(_pick(smap, ["expected_goals_set_play", "xg set play"], idx_for), 0.0)
    xgot_shotmap = round(sum(_to_float(s.get("expectedGoalsOnTarget"), 0.0) for s in shots_team), 3)

    shots_tot = _to_int(_pick(smap, ["total_shots", "total shots"], idx_for))
    sot = _to_int(_pick(smap, ["shotsontarget", "shots on target"], idx_for))
    soff = _to_int(_pick(smap, ["shotsofftarget", "shots off target"], idx_for))
    sblk = _to_int(_pick(smap, ["blocked_shots", "blocked shots"], idx_for))
    sin_box = _to_int(_pick(smap, ["shots_inside_box", "shots inside box"], idx_for))
    sout_box = _to_int(_pick(smap, ["shots_outside_box", "shots outside box"], idx_for))
    big_ch = _to_int(_pick(smap, ["big_chance", "big chances"], idx_for))
    big_ch_miss = _to_int(_pick(smap, ["big_chance_missed_title", "big chances missed"], idx_for))
    saved_off_line = sum(1 for s in shots_team if s.get("isSavedOffLine"))

    poss = _to_float(_pick(smap, ["ballpossesion", "ballposs", "ball possession"], idx_for), 50.0)
    p_tot = _to_int(_pick(smap, ["passes"], idx_for))
    p_acc, p_pct = _parse_stat_count_pct(_pick(smap, ["accurate_passes", "accurate passes"], idx_for))
    own_h_for = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_for))
    opp_h_for = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_for))
    own_h_ag = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_ag))
    opp_h_ag = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_ag))

    lb_acc, lb_pct = _parse_stat_count_pct(_pick(smap, ["long_balls_accurate", "accurate long balls"], idx_for))
    cr_acc, cr_pct = _parse_stat_count_pct(_pick(smap, ["accurate_crosses", "accurate crosses"], idx_for))
    cr_att_est = round(cr_acc / (cr_pct / 100.0)) if (cr_pct and cr_pct > 0) else cr_acc
    lb_att_est = round(lb_acc / (lb_pct / 100.0)) if (lb_pct and lb_pct > 0) else lb_acc

    box_t = _to_int(_pick(smap, ["touches_opp_box", "touches in opposition box"], idx_for))
    corners = _to_int(_pick(smap, ["corners"], idx_for))
    offsides = _to_int(_pick(smap, ["offsides"], idx_for))

    tackles = _to_int(_pick(smap, ["matchstats.headers.tackles", "tackles"], idx_for))
    interc = _to_int(_pick(smap, ["interceptions"], idx_for))
    blocks = _to_int(_pick(smap, ["shot_blocks", "blocks"], idx_for))
    clearances = _to_int(_pick(smap, ["clearances"], idx_for))
    saves = _to_int(_pick(smap, ["keeper_saves", "keeper saves"], idx_for))
    fouls = _to_int(_pick(smap, ["fouls", "fouls committed"], idx_for))
    yc = _to_int(_pick(smap, ["yellow_cards", "yellow cards"], idx_for))
    rc = _to_int(_pick(smap, ["red_cards", "red cards"], idx_for))

    def_for = tackles + interc + fouls
    def_ag = (
        _to_int(_pick(smap, ["matchstats.headers.tackles", "tackles"], idx_ag))
        + _to_int(_pick(smap, ["interceptions"], idx_ag))
        + _to_int(_pick(smap, ["fouls", "fouls committed"], idx_ag))
    )

    duels_w = _to_int(_pick(smap, ["duel_won", "duels won"], idx_for))
    g_duels_w, g_duels_pct = _parse_stat_count_pct(_pick(smap, ["ground_duels_won", "ground duels won"], idx_for))
    a_duels_w, a_duels_pct = _parse_stat_count_pct(_pick(smap, ["aerials_won", "aerial duels won"], idx_for))
    drib_w, drib_pct = _parse_stat_count_pct(_pick(smap, ["dribbles_succeeded", "successful dribbles"], idx_for))

    tilt = round(opp_h_for / max(opp_h_for + opp_h_ag, 1), 3)
    proxy_ppda = round(own_h_ag / max(def_for, 1), 2)
    opp_proxy_ppda = round(own_h_for / max(def_ag, 1), 2)

    return {
        "xg": round(xg, 2),
        "npxg": round(npxg, 2),
        "shotmap_xg_exact_sum": round(sum(_to_float(s.get("expectedGoals"), 0.0) for s in shots_team), 3),
        "open_play_xg": round(op_xg, 2),
        "set_play_xg": round(sp_xg, 2),
        "xgot_shotmap_sum": xgot_shotmap,
        "pre_match_expected_1h_xg": round(pre_expected_1h_xg, 3),
        "xg_vs_pre_match_1h_delta": round(npxg - pre_expected_1h_xg, 3),
        "shots_total": shots_tot,
        "shots_on_target": sot,
        "shots_off_target": soff,
        "shots_blocked": sblk,
        "shots_inside_box": sin_box,
        "shots_outside_box": sout_box,
        "big_chances": big_ch,
        "big_chances_missed": big_ch_miss,
        "saved_off_line_for": saved_off_line,
        "xg_per_shot": round(npxg / max(shots_tot, 1), 3),
        "xg_per_box_touch": round(npxg / max(box_t, 1), 3),
        "possession_pct": poss,
        "low_possession_exhaustion_flag": poss < 38.0,
        "passes_accurate": p_acc,
        "passes_total": p_tot,
        "pass_acc_pct": p_pct if p_pct is not None else round(100.0 * p_acc / max(p_tot, 1), 1),
        "own_half_passes": own_h_for,
        "opp_half_passes": opp_h_for,
        "half_pitch_tilt_1h": tilt,
        "pre_match_avg_half_pitch_tilt": pre_e1["avg_half_pitch_tilt"],
        "half_pitch_tilt_delta": round(tilt - pre_e1["avg_half_pitch_tilt"], 3),
        "proxy_ppda_1h": proxy_ppda,
        "pre_match_avg_proxy_ppda": pre_e1["avg_proxy_ppda"],
        "proxy_ppda_delta": round(proxy_ppda - pre_e1["avg_proxy_ppda"], 2),
        "opp_proxy_ppda_1h": opp_proxy_ppda,
        "long_balls_acc": lb_acc,
        "long_balls_pct": lb_pct,
        "long_balls_att_est": lb_att_est,
        "crosses_acc": cr_acc,
        "crosses_pct": cr_pct,
        "crosses_att_est": cr_att_est,
        "touches_opp_box": box_t,
        "corners": corners,
        "offsides": offsides,
        "tackles": tackles,
        "interceptions": interc,
        "blocks": blocks,
        "clearances": clearances,
        "keeper_saves": saves,
        "fouls": fouls,
        "def_actions": def_for,
        "yellow_cards": yc,
        "red_cards": rc,
        "duels_won": duels_w,
        "ground_duels_won": g_duels_w,
        "ground_duels_pct": g_duels_pct,
        "aerials_won": a_duels_w,
        "aerials_pct": a_duels_pct,
        "dribbles_succ": drib_w,
        "dribbles_pct": drib_pct,
    }


def _flatten_player_stats(pdata: Dict[str, Any]) -> Dict[str, Any]:
    flat_p: Dict[str, Any] = {}
    for sec in pdata.get("stats", []) or []:
        for k, v in (sec.get("stats") or {}).items():
            if isinstance(v, dict):
                stat_obj = v.get("stat")
                val = stat_obj if (isinstance(stat_obj, dict) and "total" in stat_obj) else (
                    stat_obj.get("value") if isinstance(stat_obj, dict) else v
                )
                flat_p[k.strip().lower()] = val
                if v.get("key"):
                    flat_p[str(v["key"]).strip().lower()] = val
            else:
                flat_p[k.strip().lower()] = v
    return flat_p


# Output field -> provider keys it is read from. A field whose keys are all absent was not
# published for this player; the row still carries 0 for it, so the absence is recorded here.
_STAT_SOURCES: Dict[str, List[List[str]]] = {
    "xg_1h": [["expected_goals", "expected goals (xg)"]],
    "xa_1h": [["expected_assists", "expected assists (xa)"]],
    "chances_created_1h": [["chances_created", "chances created"]],
    "passes_final3rd_1h": [["passes_into_final_third", "passes into final third"]],
    "dribbles_succ_att": [["successful dribbles", "dribbles_succeeded"]],
    "dispossessed_1h": [["dispossessed"]],
    "dribbled_past_1h": [["dribbled_past", "dribbled past"]],
    "fouls_drawn_1h": [["was_fouled", "was fouled"]],
    "passes_acc_tot": [["accurate passes", "accurate_passes"]],
    "aerials_won_tot": [["aerial duels won", "aerials_won"]],
    "def_actions_1h": [
        ["matchstats.headers.tackles", "tackles won", "tackles"],
        ["interceptions"],
        ["shot_blocks", "blocks"],
    ],
}


def _missing_stats(flat_p: Dict[str, Any]) -> List[str]:
    """Fields the provider did not publish for this player (missing is not zero)."""
    return [
        field
        for field, groups in _STAT_SOURCES.items()
        if all(_pstat_val(_pget(flat_p, keys)) is None for keys in groups)
    ]


def _bench_coverage(match_json: Dict[str, Any], side_key: str, bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Substitutes named on the team sheet, and those dropped for having no long-term data row."""
    lineup_side = (match_json.get("content", {}).get("lineup", {}) or {}).get(side_key, {}) or {}
    listed = [str(s.get("name", "")) for s in lineup_side.get("subs", []) or []]
    kept = {b["player_name"] for b in bench}
    return {"listed": len(listed), "without_long_data": [n for n in listed if n not in kept]}


def _live_data_note(shot_log: List[Dict[str, Any]]) -> str:
    """Caveats about the half-time feed, derived from the shots themselves."""
    parts: List[str] = []
    if shot_log and all(not s.get("xgot") for s in shot_log):
        parts.append("半场接口还没有给出每脚射门的射正质量（xGOT 全部为 0）")
    for s in shot_log:
        if s.get("is_saved_off_line"):
            parts.append(f"{s.get('player')} 第 {s.get('minute')} 分钟的射门被门线解围：记为射正，但不算门将扑救")
    return "；".join(parts) + "。" if parts else ""


def _extract_players_1h(
    match_json: Dict[str, Any],
    team_id: int,
    side_key: str,
    pre_report: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pre_players = {
        p["player_name"]: p
        for p in (pre_report["engine1"]["core_players_by_9dims"] + pre_report["engine1"]["small_sample_watch"])
    }
    pre_workload = {
        w["player_name"]: w for w in pre_report["engine2"].get("player_14d_workload_board", [])
    }

    lineup_side = (match_json.get("content", {}).get("lineup", {}) or {}).get(side_key, {}) or {}
    starters_info = {_to_int(p.get("id")): p for p in (lineup_side.get("starters", []) or [])}
    subs_list = lineup_side.get("subs", []) or []
    pstats = match_json.get("content", {}).get("playerStats", {}) or {}

    starters_out: List[Dict[str, Any]] = []
    for pid, sinfo in starters_info.items():
        pdata = pstats.get(str(pid), {}) or {}
        flat_p = _flatten_player_stats(pdata)

        pname = str(pdata.get("name") or sinfo.get("name") or "")
        usual_pos = pdata.get("usualPosition")
        if usual_pos is None:
            usual_pos = sinfo.get("usualPlayingPositionId")
        line = _map_pos_line(bool(pdata.get("isGoalkeeper")), _to_int(sinfo.get("positionId"), 0), usual_pos)

        p_acc, p_tot = _parse_ratio(_pget(flat_p, ["accurate passes", "accurate_passes"]))
        d_succ, d_att = _parse_ratio(_pget(flat_p, ["successful dribbles", "dribbles_succeeded"]))
        g_w, g_t = _parse_ratio(_pget(flat_p, ["ground duels won", "ground_duels_won"]))
        a_w, a_t = _parse_ratio(_pget(flat_p, ["aerial duels won", "aerials_won"]))
        lb_acc, lb_tot = _parse_ratio(_pget(flat_p, ["accurate long balls", "long_balls_accurate"]))
        cr_acc, cr_tot = _parse_ratio(_pget(flat_p, ["accurate crosses", "accurate_crosses"]))

        rating_ht = round(_to_float(_pstat_val(_pget(flat_p, ["fotmob rating", "rating_title"])), 0.0), 2)
        tackles = _to_int(_pstat_val(_pget(flat_p, ["matchstats.headers.tackles", "tackles won", "tackles"])))
        interc = _to_int(_pstat_val(_pget(flat_p, ["interceptions"])))
        blocks = _to_int(_pstat_val(_pget(flat_p, ["shot_blocks", "blocks"])))
        clearances = _to_int(_pstat_val(_pget(flat_p, ["clearances"])))

        pre_p = pre_players.get(pname)
        pre_w = pre_workload.get(pname)
        pre_14d = int(pre_w["mins_14d"]) if pre_w else 0
        live_14d = pre_14d + 45
        proj_ft_14d = pre_14d + 90
        proj_light = "RED_HIGH_RISK" if proj_ft_14d >= 315 else ("AMBER_WATCH" if proj_ft_14d >= 225 else "GREEN_OK")

        starters_out.append({
            "player_name": pname,
            "shirt": sinfo.get("shirtNumber"),
            "line": line,
            "position_id": _to_int(sinfo.get("positionId"), 0),
            "ht_rating": rating_ht,
            "pre_rating_avg_15m": pre_p["rating_avg_15m"] if pre_p else None,
            "rating_delta_vs_15m": round(rating_ht - pre_p["rating_avg_15m"], 2) if (pre_p and pre_p["rating_avg_15m"] > 0) else None,
            "pre_consistency_cv": pre_p["consistency_cv"] if pre_p else None,
            "pre_on_off_npxg_p90": pre_p["on_off_npxg_diff_p90"] if pre_p else None,
            "pre_window_mins": pre_p["window_mins"] if pre_p else 0,
            "xg_1h": round(_to_float(_pstat_val(_pget(flat_p, ["expected_goals", "expected goals (xg)"]))), 2),
            "xa_1h": round(_to_float(_pstat_val(_pget(flat_p, ["expected_assists", "expected assists (xa)"]))), 2),
            "shots_1h": _to_int(_pstat_val(_pget(flat_p, ["total_shots", "total shots"]))),
            "sot_1h": _to_int(_pstat_val(_pget(flat_p, ["shotsontarget", "shots on target"]))),
            "big_chances_missed_1h": _to_int(_pstat_val(_pget(flat_p, ["big_chance_missed_title", "big chances missed"]))),
            "chances_created_1h": _to_int(_pstat_val(_pget(flat_p, ["chances_created", "chances created"]))),
            "touches_1h": _to_int(_pstat_val(_pget(flat_p, ["touches"]))),
            "box_touches_1h": _to_int(_pstat_val(_pget(flat_p, ["touches_opp_box", "touches in opposition box"]))),
            "passes_acc_tot": f"{p_acc}/{p_tot}",
            "pass_acc_pct_1h": round(100.0 * p_acc / max(p_tot, 1), 1) if p_tot > 0 else 0.0,
            "passes_final3rd_1h": _to_int(_pstat_val(_pget(flat_p, ["passes_into_final_third", "passes into final third"]))),
            "long_balls_acc_tot": f"{lb_acc}/{lb_tot}",
            "crosses_acc_tot": f"{cr_acc}/{cr_tot}",
            "dribbles_succ_att": f"{d_succ}/{d_att}",
            "dispossessed_1h": _to_int(_pstat_val(_pget(flat_p, ["dispossessed"]))),
            "dribbled_past_1h": _to_int(_pstat_val(_pget(flat_p, ["dribbled_past", "dribbled past"]))),
            "def_actions_1h": tackles + interc + blocks,
            "tackles_1h": tackles,
            "interceptions_1h": interc,
            "blocks_1h": blocks,
            "clearances_1h": clearances,
            "recoveries_1h": _to_int(_pstat_val(_pget(flat_p, ["recoveries"]))),
            "ground_duels_won_tot": f"{g_w}/{g_t}",
            "aerials_won_tot": f"{a_w}/{a_t}",
            "duels_won_1h": _to_int(_pstat_val(_pget(flat_p, ["duel_won", "duels won"]))),
            "duels_lost_1h": _to_int(_pstat_val(_pget(flat_p, ["duel_lost"]))),
            "fouls_drawn_1h": _to_int(_pstat_val(_pget(flat_p, ["was_fouled", "was fouled"]))),
            "fouls_committed_1h": _to_int(_pstat_val(_pget(flat_p, ["fouls", "fouls committed"]))),
            "gk_saves_1h": _to_int(_pstat_val(_pget(flat_p, ["saves"]))),
            "gk_sweeper_1h": _to_int(_pstat_val(_pget(flat_p, ["keeper_sweeper", "acted as sweeper"]))),
            "pre_14d_mins": pre_14d,
            "live_14d_mins_at_ht": live_14d,
            "projected_ft_14d_mins": proj_ft_14d,
            "projected_ft_load_light": proj_light,
            "missing_stats": _missing_stats(flat_p),
        })

    line_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    starters_out.sort(key=lambda x: (line_order.get(x["line"], 9), -x["ht_rating"]))

    bench_out: List[Dict[str, Any]] = []
    for sub in subs_list:
        pname = str(sub.get("name", ""))
        pre_p = pre_players.get(pname)
        pre_w = pre_workload.get(pname)
        if pre_p:
            bench_out.append({
                "player_name": pname,
                "shirt": sub.get("shirtNumber"),
                "line": pre_p["line"],
                "pre_window_mins": pre_p["window_mins"],
                "pre_rating_avg_15m": pre_p["rating_avg_15m"],
                "pre_on_off_npxg_p90": pre_p["on_off_npxg_diff_p90"],
                "pre_xg_p90": pre_p["gs_weighted_xg_p90"],
                "pre_xa_p90": pre_p["gs_weighted_xa_p90"],
                "pre_chances_created_p90": pre_p["chances_created_p90"],
                "pre_dribbles_succ_p90": pre_p["dribbles_succ_p90"],
                "pre_def_actions_p90": pre_p["def_actions_p90"],
                "pre_14d_mins": int(pre_w["mins_14d"]) if pre_w else 0,
            })
    bench_out.sort(key=lambda x: (-x["pre_rating_avg_15m"], -x["pre_window_mins"]))
    return starters_out, bench_out


def analyze_live_half(
    match_id: int = 5749770,
    home_key: str = "ac_milan",
    away_key: str = "parma",
    raw_path: Optional[Path] = None,
    fetch: bool = False,
    page_url: Optional[str] = None,
) -> Dict[str, Any]:
    path = raw_path or (RAW_DIR / f"match_{match_id}_ht.json")
    if fetch or not path.exists():
        with FotMobFetcher(headless=True) as fetcher:
            data = fetcher.fetch_match_details(match_id, page_url=page_url, force=True)
            if not data:
                raise RuntimeError(f"无法抓取 match_id={match_id} 实时数据")
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))

    rep_h = json.loads((OUT_DIR / f"{home_key}_report.json").read_text(encoding="utf-8"))
    rep_a = json.loads((OUT_DIR / f"{away_key}_report.json").read_text(encoding="utf-8"))
    sim_pre = json.loads((OUT_DIR / f"{home_key}_vs_{away_key}_sim.json").read_text(encoding="utf-8"))

    gen = data["general"]
    hdr = data["header"]
    tid_h = int(gen["homeTeam"]["id"])
    tid_a = int(gen["awayTeam"]["id"])
    teams_hdr = hdr.get("teams", [{}, {}])
    ht_h = _to_int(teams_hdr[0].get("score"), 0)
    ht_a = _to_int(teams_hdr[1].get("score"), 0)

    smap = _flatten_period_stats(data, period="FirstHalf")

    # Filter strictly FirstHalf shots (period == 'FirstHalf' or min <= 45)
    all_shots = data.get("content", {}).get("shotmap", {}).get("shots", []) or []
    fh_shots = [
        s for s in all_shots
        if str(s.get("period", "FirstHalf")) == "FirstHalf" or _to_int(s.get("min"), 99) <= 45
    ]
    pitch_w = 100.0 if (fh_shots and max(_to_float(s.get("y"), 0.0) for s in fh_shots) > 70.0) else 68.0

    shots_h = [s for s in fh_shots if _to_int(s.get("teamId")) == tid_h]
    shots_a = [s for s in fh_shots if _to_int(s.get("teamId")) == tid_a]

    # Pre-match expected 1H xG from Monte Carlo 15-min segments (01-15, 16-30, 31-45+)
    mc_segs = {s["segment"]: s for s in sim_pre["monte_carlo_timeline"]["segments"]}
    pre_1h_exp_h = sum(mc_segs[b]["exp_goals_home"] for b in ("01-15", "16-30", "31-45+"))
    pre_1h_exp_a = sum(mc_segs[b]["exp_goals_away"] for b in ("01-15", "16-30", "31-45+"))
    pre_2h_exp_h = sum(mc_segs[b]["exp_goals_home"] for b in ("46-60", "61-75", "76-90+"))
    pre_2h_exp_a = sum(mc_segs[b]["exp_goals_away"] for b in ("46-60", "61-75", "76-90+"))

    m_home = _extract_team_1h_metrics(smap, shots_h, 0, 1, rep_h["engine1"]["team_engine1"], pre_1h_exp_h)
    m_away = _extract_team_1h_metrics(smap, shots_a, 1, 0, rep_a["engine1"]["team_engine1"], pre_1h_exp_a)

    # Five-channel 1H breakdown (using exact Engine 1 _slice_channel)
    channels_1h: Dict[str, Any] = {}
    for ch in ["Left_Wing", "Left_HalfSpace", "Center", "Right_HalfSpace", "Right_Wing"]:
        ch_h = [s for s in shots_h if _slice_channel(_to_float(s.get("y")), pitch_w) == ch]
        ch_a = [s for s in shots_a if _slice_channel(_to_float(s.get("y")), pitch_w) == ch]
        channels_1h[ch] = {
            "home_shots": len(ch_h),
            "home_npxg": round(sum(_to_float(s.get("expectedGoals")) for s in ch_h if "penalty" not in str(s.get("situation", "")).lower()), 3),
            "away_shots": len(ch_a),
            "away_npxg": round(sum(_to_float(s.get("expectedGoals")) for s in ch_a if "penalty" not in str(s.get("situation", "")).lower()), 3),
        }

    # Shot-by-shot event table
    shot_log = []
    for s in sorted(fh_shots, key=lambda x: (_to_int(x.get("min")), _to_int(x.get("minAdded"), 0))):
        tid = _to_int(s.get("teamId"))
        shot_log.append({
            "minute": _to_int(s.get("min")),
            "added": s.get("minAdded"),
            "team": gen["homeTeam"]["name"] if tid == tid_h else gen["awayTeam"]["name"],
            "player": str(s.get("playerName", "")),
            "xg": round(_to_float(s.get("expectedGoals")), 3),
            "xgot": round(_to_float(s.get("expectedGoalsOnTarget")), 3),
            "situation": str(s.get("situation", "")),
            "shot_type": str(s.get("shotType", "")),
            "inside_box": bool(s.get("isFromInsideBox")),
            "x": round(_to_float(s.get("x")), 2),
            "y": round(_to_float(s.get("y")), 2),
            "channel": _slice_channel(_to_float(s.get("y")), pitch_w),
            "event_type": str(s.get("eventType", "")),
            "is_on_target": bool(s.get("isOnTarget")),
            "is_blocked": bool(s.get("isBlocked")),
            "is_saved_off_line": bool(s.get("isSavedOffLine")),
        })

    # 15-min tempo vs pre-match MC expectation + FotMob momentum
    mom_raw = (data.get("content", {}).get("momentum", {}) or {}).get("main", {}).get("data", []) or []
    fh_mom = [x for x in mom_raw if x.get("value") is not None and float(x.get("minute", 99)) <= 46.0]
    mom_vals = [float(x["value"]) for x in fh_mom if float(x.get("minute", 0)) >= 1.0]

    tempo_1h = []
    for b, lo, hi in [("01-15", 1, 15), ("16-30", 16, 30), ("31-45+", 31, 50)]:
        bh = [s for s in shots_h if lo <= _to_int(s.get("min")) <= hi]
        ba = [s for s in shots_a if lo <= _to_int(s.get("min")) <= hi]
        bm = [float(x["value"]) for x in fh_mom if lo <= float(x.get("minute", 0)) <= hi]
        tempo_1h.append({
            "segment": b,
            "home_shots": len(bh),
            "home_xg": round(sum(_to_float(s.get("expectedGoals")) for s in bh), 3),
            "pre_exp_home_xg": mc_segs[b]["exp_goals_home"],
            "away_shots": len(ba),
            "away_xg": round(sum(_to_float(s.get("expectedGoals")) for s in ba), 3),
            "pre_exp_away_xg": mc_segs[b]["exp_goals_away"],
            "momentum_mean": round(float(np.mean(bm)), 1) if bm else 0.0,
            "momentum_max_home": round(max(bm), 1) if bm else 0.0,
            "momentum_min_away": round(min(bm), 1) if bm else 0.0,
        })

    # Players & bench
    home_starters, home_bench = _extract_players_1h(data, tid_h, "homeTeam", rep_h)
    away_starters, away_bench = _extract_players_1h(data, tid_a, "awayTeam", rep_a)

    # Engine 2 live physical drain
    duel_density_1h = m_home["duels_won"] + m_away["duels_won"] + m_home["def_actions"] + m_away["def_actions"]

    # Conditional 2nd-Half Dixon-Coles + 100k MC Update from HT Score (ht_h, ht_a)
    # Model A: Pure Pre-Match Prior Conditional on HT Score
    lam_h_prior_2h = pre_2h_exp_h
    lam_a_prior_2h = pre_2h_exp_a

    # Model B: Bayesian Live-Updated 2H Posterior
    # Bayesian shrinkage: 80% structural prior (k_half=4) + 20% observed 1H NPxG ratio (1 half)
    obs_ratio_h = m_home["npxg"] / max(pre_1h_exp_h, 0.10)
    obs_ratio_a = m_away["npxg"] / max(pre_1h_exp_a, 0.10)
    bayes_mult_h = 0.80 * 1.0 + 0.20 * min(max(obs_ratio_h, 0.4), 1.6)
    bayes_mult_a = 0.80 * 1.0 + 0.20 * min(max(obs_ratio_a, 0.4), 1.6)

    # Engine 2 low-possession exhaustion multiplier (<38% possession + 27 clearances)
    exh_mult_h = 1.05 if m_away["low_possession_exhaustion_flag"] else 1.00
    exh_mult_a = 0.95 if m_away["low_possession_exhaustion_flag"] else 1.00

    lam_h_post_2h = lam_h_prior_2h * bayes_mult_h * exh_mult_h
    lam_a_post_2h = lam_a_prior_2h * bayes_mult_a * exh_mult_a

    # Scenarios (consistent with matchup_sim.py 0.78 low-block / 1.25 breakthrough)
    lam_h_sc1, lam_a_sc1 = lam_h_post_2h * 0.78, lam_a_post_2h * 1.15  # Parma low-block holds + Bernabe/Toure counter
    lam_h_sc2, lam_a_sc2 = lam_h_post_2h * 1.25, lam_a_post_2h * 1.05  # Milan breaks lock before 65'

    grid_prior = _dixon_coles_grid(lam_h_prior_2h, lam_a_prior_2h, rho=-0.08)
    grid_post = _dixon_coles_grid(lam_h_post_2h, lam_a_post_2h, rho=-0.08)
    grid_sc1 = _dixon_coles_grid(lam_h_sc1, lam_a_sc1, rho=-0.08)
    grid_sc2 = _dixon_coles_grid(lam_h_sc2, lam_a_sc2, rho=-0.08)

    w2h_h = np.array([mc_segs[b]["exp_goals_home"] for b in ("46-60", "61-75", "76-90+")], dtype=float)
    w2h_a = np.array([mc_segs[b]["exp_goals_away"] for b in ("46-60", "61-75", "76-90+")], dtype=float)
    mc_2h = _mc_second_half(lam_h_post_2h, lam_a_post_2h, w2h_h, w2h_a, ht_h=ht_h, ht_a=ht_a)

    lu = data.get("content", {}).get("lineup", {}) or {}
    st = hdr.get("status", {}) or {}

    report = {
        "provenance": {
            "match_id": match_id,
            "fixture": f"{gen['homeTeam']['name']} (H) vs {gen['awayTeam']['name']} (A)",
            "competition": f"{gen.get('leagueName')} Round {gen.get('matchRound')}",
            "kickoff_utc": gen.get("matchTimeUTCDate"),
            "halfs_cet_from_fotmob": st.get("halfs"),
            "status_short": (st.get("liveTime") or {}).get("short"),
            "status_long": (st.get("liveTime") or {}).get("long"),
            "score_ht": f"{ht_h}-{ht_a}",
            "period_analyzed": "FirstHalf (45+1')",
            "snapshot_generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "home_formation": (lu.get("homeTeam") or {}).get("formation"),
            "away_formation": (lu.get("awayTeam") or {}).get("formation"),
            "home_team_ht_rating": (lu.get("homeTeam") or {}).get("rating"),
            "away_team_ht_rating": (lu.get("awayTeam") or {}).get("rating"),
            "pitch_width_detected": pitch_w,
            "live_xgot_note": _live_data_note(shot_log),
            "unavailable_home": [
                {"name": u.get("name"), "type": (u.get("unavailability") or {}).get("type"), "return": (u.get("unavailability") or {}).get("expectedReturn")}
                for u in ((lu.get("homeTeam") or {}).get("unavailable") or [])
            ],
            "unavailable_away": [
                {"name": u.get("name"), "type": (u.get("unavailability") or {}).get("type"), "return": (u.get("unavailability") or {}).get("expectedReturn")}
                for u in ((lu.get("awayTeam") or {}).get("unavailable") or [])
            ],
            "pre_match_baselines_used": [
                f"outputs/{home_key}_report.json (15 finished matches, 0 imputed)",
                f"outputs/{away_key}_report.json (15 finished matches, 0 imputed)",
                f"outputs/{home_key}_vs_{away_key}_sim.json",
            ],
        },
        "engine1_live_1h_team_funnel": {
            home_key: m_home,
            away_key: m_away,
            "five_channels_1h": channels_1h,
            "shot_by_shot_1h": shot_log,
            "tempo_15min_1h": tempo_1h,
            "momentum_summary_1h": {
                "minutes_tracked": len(mom_vals),
                "mean_value": round(float(np.mean(mom_vals)), 1) if mom_vals else 0.0,
                "home_dominant_mins": sum(1 for v in mom_vals if v > 0),
                "away_dominant_mins": sum(1 for v in mom_vals if v < 0),
                "neutral_mins": sum(1 for v in mom_vals if v == 0),
                "home_peak": round(max(mom_vals), 1) if mom_vals else 0.0,
                "away_peak": round(min(mom_vals), 1) if mom_vals else 0.0,
            },
        },
        "engine1_live_1h_players_4lines": {
            home_key: {
                "starters": home_starters,
                "bench_ammo": home_bench,
                "bench_coverage": _bench_coverage(data, "homeTeam", home_bench),
            },
            away_key: {
                "starters": away_starters,
                "bench_ammo": away_bench,
                "bench_coverage": _bench_coverage(data, "awayTeam", away_bench),
            },
        },
        "engine2_live_fatigue_and_2h_sim": {
            "live_1h_physical_drain": {
                "duel_event_density_1h": duel_density_1h,
                "duel_event_density_90m_pace": duel_density_1h * 2,
                "pre_match_prev_density_home": rep_h["engine2"]["prev_match_drain"]["prev_duel_event_density"],
                "pre_match_prev_density_away": rep_a["engine2"]["prev_match_drain"]["prev_duel_event_density"],
                "home_low_possession_exhaustion": m_home["low_possession_exhaustion_flag"],
                "away_low_possession_exhaustion": m_away["low_possession_exhaustion_flag"],
                "away_clearances_1h": m_away["clearances"],
                "home_rest_hours_pre": rep_h["engine2"]["upcoming_schedule"].get("rest_hours_before_next_match"),
                "away_rest_hours_pre": rep_a["engine2"]["upcoming_schedule"].get("rest_hours_before_next_match"),
                "rest_diff_home_minus_away_hours": rep_h["engine2"]["upcoming_schedule"].get("rest_diff_vs_opponent_hours"),
            },
            "second_half_model_inputs": {
                "ht_score": [ht_h, ht_a],
                "pre_match_full_probs_1x2_pct": sim_pre["model_2_dual_engine_main"]["probs_1x2_pct"],
                "pre_match_2h_prior_lambdas": [round(lam_h_prior_2h, 3), round(lam_a_prior_2h, 3)],
                "observed_1h_npxg_vs_pre_exp_ratio": [round(obs_ratio_h, 3), round(obs_ratio_a, 3)],
                "bayesian_shrinkage_mult_k4": [round(bayes_mult_h, 3), round(bayes_mult_a, 3)],
                "engine2_low_poss_exhaustion_mult": [exh_mult_h, exh_mult_a],
                "posterior_2h_lambdas": [round(lam_h_post_2h, 3), round(lam_a_post_2h, 3)],
            },
            "model_a_prior_conditional_0_0_ht": _summarize_2h_grid(grid_prior, lam_h_prior_2h, lam_a_prior_2h, ht_h, ht_a),
            "model_b_bayesian_live_posterior": _summarize_2h_grid(grid_post, lam_h_post_2h, lam_a_post_2h, ht_h, ht_a),
            "scenario_1_lowblock_plus_counter": _summarize_2h_grid(grid_sc1, lam_h_sc1, lam_a_sc1, ht_h, ht_a),
            "scenario_2_milan_breaks_lock_early": _summarize_2h_grid(grid_sc2, lam_h_sc2, lam_a_sc2, ht_h, ht_a),
            "monte_carlo_2h_timeline": mc_2h,
        },
        "manual_gate_reminder": "第10项人工一票否决闸门（中场更衣室情绪、球员隐藏轻伤/抽筋体感、主帅临场变阵意图、裁判下半场尺度漂移）严禁入模，须结合直播画面与边线动态人工核验。",
    }

    out_file = OUT_DIR / f"{home_key}_vs_{away_key}_ht_20261206.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Football Quant V2.1 Live Halftime Analyzer")
    ap.add_argument("--match-id", type=int, default=5749770)
    ap.add_argument("--home", default="ac_milan")
    ap.add_argument("--away", default="parma")
    ap.add_argument("--raw-path", type=str, default=None)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--page-url", type=str, default=None)
    args = ap.parse_args()
    res = analyze_live_half(
        match_id=args.match_id,
        home_key=args.home,
        away_key=args.away,
        raw_path=Path(args.raw_path) if args.raw_path else None,
        fetch=args.fetch,
        page_url=args.page_url,
    )
    print(f"✅ 实时半场双引擎报告已生成：outputs/{args.home}_vs_{args.away}_ht_20261206.json")
    print(json.dumps({
        "score_ht": res["provenance"]["score_ht"],
        "home_1h_xg": res["engine1_live_1h_team_funnel"][args.home]["npxg"],
        "away_1h_xg": res["engine1_live_1h_team_funnel"][args.away]["npxg"],
        "posterior_1x2": res["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]["probs_1x2_pct"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
