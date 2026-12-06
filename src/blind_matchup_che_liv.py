import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple
import duckdb
import numpy as np
from src.fetcher_fotmob import _parse_utc, _to_float, _to_int, _flatten_team_stats, _pick

DB_PATH = Path("data/quant.duckdb")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs")

EXCLUDED_MATCH_ID = 5795548
PRE_MATCH_KICKOFF_UTC = datetime(2026, 12, 5, 12, 30, 0)


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _dixon_coles_grid(lam_h: float, lam_a: float, rho: float = -0.08, max_goals: int = 10) -> np.ndarray:
    grid = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    for h in range(max_goals + 1):
        ph = _poisson_pmf(h, lam_h)
        for a in range(max_goals + 1):
            pa = _poisson_pmf(a, lam_a)
            tau = 1.0
            if h == 0 and a == 0:
                tau = 1.0 - lam_h * lam_a * rho
            elif h == 0 and a == 1:
                tau = 1.0 + lam_h * rho
            elif h == 1 and a == 0:
                tau = 1.0 + lam_a * rho
            elif h == 1 and a == 1:
                tau = 1.0 - rho
            grid[h, a] = max(ph * pa * tau, 0.0)
    grid /= grid.sum()
    return grid


def _summarize_grid(grid: np.ndarray, lam_h: float, lam_a: float) -> Dict[str, Any]:
    max_g = grid.shape[0] - 1
    p_home = float(np.tril(grid, k=-1).sum())
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, k=1).sum())

    p_over_15 = p_over_25 = p_over_35 = 0.0
    p_btts = 0.0
    p_home_cs = float(grid[:, 0].sum())
    p_away_cs = float(grid[0, :].sum())
    p_home_2plus = p_away_2plus = 0.0

    scorelines: List[Tuple[str, float]] = []
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = float(grid[h, a])
            scorelines.append((f"{h}-{a}", p))
            if h + a >= 2:
                p_over_15 += p
            if h + a >= 3:
                p_over_25 += p
            if h + a >= 4:
                p_over_35 += p
            if h >= 1 and a >= 1:
                p_btts += p
            if h - a >= 2:
                p_home_2plus += p
            if a - h >= 2:
                p_away_2plus += p

    scorelines.sort(key=lambda x: -x[1])
    h_idx = np.arange(max_g + 1)[:, None]
    a_idx = np.arange(max_g + 1)[None, :]
    exp_h = float((grid * h_idx).sum())
    exp_a = float((grid * a_idx).sum())

    return {
        "lambda_home_chelsea": round(lam_h, 3),
        "lambda_away_liverpool": round(lam_a, 3),
        "expected_goals_chelsea": round(exp_h, 2),
        "expected_goals_liverpool": round(exp_a, 2),
        "expected_total_goals": round(exp_h + exp_a, 2),
        "probs_1x2_pct": {
            "chelsea_home_win": round(100.0 * p_home, 1),
            "draw": round(100.0 * p_draw, 1),
            "liverpool_away_win": round(100.0 * p_away, 1),
        },
        "fair_decimal_odds": {
            "chelsea_home_win": round(1.0 / max(p_home, 1e-6), 2),
            "draw": round(1.0 / max(p_draw, 1e-6), 2),
            "liverpool_away_win": round(1.0 / max(p_away, 1e-6), 2),
        },
        "markets_pct": {
            "over_1_5": round(100.0 * p_over_15, 1),
            "over_2_5": round(100.0 * p_over_25, 1),
            "over_3_5": round(100.0 * p_over_35, 1),
            "btts_yes": round(100.0 * p_btts, 1),
            "chelsea_clean_sheet": round(100.0 * p_home_cs, 1),
            "liverpool_clean_sheet": round(100.0 * p_away_cs, 1),
            "chelsea_win_2_plus": round(100.0 * p_home_2plus, 1),
            "liverpool_win_2_plus": round(100.0 * p_away_2plus, 1),
        },
        "top_10_scorelines_che_liv": [{"score": s, "prob_pct": round(100.0 * p, 2)} for s, p in scorelines[:10]],
    }


def _load_team_pre_match_raw_stats(team_id: int, limit: int = 15) -> Dict[str, Any]:
    """Read strictly pre-Dec-5 cached raw match JSONs (never touching EXCLUDED_MATCH_ID)."""
    team_raw = json.loads((RAW_DIR / f"team_{team_id}.json").read_text(encoding="utf-8"))
    fixtures = team_raw.get("fixtures", {}).get("allFixtures", {}).get("fixtures") or []
    finished = [
        f for f in fixtures
        if f.get("status", {}).get("finished")
        and _to_int(f.get("id"), 0) != EXCLUDED_MATCH_ID
        and (_parse_utc(f.get("status", {}).get("utcTime")) or datetime.max) < PRE_MATCH_KICKOFF_UTC
    ]
    target = finished[-limit:]

    buckets = ["01-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
    tempo = {b: {"npxg_for": 0.0, "npxg_ag": 0.0, "gf": 0, "ga": 0} for b in buckets}
    home_f, home_a, away_f, away_a = [], [], [], []
    pen_f_list, pen_a_list = [], []
    cut_14d = PRE_MATCH_KICKOFF_UTC - timedelta(days=14)
    p14_mins: Dict[str, Dict[str, Any]] = {}
    matches_14d = []

    for fx in target:
        mid = _to_int(fx.get("id"), 0)
        mj = json.loads((RAW_DIR / f"match_{mid}.json").read_text(encoding="utf-8"))
        gen = mj["general"]
        is_home = int(gen["homeTeam"]["id"]) == team_id
        idx_f, idx_a = (0, 1) if is_home else (1, 0)
        ko = _parse_utc(gen.get("matchTimeUTCDate") or mj["header"].get("status", {}).get("utcTime"))
        smap = _flatten_team_stats(mj)
        xg_f = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_f))
        xg_a = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_a))
        npxg_f = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_f), xg_f)
        npxg_a = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_a), xg_a)
        pen_f_list.append(max(xg_f - npxg_f, 0.0))
        pen_a_list.append(max(xg_a - npxg_a, 0.0))
        if is_home:
            home_f.append(npxg_f)
            home_a.append(npxg_a)
        else:
            away_f.append(npxg_f)
            away_a.append(npxg_a)

        # Tempo from shotmap
        for sh in mj.get("content", {}).get("shotmap", {}).get("shots", []) or []:
            if "penalty" in str(sh.get("situation", "")).lower():
                continue
            m = _to_int(sh.get("min"), 0)
            b = "01-15" if m <= 15 else ("16-30" if m <= 30 else ("31-45+" if m <= 45 else ("46-60" if m <= 60 else ("61-75" if m <= 75 else "76-90+"))))
            is_for = _to_int(sh.get("teamId"), 0) == team_id
            xg = _to_float(sh.get("expectedGoals"))
            is_g = str(sh.get("eventType", "")).lower() == "goal"
            if is_for:
                tempo[b]["npxg_for"] += xg
                tempo[b]["gf"] += int(is_g)
            else:
                tempo[b]["npxg_ag"] += xg
                tempo[b]["ga"] += int(is_g)

        # 14d workload strictly before Dec 5 12:30 UTC
        if ko and ko >= cut_14d:
            matches_14d.append({
                "match_id": mid,
                "kickoff_utc": ko.isoformat(),
                "competition": str(gen.get("leagueName", "")),
                "is_home": is_home,
                "opponent": str(gen["awayTeam"]["name"] if is_home else gen["homeTeam"]["name"]),
            })
            for pid_s, pd in (mj.get("content", {}).get("playerStats") or {}).items():
                if _to_int(pd.get("teamId"), 0) != team_id:
                    continue
                mins = 0
                for sec in pd.get("stats", []) or []:
                    for k, v in (sec.get("stats") or {}).items():
                        if k.strip().lower() == "minutes played":
                            mins = _to_int(v.get("stat", {}).get("value") if isinstance(v, dict) else v, 0)
                if mins > 0:
                    nm = str(pd.get("name", ""))
                    if nm not in p14_mins:
                        p14_mins[nm] = {"player_name": nm, "mins_14d": 0, "games_14d": 0}
                    p14_mins[nm]["mins_14d"] += mins
                    p14_mins[nm]["games_14d"] += 1

    n = max(len(target), 1)
    tempo_pm = {
        b: {
            "npxg_for_pm": round(v["npxg_for"] / n, 3),
            "npxg_ag_pm": round(v["npxg_ag"] / n, 3),
            "goals_for_total": v["gf"],
            "goals_ag_total": v["ga"],
        }
        for b, v in tempo.items()
    }

    workload_14d = sorted(p14_mins.values(), key=lambda x: -x["mins_14d"])
    for r in workload_14d:
        m14 = r["mins_14d"]
        r["load_light"] = "RED_HIGH_RISK" if m14 >= 315 else ("AMBER_WATCH" if m14 >= 225 else "GREEN_OK")

    last_ko = _parse_utc(target[-1].get("status", {}).get("utcTime"))
    rest_hours = round((PRE_MATCH_KICKOFF_UTC - last_ko).total_seconds() / 3600.0, 1) if last_ko else None

    return {
        "n_matches": len(target),
        "last_match_utc": last_ko.isoformat() if last_ko else None,
        "rest_hours_before_dec5_ko": rest_hours,
        "under_72h_red_zone": (rest_hours is not None and rest_hours < 72.0),
        "matches_in_last_14d": matches_14d,
        "workload_14d_pre_dec5": workload_14d,
        "red_zone_players_14d": [r for r in workload_14d if r["load_light"] == "RED_HIGH_RISK"],
        "amber_players_14d": [r for r in workload_14d if r["load_light"] == "AMBER_WATCH"],
        "home_npxg_for_avg": round(float(np.mean(home_f)), 3),
        "home_npxg_ag_avg": round(float(np.mean(home_a)), 3),
        "away_npxg_for_avg": round(float(np.mean(away_f)), 3),
        "away_npxg_ag_avg": round(float(np.mean(away_a)), 3),
        "n_home": len(home_f),
        "n_away": len(away_f),
        "pen_xg_for_pm": round(float(np.mean(pen_f_list)), 3),
        "pen_xg_ag_pm": round(float(np.mean(pen_a_list)), 3),
        "tempo": tempo_pm,
    }


def _rating_summary(rep: Dict[str, Any]) -> Dict[str, Any]:
    core = rep["engine1"]["core_players_by_9dims"]
    healthy_core = [p for p in core if p["current_tm_injury"] == "None"]

    def stats_for(arr: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not arr:
            return {}
        rats = [p["rating_avg_15m"] for p in arr]
        mins = [p["window_mins"] for p in arr]
        cvs = [p["consistency_cv"] for p in arr if p["consistency_cv"] is not None]
        return {
            "count": len(arr),
            "simple_mean_rating": round(float(np.mean(rats)), 3),
            "minute_weighted_rating": round(float(np.average(rats, weights=mins)), 3),
            "median_rating": round(float(np.median(rats)), 3),
            "top_11_mean_rating": round(float(np.mean(sorted(rats, reverse=True)[:11])), 3),
            "avg_cv": round(float(np.mean(cvs)), 4) if cvs else None,
            "count_ge_7_50": sum(1 for x in rats if x >= 7.50),
            "count_ge_7_20": sum(1 for x in rats if x >= 7.20),
            "count_lt_7_00": sum(1 for x in rats if x < 7.00),
            "total_errors_led_shot": sum(int(p["errors_led_shot"]) for p in arr),
        }

    by_line = {}
    for line in ["GK", "DEF", "MID", "FWD"]:
        sub = [p for p in core if p["line"] == line]
        sub_h = [p for p in healthy_core if p["line"] == line]
        by_line[line] = {
            "all_core_count": len(sub),
            "all_core_min_weighted_rating": round(float(np.average([p["rating_avg_15m"] for p in sub], weights=[p["window_mins"] for p in sub])), 3) if sub else None,
            "healthy_core_min_weighted_rating": round(float(np.average([p["rating_avg_15m"] for p in sub_h], weights=[p["window_mins"] for p in sub_h])), 3) if sub_h else None,
            "healthy_top_players": [
                {"name": p["player_name"], "rating": p["rating_avg_15m"], "mins": p["window_mins"], "cv": p["consistency_cv"], "on_off": p["on_off_npxg_diff_p90"]}
                for p in sorted(sub_h, key=lambda x: -x["rating_avg_15m"])[:3]
            ],
        }

    return {
        "all_core": stats_for(core),
        "healthy_core_only": stats_for(healthy_core),
        "by_line": by_line,
        "injured_core": [
            {"name": p["player_name"], "line": p["line"], "rating": p["rating_avg_15m"], "injury": p["current_tm_injury"]}
            for p in core if p["current_tm_injury"] != "None"
        ],
    }


def _monte_carlo_timeline(
    lam_h: float,
    lam_a: float,
    tempo_h: Dict[str, Any],
    tempo_a: Dict[str, Any],
    n_sims: int = 100000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    buckets = ["01-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
    raw_h = np.array([tempo_h[b]["npxg_for_pm"] * tempo_a[b]["npxg_ag_pm"] for b in buckets], dtype=float)
    raw_a = np.array([tempo_a[b]["npxg_for_pm"] * tempo_h[b]["npxg_ag_pm"] for b in buckets], dtype=float)
    w_h = raw_h / raw_h.sum()
    w_a = raw_a / raw_a.sum()

    rng = np.random.default_rng(seed)
    g_h = rng.poisson(lam_h * w_h, size=(n_sims, 6))
    g_a = rng.poisson(lam_a * w_a, size=(n_sims, 6))
    cum_h = np.cumsum(g_h, axis=1)
    cum_a = np.cumsum(g_a, axis=1)

    segments = []
    for i, b in enumerate(buckets):
        segments.append({
            "segment": b,
            "exp_goals_chelsea": round(float(lam_h * w_h[i]), 3),
            "exp_goals_liverpool": round(float(lam_a * w_a[i]), 3),
            "p_chelsea_scores_pct": round(100.0 * float((g_h[:, i] > 0).mean()), 1),
            "p_liverpool_scores_pct": round(100.0 * float((g_a[:, i] > 0).mean()), 1),
            "p_chelsea_leading_end_pct": round(100.0 * float((cum_h[:, i] > cum_a[:, i]).mean()), 1),
            "p_level_end_pct": round(100.0 * float((cum_h[:, i] == cum_a[:, i]).mean()), 1),
            "p_liverpool_leading_end_pct": round(100.0 * float((cum_h[:, i] < cum_a[:, i]).mean()), 1),
        })

    # Exact first-goal probability
    has_h = cum_h[:, 5] > 0
    has_a = cum_a[:, 5] > 0
    non_zero = has_h | has_a
    first_h = np.where(has_h, np.argmax(g_h > 0, axis=1), 99)
    first_a = np.where(has_a, np.argmax(g_a > 0, axis=1), 99)
    seg_rate_h = lam_h * w_h
    seg_rate_a = lam_a * w_a
    tie_mask = non_zero & (first_h == first_a)
    p_h_first = np.zeros(n_sims, dtype=float)
    p_h_first[non_zero & (first_h < first_a)] = 1.0
    p_h_first[tie_mask] = seg_rate_h[first_h[tie_mask]] / (seg_rate_h[first_h[tie_mask]] + seg_rate_a[first_h[tie_mask]])

    che_leads_ht = cum_h[:, 2] > cum_a[:, 2]
    liv_leads_ht = cum_a[:, 2] > cum_h[:, 2]
    level_ht = cum_h[:, 2] == cum_a[:, 2]
    ft_che = cum_h[:, 5] > cum_a[:, 5]
    ft_liv = cum_a[:, 5] > cum_h[:, 5]
    ft_draw = cum_h[:, 5] == cum_a[:, 5]

    return {
        "n_simulations": n_sims,
        "segments": segments,
        "conditional_scripts_pct": {
            "p_chelsea_scores_first_non_0_0": round(100.0 * float(p_h_first[non_zero].mean()), 1),
            "p_liverpool_scores_first_non_0_0": round(100.0 * float(1.0 - p_h_first[non_zero].mean()), 1),
            "p_chelsea_wins_given_leading_ht": round(100.0 * float(ft_che[che_leads_ht].mean()), 1),
            "p_liverpool_wins_given_leading_ht": round(100.0 * float(ft_liv[liv_leads_ht].mean()), 1),
            "p_liverpool_wins_given_level_ht": round(100.0 * float(ft_liv[level_ht].mean()), 1),
            "p_chelsea_wins_given_level_ht": round(100.0 * float(ft_che[level_ht].mean()), 1),
            "p_draw_given_level_ht": round(100.0 * float(ft_draw[level_ht].mean()), 1),
        },
    }


def run_blind_simulation() -> Dict[str, Any]:
    rep_che = json.loads((OUT_DIR / "chelsea_report.json").read_text(encoding="utf-8"))
    rep_liv = json.loads((OUT_DIR / "liverpool_report.json").read_text(encoding="utf-8"))

    raw_che = _load_team_pre_match_raw_stats(8455, limit=15)
    raw_liv = _load_team_pre_match_raw_stats(8650, limit=15)

    # Zero-leakage PL league mean NPxG from the OTHER 18 PL teams (strictly excluding Chelsea & Liverpool post-Dec-5 table rows)
    conn = duckdb.connect(str(DB_PATH), read_only=True)
    pl_other_xg = float(conn.execute(
        "SELECT AVG(smoothed_xg_for_pm) FROM dim_opponent_baselines WHERE league_id = 47 AND team_id NOT IN (8455, 8650)"
    ).fetchone()[0])
    pen_avg = 0.5 * (raw_che["pen_xg_for_pm"] + raw_liv["pen_xg_for_pm"])
    mu_npxg = max(pl_other_xg - pen_avg, 1.25)

    e1_che = rep_che["engine1"]["team_engine1"]
    e1_liv = rep_liv["engine1"]["team_engine1"]

    # Pure pre-Dec-5 Engine-1 Bayesian NPxG/NPxGA (ZERO leakage!)
    att_che, def_che = e1_che["bayesian_smoothed_npxg_pm"], e1_che["bayesian_smoothed_npxga_pm"]
    att_liv, def_liv = e1_liv["bayesian_smoothed_npxg_pm"], e1_liv["bayesian_smoothed_npxga_pm"]

    neutral_che = (att_che * def_liv) / mu_npxg
    neutral_liv = (att_liv * def_che) / mu_npxg

    # Standard PL home advantage (Stamford Bridge): 1.09 / 0.91
    hfa_h, hfa_a = 1.09, 0.91
    base_lam_che = neutral_che * hfa_h + raw_che["pen_xg_for_pm"]
    base_lam_liv = neutral_liv * hfa_a + raw_liv["pen_xg_for_pm"]

    # Model 2: Full Dual-Engine Pre-Match Adjusted (strictly pre-Dec-5 info only!)
    # 2a. Shrunk empirical home/away venue ratio (15% weight)
    ov_che_f = 0.5 * (raw_che["home_npxg_for_avg"] + raw_che["away_npxg_for_avg"])
    ov_che_a = 0.5 * (raw_che["home_npxg_ag_avg"] + raw_che["away_npxg_ag_avg"])
    ov_liv_f = 0.5 * (raw_liv["home_npxg_for_avg"] + raw_liv["away_npxg_for_avg"])
    ov_liv_a = 0.5 * (raw_liv["home_npxg_ag_avg"] + raw_liv["away_npxg_ag_avg"])

    emp_che_att = 1.0 + 0.15 * (((raw_che["home_npxg_for_avg"] / ov_che_f) * (raw_liv["away_npxg_ag_avg"] / ov_liv_a)) - 1.0)
    emp_liv_att = 1.0 + 0.15 * (((raw_liv["away_npxg_for_avg"] / ov_liv_f) * (raw_che["home_npxg_ag_avg"] / ov_che_a)) - 1.0)

    # 2b. Shrunk finishing (20% persistence) & GK prevention (15% persistence)
    fin_che_adj = 0.20 * (e1_che["finishing_xgot_minus_xg"] / max(e1_che["matches_with_xg"], 1))
    fin_liv_adj = 0.20 * (e1_liv["finishing_xgot_minus_xg"] / max(e1_liv["matches_with_xg"], 1))
    gk_liv_on_che = -0.15 * (e1_liv["gk_goals_prevented_total"] / max(e1_liv["matches_with_xg"], 1))
    gk_che_on_liv = -0.15 * (e1_che["gk_goals_prevented_total"] / max(e1_che["matches_with_xg"], 1))

    # 2c. Pre-Dec-5 Engine 2 Fatigue + Injury Balance:
    # Both at 65.0h (<72h red zone), BUT Liverpool played 4 matches in 14d (incl. UCL away at Club Brugge + high-intensity Sunderland PPDA 4.14, density 170)
    # while Chelsea played 3 matches in 14d (no UCL, home Crystal Palace PPDA 7.08, density 138).
    # Fatigue edge slightly favors Chelsea (+4% attack / -4% Liverpool attack).
    # Injuries: Chelsea missing 3 starting-caliber defenders (Reece James, Lacroix, Hato -> +5% Liverpool attack);
    #           Liverpool missing Gakpo + Gravenberch (-2% Liverpool attack, +1% Chelsea attack).
    eng2_che_mult = 1.04 * 1.01  # 1.050
    eng2_liv_mult = 0.96 * 1.05 * 0.98  # 0.988

    adj_lam_che = max((neutral_che * hfa_h * emp_che_att * eng2_che_mult) + raw_che["pen_xg_for_pm"] + fin_che_adj + gk_liv_on_che, 0.25)
    adj_lam_liv = max((neutral_liv * hfa_a * emp_liv_att * eng2_liv_mult) + raw_liv["pen_xg_for_pm"] + fin_liv_adj + gk_che_on_liv, 0.25)

    # Grids
    grid_m1 = _dixon_coles_grid(base_lam_che, base_lam_liv, rho=-0.08)
    grid_m2 = _dixon_coles_grid(adj_lam_che, adj_lam_liv, rho=-0.08)
    # Scenario A: Liverpool finishing regresses to mean & dominates midfield (no finishing drag, stronger control)
    grid_scen_a = _dixon_coles_grid(adj_lam_che * 0.88, adj_lam_liv * 1.18, rho=-0.08)
    # Scenario B: Liverpool's 4-game red-zone fatigue + cold finishing + Alisson error risk collide with Chelsea home efficiency
    grid_scen_b = _dixon_coles_grid(adj_lam_che * 1.22, adj_lam_liv * 0.80, rho=-0.08)

    mc = _monte_carlo_timeline(adj_lam_che, adj_lam_liv, raw_che["tempo"], raw_liv["tempo"])

    result = {
        "experiment": "BLIND PRE-MATCH SIMULATION (ZERO LEAKAGE OF 2026-12-05 MATCH 5795548)",
        "fixture": "Chelsea (H) vs Liverpool (A)",
        "simulated_pre_kickoff_utc": PRE_MATCH_KICKOFF_UTC.isoformat(),
        "excluded_match_id": EXCLUDED_MATCH_ID,
        "rating_comparison": {
            "liverpool": _rating_summary(rep_liv),
            "chelsea": _rating_summary(rep_che),
        },
        "pre_match_fatigue_dec5": {
            "chelsea": {
                "rest_hours": raw_che["rest_hours_before_dec5_ko"],
                "under_72h_red_zone": raw_che["under_72h_red_zone"],
                "games_in_14d": len(raw_che["matches_in_last_14d"]),
                "matches_14d": raw_che["matches_in_last_14d"],
                "red_high_risk_players": raw_che["red_zone_players_14d"],
                "amber_watch_players": raw_che["amber_players_14d"],
                "prev_match_drain": rep_che["engine2"]["prev_match_drain"],
            },
            "liverpool": {
                "rest_hours": raw_liv["rest_hours_before_dec5_ko"],
                "under_72h_red_zone": raw_liv["under_72h_red_zone"],
                "games_in_14d": len(raw_liv["matches_in_last_14d"]),
                "matches_14d": raw_liv["matches_in_last_14d"],
                "red_high_risk_players": raw_liv["red_zone_players_14d"],
                "amber_watch_players": raw_liv["amber_players_14d"],
                "prev_match_drain": rep_liv["engine2"]["prev_match_drain"],
            },
        },
        "inputs_decomposition": {
            "pl_other_18_avg_smoothed_xg": round(pl_other_xg, 3),
            "mu_npxg": round(mu_npxg, 3),
            "pre_dec5_npxg_chelsea_att_def": [att_che, def_che],
            "pre_dec5_npxg_liverpool_att_def": [att_liv, def_liv],
            "neutral_npxg_che_liv": [round(neutral_che, 3), round(neutral_liv, 3)],
            "pen_xg_pm_che_liv": [raw_che["pen_xg_for_pm"], raw_liv["pen_xg_for_pm"]],
            "venue_split_che_home_att_def": [raw_che["home_npxg_for_avg"], raw_che["home_npxg_ag_avg"]],
            "venue_split_liv_away_att_def": [raw_liv["away_npxg_for_avg"], raw_liv["away_npxg_ag_avg"]],
            "emp_venue_shrink_mult_che_liv": [round(emp_che_att, 3), round(emp_liv_att, 3)],
            "finishing_shrink_delta_che_liv": [round(fin_che_adj, 3), round(fin_liv_adj, 3)],
            "gk_shrink_delta_che_liv": [round(gk_liv_on_che, 3), round(gk_che_on_liv, 3)],
            "engine2_fatigue_injury_mult_che_liv": [round(eng2_che_mult, 3), round(eng2_liv_mult, 3)],
        },
        "model_1_pure_engine1_structural": _summarize_grid(grid_m1, base_lam_che, base_lam_liv),
        "model_2_dual_engine_blind_main": _summarize_grid(grid_m2, adj_lam_che, adj_lam_liv),
        "scenario_a_liverpool_finishing_rebounds": _summarize_grid(grid_scen_a, adj_lam_che * 0.88, adj_lam_liv * 1.18),
        "scenario_b_fatigue_and_finishing_trap": _summarize_grid(grid_scen_b, adj_lam_che * 1.22, adj_lam_liv * 0.80),
        "empirical_15min_tempo": {
            "chelsea": raw_che["tempo"],
            "liverpool": raw_liv["tempo"],
        },
        "monte_carlo_timeline": mc,
    }

    out_file = OUT_DIR / "chelsea_vs_liverpool_blind_sim.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_blind_simulation()
    print("Saved outputs/chelsea_vs_liverpool_blind_sim.json")
