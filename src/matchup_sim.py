from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple
import numpy as np

if TYPE_CHECKING:
    import duckdb

DB_PATH = Path("data/quant.duckdb")
OUT_DIR = Path("outputs")


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _dixon_coles_grid(lam_h: float, lam_a: float, rho: float = -0.08, max_goals: int = 10) -> np.ndarray:
    """Exact Dixon-Coles adjusted bivariate Poisson scoreline probability matrix."""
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

    # Totals, BTTS, Clean sheets, Handicaps
    p_over_15 = p_over_25 = p_over_35 = 0.0
    p_btts = 0.0
    p_home_cs = float(grid[:, 0].sum())
    p_away_cs = float(grid[0, :].sum())
    p_home_win_2plus = 0.0
    p_home_win_by_1 = 0.0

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
                p_home_win_2plus += p
            if h - a == 1:
                p_home_win_by_1 += p

    scorelines.sort(key=lambda x: -x[1])
    top_scores = [{"score": s, "prob_pct": round(100.0 * p, 2)} for s, p in scorelines[:10]]

    # Expected goals from normalized DC grid
    h_idx = np.arange(max_g + 1)[:, None]
    a_idx = np.arange(max_g + 1)[None, :]
    exp_h = float((grid * h_idx).sum())
    exp_a = float((grid * a_idx).sum())

    return {
        "lambda_home": round(lam_h, 3),
        "lambda_away": round(lam_a, 3),
        "expected_goals_home": round(exp_h, 2),
        "expected_goals_away": round(exp_a, 2),
        "expected_total_goals": round(exp_h + exp_a, 2),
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
            "over_1_5": round(100.0 * p_over_15, 1),
            "over_2_5": round(100.0 * p_over_25, 1),
            "over_3_5": round(100.0 * p_over_35, 1),
            "btts_yes": round(100.0 * p_btts, 1),
            "home_clean_sheet": round(100.0 * p_home_cs, 1),
            "away_clean_sheet": round(100.0 * p_away_cs, 1),
            "home_win_by_1": round(100.0 * p_home_win_by_1, 1),
            "home_win_by_2_plus": round(100.0 * p_home_win_2plus, 1),
        },
        "top_10_scorelines": top_scores,
    }


def _tempo_profile(conn: duckdb.DuckDBPyConnection, team_id: int) -> Dict[str, Any]:
    rows = conn.execute("""
        SELECT CASE
                 WHEN s.minute <= 15 THEN '01-15'
                 WHEN s.minute <= 30 THEN '16-30'
                 WHEN s.minute <= 45 THEN '31-45+'
                 WHEN s.minute <= 60 THEN '46-60'
                 WHEN s.minute <= 75 THEN '61-75'
                 ELSE '76-90+'
               END AS bucket,
               SUM(CASE WHEN s.team_id = ? THEN s.xg ELSE 0 END) AS npxg_for,
               SUM(CASE WHEN s.team_id != ? THEN s.xg ELSE 0 END) AS npxg_ag,
               SUM(CASE WHEN s.team_id = ? AND s.is_goal THEN 1 ELSE 0 END) AS gf,
               SUM(CASE WHEN s.team_id != ? AND s.is_goal THEN 1 ELSE 0 END) AS ga
        FROM fact_shot_events s
        JOIN fact_matches_all_comps m ON s.match_id = m.match_id
        WHERE m.team_id = ? AND NOT s.is_penalty
        GROUP BY 1 ORDER BY 1
    """, [team_id, team_id, team_id, team_id, team_id]).fetchall()

    n_games = conn.execute(
        "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ? AND imputed_flag = 0",
        [team_id],
    ).fetchone()[0]
    n_games = max(int(n_games), 1)
    out = {}
    for b, xf, xa, gf, ga in rows:
        out[b] = {
            "npxg_for_pm": round(float(xf) / n_games, 3),
            "npxg_ag_pm": round(float(xa) / n_games, 3),
            "goals_for_total": int(gf),
            "goals_ag_total": int(ga),
        }
    return out


def _monte_carlo_timeline(
    lam_h: float,
    lam_a: float,
    tempo_h: Dict[str, Any],
    tempo_a: Dict[str, Any],
    n_sims: int = 100000,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """100k-trial 6-segment (15-min) timeline simulation using empirical attack x defense tempo weights."""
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

    phase_summary = []
    for i, b in enumerate(buckets):
        phase_summary.append({
            "segment": b,
            "exp_goals_home": round(float(lam_h * w_h[i]), 3),
            "exp_goals_away": round(float(lam_a * w_a[i]), 3),
            "p_home_scores_in_seg_pct": round(100.0 * float((g_h[:, i] > 0).mean()), 1),
            "p_away_scores_in_seg_pct": round(100.0 * float((g_a[:, i] > 0).mean()), 1),
            "p_home_leading_at_end_pct": round(100.0 * float((cum_h[:, i] > cum_a[:, i]).mean()), 1),
            "p_level_at_end_pct": round(100.0 * float((cum_h[:, i] == cum_a[:, i]).mean()), 1),
            "p_away_leading_at_end_pct": round(100.0 * float((cum_h[:, i] < cum_a[:, i]).mean()), 1),
        })

    # Conditional match-state dynamics
    home_leads_30 = cum_h[:, 1] > cum_a[:, 1]
    level_at_60 = cum_h[:, 3] == cum_a[:, 3]
    away_leads_ht = cum_a[:, 2] > cum_h[:, 2]
    ft_home_win = cum_h[:, 5] > cum_a[:, 5]
    ft_draw = cum_h[:, 5] == cum_a[:, 5]

    # Exact first-goal probability (splitting same-segment ties by segment hazard ratio)
    has_h = cum_h[:, 5] > 0
    has_a = cum_a[:, 5] > 0
    non_zero = has_h | has_a
    first_h = np.where(has_h, np.argmax(g_h > 0, axis=1), 99)
    first_a = np.where(has_a, np.argmax(g_a > 0, axis=1), 99)
    seg_rate_h = lam_h * w_h
    seg_rate_a = lam_a * w_a
    tie_mask = non_zero & (first_h == first_a)
    p_home_first_arr = np.zeros(n_sims, dtype=float)
    p_home_first_arr[non_zero & (first_h < first_a)] = 1.0
    tie_segs = first_h[tie_mask]
    p_home_first_arr[tie_mask] = seg_rate_h[tie_segs] / (seg_rate_h[tie_segs] + seg_rate_a[tie_segs])
    p_first_home_pct = round(100.0 * float(p_home_first_arr[non_zero].mean()), 1)

    return {
        "n_simulations": n_sims,
        "segments": phase_summary,
        "conditional_scripts_pct": {
            "p_home_wins_given_leading_at_30": round(100.0 * float(ft_home_win[home_leads_30].mean()), 1),
            "p_home_wins_given_level_at_60": round(100.0 * float(ft_home_win[level_at_60].mean()), 1),
            "p_draw_given_level_at_60": round(100.0 * float(ft_draw[level_at_60].mean()), 1),
            "p_home_avoids_loss_given_trailing_ht": round(100.0 * float((~ (cum_a[:, 5] > cum_h[:, 5]))[away_leads_ht].mean()), 1),
            "p_home_scores_in_61_75_kill_zone": round(100.0 * float((g_h[:, 4] > 0).mean()), 1),
            "p_first_goal_home_among_non_0_0": p_first_home_pct,
        },
    }


def simulate_matchup(home_key: str = "ac_milan", away_key: str = "parma") -> Dict[str, Any]:
    rep_h = json.loads((OUT_DIR / f"{home_key}_report.json").read_text(encoding="utf-8"))
    rep_a = json.loads((OUT_DIR / f"{away_key}_report.json").read_text(encoding="utf-8"))
    cfg_h = json.loads(Path(f"config/{home_key}.json").read_text(encoding="utf-8"))
    cfg_a = json.loads(Path(f"config/{away_key}.json").read_text(encoding="utf-8"))
    tid_h, tid_a = cfg_h["fotmob_team_id"], cfg_a["fotmob_team_id"]

    import duckdb

    conn = duckdb.connect(str(DB_PATH), read_only=True)

    # 1. League baselines & penalty xG
    avg_lg_xg = float(conn.execute("SELECT AVG(smoothed_xg_for_pm) FROM dim_opponent_baselines").fetchone()[0])
    pen_h = float(conn.execute("SELECT AVG(xg_for - npxg_for) FROM fact_matches_all_comps WHERE team_id = ? AND imputed_flag = 0", [tid_h]).fetchone()[0])
    pen_a = float(conn.execute("SELECT AVG(xg_for - npxg_for) FROM fact_matches_all_comps WHERE team_id = ? AND imputed_flag = 0", [tid_a]).fetchone()[0])
    pen_avg = 0.5 * (pen_h + pen_a)
    mu_npxg = avg_lg_xg - pen_avg

    bh = conn.execute("SELECT smoothed_xg_for_pm, smoothed_xg_against_pm FROM dim_opponent_baselines WHERE team_id = ?", [tid_h]).fetchone()
    ba = conn.execute("SELECT smoothed_xg_for_pm, smoothed_xg_against_pm FROM dim_opponent_baselines WHERE team_id = ?", [tid_a]).fetchone()

    e1_h = rep_h["engine1"]["team_engine1"]
    e1_a = rep_a["engine1"]["team_engine1"]

    # Blend 50% all-comps Engine-1 Bayesian NPxG + 50% Serie-A opponent baseline NPxG
    att_h = 0.5 * e1_h["bayesian_smoothed_npxg_pm"] + 0.5 * (float(bh[0]) - pen_avg)
    def_h = 0.5 * e1_h["bayesian_smoothed_npxga_pm"] + 0.5 * (float(bh[1]) - pen_avg)
    att_a = 0.5 * e1_a["bayesian_smoothed_npxg_pm"] + 0.5 * (float(ba[0]) - pen_avg)
    def_a = 0.5 * e1_a["bayesian_smoothed_npxga_pm"] + 0.5 * (float(ba[1]) - pen_avg)

    # Neutral structural NPxG
    neutral_h = (att_h * def_a) / mu_npxg
    neutral_a = (att_a * def_h) / mu_npxg

    # Standard Serie A Home Advantage (1.09 / 0.91)
    hfa_h, hfa_a = 1.09, 0.91
    base_lam_h = neutral_h * hfa_h + pen_h
    base_lam_a = neutral_a * hfa_a + pen_a

    # 2. Dual-Engine Micro-Adjustments (explicitly itemized)
    # 2a. Empirical Home/Away split shrinkage (15% weight on observed venue ratio vs overall)
    splits = conn.execute("""
        SELECT team_id, is_home, AVG(npxg_for), AVG(npxg_against)
        FROM fact_matches_all_comps WHERE imputed_flag = 0 AND team_id IN (?, ?)
        GROUP BY team_id, is_home
    """, [tid_h, tid_a]).fetchall()
    smap = {(int(r[0]), bool(r[1])): (float(r[2]), float(r[3])) for r in splits}
    ov_h_f = 0.5 * (smap[(tid_h, True)][0] + smap[(tid_h, False)][0])
    ov_h_a = 0.5 * (smap[(tid_h, True)][1] + smap[(tid_h, False)][1])
    ov_a_f = 0.5 * (smap[(tid_a, True)][0] + smap[(tid_a, False)][0])
    ov_a_a = 0.5 * (smap[(tid_a, True)][1] + smap[(tid_a, False)][1])

    # Home team at home + Away team away empirical venue tilt (heavily shrunk at 15%)
    emp_h_att = 1.0 + 0.15 * (((smap[(tid_h, True)][0] / ov_h_f) * (smap[(tid_a, False)][1] / ov_a_a)) - 1.0)
    emp_a_att = 1.0 + 0.15 * (((smap[(tid_a, False)][0] / ov_a_f) * (smap[(tid_h, True)][1] / ov_h_a)) - 1.0)

    # 2b. Finishing & Active GK shot-stopping shrinkage (25% finishing, 20% active GK)
    fin_h_adj = 0.25 * (e1_h["finishing_xgot_minus_xg"] / max(e1_h["matches_with_xg"], 1))
    fin_a_adj = 0.25 * (e1_a["finishing_xgot_minus_xg"] / max(e1_a["matches_with_xg"], 1))

    # Active GK goals prevented per 90: Maignan (-0.20 / 10.30) vs Daffara (+2.96 / 6.00)
    gk_h = next(p for p in rep_h["engine1"]["core_players_by_9dims"] if p["player_name"] == "Mike Maignan")
    gk_a = next(p for p in rep_a["engine1"]["core_players_by_9dims"] if p["player_name"] == "Giovanni Daffara")
    gk_a_save_adj = -0.20 * (gk_a["gk_goals_prevented"] / max(gk_a["window_mins"] / 90.0, 1.0))
    gk_h_save_adj = -0.20 * (gk_h["gk_goals_prevented"] / max(gk_h["window_mins"] / 90.0, 1.0))

    # 2c. Engine 2 Rest/Travel + Injury Availability
    # Neither team in <72h red zone (144h vs 197.8h): mild -2% / +2% rest freshness tilt
    # Injuries: Milan Mario Gila (knee) (-2% attack build-up, +3% defense vulnerability);
    #           Parma Sascha Britschgi (hamstring) (+4% Milan attack down Parma right flank)
    eng2_h_mult = 0.98 * 0.98 * 1.04  # ~0.999
    eng2_a_mult = 1.02 * 1.03         # ~1.051

    adj_lam_h = max((neutral_h * hfa_h * emp_h_att * eng2_h_mult) + pen_h + fin_h_adj + gk_a_save_adj, 0.20)
    adj_lam_a = max((neutral_a * hfa_a * emp_a_att * eng2_a_mult) + pen_a + fin_a_adj + gk_h_save_adj, 0.15)

    # Exact Dixon-Coles matrices
    grid_base = _dixon_coles_grid(base_lam_h, base_lam_a, rho=-0.08)
    grid_adj = _dixon_coles_grid(adj_lam_h, adj_lam_a, rho=-0.08)
    grid_scen_a = _dixon_coles_grid(adj_lam_h * 0.78, adj_lam_a * 0.95, rho=-0.08)
    grid_scen_b = _dixon_coles_grid(adj_lam_h * 1.25, adj_lam_a * 1.10, rho=-0.08)

    tempo_h = _tempo_profile(conn, tid_h)
    tempo_a = _tempo_profile(conn, tid_a)
    mc = _monte_carlo_timeline(adj_lam_h, adj_lam_a, tempo_h, tempo_a)

    result = {
        "fixture": f"{rep_h['team']} (H) vs {rep_a['team']} (A)",
        "kickoff_utc": rep_h["engine2"]["upcoming_schedule"].get("next_kickoff_utc"),
        "inputs_decomposition": {
            "serie_a_avg_smoothed_xg_pm": round(avg_lg_xg, 3),
            "league_mu_npxg": round(mu_npxg, 3),
            "blended_npxg_home_att_def": [round(att_h, 3), round(def_h, 3)],
            "blended_npxg_away_att_def": [round(att_a, 3), round(def_a, 3)],
            "neutral_npxg_home_away": [round(neutral_h, 3), round(neutral_a, 3)],
            "penalty_xg_home_away": [round(pen_h, 3), round(pen_a, 3)],
            "empirical_venue_shrink_mult": [round(emp_h_att, 3), round(emp_a_att, 3)],
            "finishing_shrink_delta": [round(fin_h_adj, 3), round(fin_a_adj, 3)],
            "active_gk_shrink_delta_on_opp": {
                "daffara_on_milan": round(gk_a_save_adj, 3),
                "maignan_on_parma": round(gk_h_save_adj, 3),
            },
            "engine2_rest_injury_mult": [round(eng2_h_mult, 3), round(eng2_a_mult, 3)],
        },
        "model_1_structural_baseline": _summarize_grid(grid_base, base_lam_h, base_lam_a),
        "model_2_dual_engine_main": _summarize_grid(grid_adj, adj_lam_h, adj_lam_a),
        "scenario_a_daffara_lowblock": _summarize_grid(grid_scen_a, adj_lam_h * 0.78, adj_lam_a * 0.95),
        "scenario_b_early_breakthrough": _summarize_grid(grid_scen_b, adj_lam_h * 1.25, adj_lam_a * 1.10),
        "empirical_15min_tempo": {
            home_key: tempo_h,
            away_key: tempo_a,
        },
        "monte_carlo_timeline": mc,
    }
    out_file = OUT_DIR / f"{home_key}_vs_{away_key}_sim.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = simulate_matchup("ac_milan", "parma")
    print(json.dumps(res, ensure_ascii=False, indent=2))
