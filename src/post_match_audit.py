import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.engine1_talent import _slice_channel
from src.fetcher_fotmob import _parse_ratio, _pget, _pick, _pstat_val, _to_float, _to_int
from src.live_half_analyzer import _flatten_period_stats, _parse_stat_count_pct

RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs")


def _scoring_rules_1x2(probs_pct: Dict[str, float], outcome: str) -> Dict[str, float]:
    """Compute strictly proper scoring rules for 1X2: Brier Score, Log-Loss, RPS.
    outcome in {'home_win', 'draw', 'away_win'}.
    """
    p = [
        probs_pct["home_win"] / 100.0,
        probs_pct["draw"] / 100.0,
        probs_pct["away_win"] / 100.0,
    ]
    s = sum(p)
    p = [x / s for x in p]
    idx = {"home_win": 0, "draw": 1, "away_win": 2}[outcome]
    y = [1.0 if i == idx else 0.0 for i in range(3)]

    brier = sum((pi - yi) ** 2 for pi, yi in zip(p, y))
    log_loss = -math.log(max(p[idx], 1e-9))

    # Ranked Probability Score (ordered H > D > A)
    cum_p = [p[0], p[0] + p[1]]
    cum_y = [y[0], y[0] + y[1]]
    rps = 0.5 * sum((cp - cy) ** 2 for cp, cy in zip(cum_p, cum_y))

    return {
        "p_actual_outcome_pct": round(100.0 * p[idx], 1),
        "brier_score": round(brier, 4),
        "log_loss": round(log_loss, 4),
        "rps": round(rps, 4),
    }


def _period_summary(match_json: Dict[str, Any], period: str) -> Dict[str, Any]:
    smap = _flatten_period_stats(match_json, period=period)
    out: Dict[str, Any] = {}
    for side, idx_f, idx_a in [("ac_milan", 0, 1), ("parma", 1, 0)]:
        xg = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_f))
        npxg = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_f), xg)
        op_xg = _to_float(_pick(smap, ["expected_goals_open_play", "xg open play"], idx_f), npxg)
        sp_xg = _to_float(_pick(smap, ["expected_goals_set_play", "xg set play"], idx_f), 0.0)
        xgot = _to_float(_pick(smap, ["expected_goals_on_target", "xg on target (xgot)"], idx_f), 0.0)
        shots = _to_int(_pick(smap, ["total_shots", "total shots"], idx_f))
        sot = _to_int(_pick(smap, ["shotsontarget", "shots on target"], idx_f))
        in_box = _to_int(_pick(smap, ["shots_inside_box", "shots inside box"], idx_f))
        big_ch = _to_int(_pick(smap, ["big_chance", "big chances"], idx_f))
        poss = _to_float(_pick(smap, ["ballpossesion", "ballposs", "ball possession"], idx_f), 50.0)
        own_f = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_f))
        opp_f = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_f))
        own_a = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_a))
        opp_a = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_a))
        box_t = _to_int(_pick(smap, ["touches_opp_box", "touches in opposition box"], idx_f))
        corners = _to_int(_pick(smap, ["corners"], idx_f))
        cr_acc, cr_pct = _parse_stat_count_pct(_pick(smap, ["accurate_crosses", "accurate crosses"], idx_f))
        tackles = _to_int(_pick(smap, ["matchstats.headers.tackles", "tackles"], idx_f))
        interc = _to_int(_pick(smap, ["interceptions"], idx_f))
        fouls = _to_int(_pick(smap, ["fouls", "fouls committed"], idx_f))
        clearances = _to_int(_pick(smap, ["clearances"], idx_f))
        saves = _to_int(_pick(smap, ["keeper_saves", "keeper saves"], idx_f))
        duels_w = _to_int(_pick(smap, ["duel_won", "duels won"], idx_f))
        g_w, g_pct = _parse_stat_count_pct(_pick(smap, ["ground_duels_won", "ground duels won"], idx_f))
        a_w, a_pct = _parse_stat_count_pct(_pick(smap, ["aerials_won", "aerial duels won"], idx_f))
        yc = _to_int(_pick(smap, ["yellow_cards", "yellow cards"], idx_f))
        rc = _to_int(_pick(smap, ["red_cards", "red cards"], idx_f))
        def_f = tackles + interc + fouls
        out[side] = {
            "xg": round(xg, 2),
            "npxg": round(npxg, 2),
            "open_play_xg": round(op_xg, 2),
            "set_play_xg": round(sp_xg, 2),
            "xgot": round(xgot, 2),
            "shots": shots,
            "sot": sot,
            "shots_inside_box": in_box,
            "big_chances": big_ch,
            "xg_per_shot": round(npxg / max(shots, 1), 3),
            "possession_pct": poss,
            "half_pitch_tilt": round(opp_f / max(opp_f + opp_a, 1), 3),
            "proxy_ppda": round(own_a / max(def_f, 1), 2),
            "box_touches": box_t,
            "corners": corners,
            "crosses_acc": cr_acc,
            "crosses_pct": cr_pct,
            "clearances": clearances,
            "keeper_saves": saves,
            "def_actions": def_f,
            "duels_won": duels_w,
            "ground_duels_won": g_w,
            "ground_duels_pct": g_pct,
            "aerials_won": a_w,
            "aerials_pct": a_pct,
            "fouls": fouls,
            "yellow_cards": yc,
            "red_cards": rc,
        }
    out["duel_event_density"] = (
        out["ac_milan"]["duels_won"]
        + out["parma"]["duels_won"]
        + out["ac_milan"]["def_actions"]
        + out["parma"]["def_actions"]
    )
    return out


def _decompose_goal_error(lam: float, xg: float, xgot: float, goals: int) -> Dict[str, float]:
    """Orthogonal 3-way decomposition of (Goals - lambda):
      (Goals - lambda) = (xG - lambda) + (xGOT - xG) + (Goals - xGOT)
    """
    return {
        "predicted_lambda": round(lam, 3),
        "actual_xg": round(xg, 2),
        "actual_xgot": round(xgot, 2),
        "actual_goals": goals,
        "total_goal_residual": round(goals - lam, 3),
        "chance_creation_error_xg_minus_lam": round(xg - lam, 3),
        "finishing_placement_error_xgot_minus_xg": round(xgot - xg, 3),
        "gk_and_line_clearance_error_goals_minus_xgot": round(goals - xgot, 3),
    }


def run_post_match_audit() -> Dict[str, Any]:
    pre_sim = json.loads((OUT_DIR / "ac_milan_vs_parma_sim.json").read_text(encoding="utf-8"))
    ht_rep = json.loads((OUT_DIR / "ac_milan_vs_parma_ht_20261206.json").read_text(encoding="utf-8"))
    ft_raw = json.loads((RAW_DIR / "match_5749770_ft.json").read_text(encoding="utf-8"))
    ht_raw = json.loads((RAW_DIR / "match_5749770_ht.json").read_text(encoding="utf-8"))

    tid_h, tid_a = 8564, 10167
    teams_hdr = ft_raw["header"]["teams"]
    ft_h = _to_int(teams_hdr[0]["score"])
    ft_a = _to_int(teams_hdr[1]["score"])
    actual_outcome = "home_win" if ft_h > ft_a else ("draw" if ft_h == ft_a else "away_win")
    actual_score = f"{ft_h}-{ft_a}"

    p_all = _period_summary(ft_raw, "All")
    p_1h_ft = _period_summary(ft_raw, "FirstHalf")
    p_2h_ft = _period_summary(ft_raw, "SecondHalf")
    p_1h_live = _period_summary(ht_raw, "FirstHalf")

    # 1. Opta live-vs-post-audit xG drift on 1H
    live_shots_by_id = {s["id"]: s for s in ht_raw["content"]["shotmap"]["shots"]}
    ft_1h_shots = [s for s in ft_raw["content"]["shotmap"]["shots"] if s.get("period") == "FirstHalf"]
    xg_revisions = []
    for s in ft_1h_shots:
        prev = live_shots_by_id.get(s["id"])
        old_xg = round(_to_float(prev.get("expectedGoals")), 3) if prev else None
        new_xg = round(_to_float(s.get("expectedGoals")), 3)
        if old_xg is not None and abs(new_xg - old_xg) >= 0.005:
            xg_revisions.append({
                "minute": s.get("min"),
                "team": "Milan" if s.get("teamId") == tid_h else "Parma",
                "player": s.get("playerName"),
                "live_ht_xg": old_xg,
                "post_audit_xg": new_xg,
                "delta": round(new_xg - old_xg, 3),
            })

    # 2. Strictly Proper Scoring Rules across models + baselines
    uniform_baseline = {"home_win": 33.33, "draw": 33.33, "away_win": 33.34}
    serie_a_home_baseline = {"home_win": 45.0, "draw": 27.0, "away_win": 28.0}

    def scoreline_rank(top_list: List[Dict[str, Any]], target: str) -> Dict[str, Any]:
        for idx, item in enumerate(top_list, 1):
            if item["score"] == target:
                return {"rank": idx, "prob_pct": item["prob_pct"]}
        return {"rank": None, "prob_pct": None}

    scoring_table = {
        "naive_uniform_baseline": _scoring_rules_1x2(uniform_baseline, actual_outcome),
        "naive_serie_a_home_baseline": _scoring_rules_1x2(serie_a_home_baseline, actual_outcome),
        "pre_match_model_1_structural": {
            **_scoring_rules_1x2(pre_sim["model_1_structural_baseline"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(pre_sim["model_1_structural_baseline"]["top_10_scorelines"], actual_score),
        },
        "pre_match_model_2_dual_engine": {
            **_scoring_rules_1x2(pre_sim["model_2_dual_engine_main"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(pre_sim["model_2_dual_engine_main"]["top_10_scorelines"], actual_score),
        },
        "pre_match_scenario_a_lowblock": {
            **_scoring_rules_1x2(pre_sim["scenario_a_daffara_lowblock"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(pre_sim["scenario_a_daffara_lowblock"]["top_10_scorelines"], actual_score),
        },
        "ht_model_a_prior_cond_0_0": {
            **_scoring_rules_1x2(ht_rep["engine2_live_fatigue_and_2h_sim"]["model_a_prior_conditional_0_0_ht"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(ht_rep["engine2_live_fatigue_and_2h_sim"]["model_a_prior_conditional_0_0_ht"]["top_8_ft_scorelines"], actual_score),
        },
        "ht_model_b_bayesian_posterior": {
            **_scoring_rules_1x2(ht_rep["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(ht_rep["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]["top_8_ft_scorelines"], actual_score),
        },
        "ht_scenario_1_lowblock_counter": {
            **_scoring_rules_1x2(ht_rep["engine2_live_fatigue_and_2h_sim"]["scenario_1_lowblock_plus_counter"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(ht_rep["engine2_live_fatigue_and_2h_sim"]["scenario_1_lowblock_plus_counter"]["top_8_ft_scorelines"], actual_score),
        },
        "ht_scenario_2_breaks_lock_early": {
            **_scoring_rules_1x2(ht_rep["engine2_live_fatigue_and_2h_sim"]["scenario_2_milan_breaks_lock_early"]["probs_1x2_pct"], actual_outcome),
            "exact_score_1_0": scoreline_rank(ht_rep["engine2_live_fatigue_and_2h_sim"]["scenario_2_milan_breaks_lock_early"]["top_8_ft_scorelines"], actual_score),
        },
    }

    # 3. Market hit/miss audit (Pre-Match Model 2 vs HT Model B)
    pre_m = pre_sim["model_2_dual_engine_main"]["markets_pct"]
    ht_m = ht_rep["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]["markets_pct"]
    ht_mc_c = ht_rep["engine2_live_fatigue_and_2h_sim"]["monte_carlo_2h_timeline"]["conditional_2h_scripts_pct"]
    tot_g = ft_h + ft_a
    markets_audit = [
        {"market": "1X2 = Milan Win", "actual": ft_h > ft_a, "pre_prob_pct": pre_sim["model_2_dual_engine_main"]["probs_1x2_pct"]["home_win"], "ht_prob_pct": ht_rep["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]["probs_1x2_pct"]["home_win"]},
        {"market": "Milan Clean Sheet", "actual": ft_a == 0, "pre_prob_pct": pre_m["home_clean_sheet"], "ht_prob_pct": ht_m["home_clean_sheet"]},
        {"market": "Over 0.5 Goals", "actual": tot_g >= 1, "pre_prob_pct": None, "ht_prob_pct": ht_m["over_0_5"]},
        {"market": "Over 1.5 Goals", "actual": tot_g >= 2, "pre_prob_pct": pre_m["over_1_5"], "ht_prob_pct": ht_m["over_1_5"]},
        {"market": "Over 2.5 Goals", "actual": tot_g >= 3, "pre_prob_pct": pre_m["over_2_5"], "ht_prob_pct": ht_m["over_2_5"]},
        {"market": "BTTS = Yes", "actual": (ft_h >= 1 and ft_a >= 1), "pre_prob_pct": pre_m["btts_yes"], "ht_prob_pct": ht_m["btts_yes"]},
        {"market": "Milan Win by exactly 1", "actual": (ft_h - ft_a) == 1, "pre_prob_pct": pre_m["home_win_by_1"], "ht_prob_pct": ht_m["home_win_by_1"]},
        {"market": "Milan Win by 2+", "actual": (ft_h - ft_a) >= 2, "pre_prob_pct": pre_m["home_win_by_2_plus"], "ht_prob_pct": ht_m["home_win_by_2_plus"]},
        {"market": "First/Next Goal = Milan (given non-0-0)", "actual": True, "pre_prob_pct": pre_sim["monte_carlo_timeline"]["conditional_scripts_pct"]["p_first_goal_home_among_non_0_0"], "ht_prob_pct": ht_mc_c["p_next_goal_home_among_non_0_0_2h"]},
        {"market": "Level at 60' -> Milan FT Win", "actual": True, "pre_prob_pct": pre_sim["monte_carlo_timeline"]["conditional_scripts_pct"]["p_home_wins_given_level_at_60"], "ht_prob_pct": ht_mc_c["p_home_wins_given_level_at_60"]},
    ]

    # 4. Orthogonal 3-way Goal Residual Decomposition (Full-Match & 2H-Only)
    pre_m2 = pre_sim["model_2_dual_engine_main"]
    pre_sca = pre_sim["scenario_a_daffara_lowblock"]
    ht_mb = ht_rep["engine2_live_fatigue_and_2h_sim"]["model_b_bayesian_live_posterior"]
    ht_sc1 = ht_rep["engine2_live_fatigue_and_2h_sim"]["scenario_1_lowblock_plus_counter"]

    goal_decomposition = {
        "full_match_vs_pre_model_2": {
            "ac_milan": _decompose_goal_error(pre_m2["lambda_home"], p_all["ac_milan"]["xg"], p_all["ac_milan"]["xgot"], ft_h),
            "parma": _decompose_goal_error(pre_m2["lambda_away"], p_all["parma"]["xg"], p_all["parma"]["xgot"], ft_a),
        },
        "full_match_vs_pre_scenario_a_lowblock": {
            "ac_milan": _decompose_goal_error(pre_sca["lambda_home"], p_all["ac_milan"]["xg"], p_all["ac_milan"]["xgot"], ft_h),
            "parma": _decompose_goal_error(pre_sca["lambda_away"], p_all["parma"]["xg"], p_all["parma"]["xgot"], ft_a),
        },
        "second_half_vs_ht_model_b": {
            "ac_milan": _decompose_goal_error(ht_mb["lambda_2h_home"], p_2h_ft["ac_milan"]["xg"], p_2h_ft["ac_milan"]["xgot"], ft_h),
            "parma": _decompose_goal_error(ht_mb["lambda_2h_away"], p_2h_ft["parma"]["xg"], p_2h_ft["parma"]["xgot"], ft_a),
        },
        "second_half_vs_ht_scenario_1": {
            "ac_milan": _decompose_goal_error(ht_sc1["lambda_2h_home"], p_2h_ft["ac_milan"]["xg"], p_2h_ft["ac_milan"]["xgot"], ft_h),
            "parma": _decompose_goal_error(ht_sc1["lambda_2h_away"], p_2h_ft["parma"]["xg"], p_2h_ft["parma"]["xgot"], ft_a),
        },
    }

    # 5. 6-Segment 15-min Actual vs Pre-Match MC & HT 2H MC
    all_shots = ft_raw["content"]["shotmap"]["shots"]
    pre_segs = {s["segment"]: s for s in pre_sim["monte_carlo_timeline"]["segments"]}
    ht_2h_segs = {s["segment"]: s for s in ht_rep["engine2_live_fatigue_and_2h_sim"]["monte_carlo_2h_timeline"]["segments"]}

    def bucket_of(sh: Dict[str, Any]) -> str:
        m = _to_int(sh.get("min"))
        per = str(sh.get("period", ""))
        if per == "FirstHalf" or m <= 45:
            return "01-15" if m <= 15 else ("16-30" if m <= 30 else "31-45+")
        return "46-60" if m <= 60 else ("61-75" if m <= 75 else "76-90+")

    tempo_audit = []
    for b in ["01-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]:
        bh = [s for s in all_shots if s["teamId"] == tid_h and bucket_of(s) == b]
        ba = [s for s in all_shots if s["teamId"] == tid_a and bucket_of(s) == b]
        row = {
            "segment": b,
            "milan_actual_shots": len(bh),
            "milan_actual_xg": round(sum(_to_float(s.get("expectedGoals")) for s in bh), 3),
            "milan_actual_goals": sum(1 for s in bh if str(s.get("eventType", "")).lower() == "goal"),
            "milan_pre_mc_exp": pre_segs[b]["exp_goals_home"],
            "milan_ht_mc_exp": ht_2h_segs[b]["exp_goals_home"] if b in ht_2h_segs else None,
            "parma_actual_shots": len(ba),
            "parma_actual_xg": round(sum(_to_float(s.get("expectedGoals")) for s in ba), 3),
            "parma_actual_goals": sum(1 for s in ba if str(s.get("eventType", "")).lower() == "goal"),
            "parma_pre_mc_exp": pre_segs[b]["exp_goals_away"],
            "parma_ht_mc_exp": ht_2h_segs[b]["exp_goals_away"] if b in ht_2h_segs else None,
        }
        tempo_audit.append(row)

    # 6. Five-Channel Full-Match vs 2H Breakdown
    channels_2h: Dict[str, Any] = {}
    channels_ft: Dict[str, Any] = {}
    sh_2h = [s for s in all_shots if s.get("period") == "SecondHalf"]
    for ch in ["Left_Wing", "Left_HalfSpace", "Center", "Right_HalfSpace", "Right_Wing"]:
        h2 = [s for s in sh_2h if s["teamId"] == tid_h and _slice_channel(_to_float(s.get("y")), 68.0) == ch]
        a2 = [s for s in sh_2h if s["teamId"] == tid_a and _slice_channel(_to_float(s.get("y")), 68.0) == ch]
        hf = [s for s in all_shots if s["teamId"] == tid_h and _slice_channel(_to_float(s.get("y")), 68.0) == ch]
        af = [s for s in all_shots if s["teamId"] == tid_a and _slice_channel(_to_float(s.get("y")), 68.0) == ch]
        channels_2h[ch] = {
            "milan_shots": len(h2), "milan_xg": round(sum(_to_float(s.get("expectedGoals")) for s in h2), 3),
            "parma_shots": len(a2), "parma_xg": round(sum(_to_float(s.get("expectedGoals")) for s in a2), 3),
        }
        channels_ft[ch] = {
            "milan_shots": len(hf), "milan_xg": round(sum(_to_float(s.get("expectedGoals")) for s in hf), 3),
            "parma_shots": len(af), "parma_xg": round(sum(_to_float(s.get("expectedGoals")) for s in af), 3),
        }

    # 7. Substitutions & Key Player Audit (1H vs FT)
    subs_timeline = []
    for ev in ft_raw["content"]["matchFacts"]["events"]["events"]:
        if ev.get("type") in ("Substitution", "Goal", "Card"):
            swap = ev.get("swap") or []
            subs_timeline.append({
                "minute": ev.get("time"),
                "added": ev.get("overloadTime"),
                "type": ev.get("type"),
                "team": "Milan" if ev.get("isHome") else "Parma",
                "player": (ev.get("player") or {}).get("name"),
                "card": ev.get("card"),
                "sub_in": swap[0].get("name") if len(swap) >= 2 and isinstance(swap[0], dict) else None,
                "sub_out": swap[1].get("name") if len(swap) >= 2 and isinstance(swap[1], dict) else None,
            })

    # Extract FT player stats for comparison against HT snapshot
    ft_pstats = ft_raw["content"]["playerStats"]
    ht_starters_map = {
        p["player_name"]: p
        for side in ("ac_milan", "parma")
        for p in ht_rep["engine1_live_1h_players_4lines"][side]["starters"]
    }
    key_names = [
        "Ardon Jashari", "Luka Modrić", "Diego Moreira", "Omari Hutchinson",
        "Alphadjo Cissè", "Davide Bartesaghi", "Adrien Rabiot", "Yunus Musah",
        "Christian Pulisic", "Gonçalo Ramos", "Koni De Winter", "Fikayo Tomori",
        "Emanuele Valeri", "Mandela Keita", "Abdoulaye Ndiaye", "Mariano Troilo",
        "Giovanni Daffara", "Christian Ordóñez", "Simone Lontani", "Nesta Elphege",
        "El Bilal Touré", "Giovanni Fabbian",
    ]
    player_delta_audit = []
    for pid, pdata in ft_pstats.items():
        nm = str(pdata.get("name", ""))
        if nm not in key_names:
            continue
        flat_p: Dict[str, Any] = {}
        for sec in pdata.get("stats", []) or []:
            for k, v in (sec.get("stats") or {}).items():
                if isinstance(v, dict):
                    st = v.get("stat")
                    val = st if (isinstance(st, dict) and "total" in st) else (st.get("value") if isinstance(st, dict) else v)
                    flat_p[k.strip().lower()] = val
                    if v.get("key"):
                        flat_p[str(v["key"]).strip().lower()] = val
                else:
                    flat_p[k.strip().lower()] = v
        p_acc, p_tot = _parse_ratio(_pget(flat_p, ["accurate passes", "accurate_passes"]))
        cr_acc, cr_tot = _parse_ratio(_pget(flat_p, ["accurate crosses", "accurate_crosses"]))
        dr_s, dr_a = _parse_ratio(_pget(flat_p, ["successful dribbles", "dribbles_succeeded"]))
        ht_p = ht_starters_map.get(nm)
        player_delta_audit.append({
            "team": "Milan" if pdata.get("teamId") == tid_h else "Parma",
            "player_name": nm,
            "role": "Starter" if ht_p else "Sub",
            "minutes_played": _to_int(_pstat_val(_pget(flat_p, ["minutes_played", "minutes played"]))),
            "ht_rating": ht_p["ht_rating"] if ht_p else None,
            "ft_rating": round(_to_float(_pstat_val(_pget(flat_p, ["rating_title", "fotmob rating"]))), 2),
            "goals": _to_int(_pstat_val(_pget(flat_p, ["goals"]))),
            "xg_ft": round(_to_float(_pstat_val(_pget(flat_p, ["expected_goals", "expected goals (xg)"]))), 2),
            "xa_ft": round(_to_float(_pstat_val(_pget(flat_p, ["expected_assists", "expected assists (xa)"]))), 2),
            "chances_created_ft": _to_int(_pstat_val(_pget(flat_p, ["chances_created", "chances created"]))),
            "passes_ft": f"{p_acc}/{p_tot}",
            "crosses_ft": f"{cr_acc}/{cr_tot}",
            "dribbles_ft": f"{dr_s}/{dr_a}",
            "dispossessed_ft": _to_int(_pstat_val(_pget(flat_p, ["dispossessed"]))),
            "dribbled_past_ft": _to_int(_pstat_val(_pget(flat_p, ["dribbled_past", "dribbled past"]))),
            "clearances_ft": _to_int(_pstat_val(_pget(flat_p, ["clearances"]))),
            "gk_saves_ft": _to_int(_pstat_val(_pget(flat_p, ["saves"]))),
            "gk_goals_prevented_ft": round(_to_float(_pstat_val(_pget(flat_p, ["goals_prevented", "goals prevented"]))), 2),
        })
    player_delta_audit.sort(key=lambda x: (x["team"], -x["ft_rating"]))

    audit = {
        "meta": {
            "match_id": 5749770,
            "fixture": "AC Milan (H) vs Parma (A)",
            "final_score": actual_score,
            "ht_score": "0-0",
            "halfs_cet": ft_raw["header"]["status"]["halfs"],
            "audit_generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "parma_red_card_note": "Giovanni Fabbian 90+5' 红牌发生在第 83 分钟进球之后，前 94 分钟全程为标准 11v11。",
            "bernabe_unused_note": "帕尔马替补席头号组织核心 Adrián Bernabé 全场未出场（0 分钟）。",
        },
        "period_trajectory_1h_live_vs_1h_audit_vs_2h_vs_ft": {
            "1h_live_snapshot": p_1h_live,
            "1h_post_audit": p_1h_ft,
            "2h_post_audit": p_2h_ft,
            "full_time_post_audit": p_all,
        },
        "opta_live_vs_post_audit_1h_xg_drift": {
            "milan_1h_live_xg": p_1h_live["ac_milan"]["xg"],
            "milan_1h_post_audit_xg": p_1h_ft["ac_milan"]["xg"],
            "milan_1h_pre_match_expected_xg": round(sum(pre_segs[b]["exp_goals_home"] for b in ("01-15", "16-30", "31-45+")), 3),
            "milan_live_drift": round(p_1h_ft["ac_milan"]["xg"] - p_1h_live["ac_milan"]["xg"], 2),
            "parma_1h_live_xg": p_1h_live["parma"]["xg"],
            "parma_1h_post_audit_xg": p_1h_ft["parma"]["xg"],
            "shot_level_revisions": xg_revisions,
        },
        "proper_scoring_rules_1x2": scoring_table,
        "markets_hit_miss_audit": markets_audit,
        "orthogonal_goal_residual_decomposition": goal_decomposition,
        "tempo_6segments_audit": tempo_audit,
        "five_channels_audit": {
            "second_half": channels_2h,
            "full_time": channels_ft,
        },
        "key_events_timeline": subs_timeline,
        "key_players_ht_vs_ft_audit": player_delta_audit,
    }

    out_path = OUT_DIR / "ac_milan_vs_parma_audit_20261206.json"
    out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = run_post_match_audit()
    print("✅ 赛后全链路深度校验报告已生成：outputs/ac_milan_vs_parma_audit_20261206.json")
    print(json.dumps({
        "final_score": res["meta"]["final_score"],
        "opta_1h_drift": {
            "milan_live": res["opta_live_vs_post_audit_1h_xg_drift"]["milan_1h_live_xg"],
            "milan_audit": res["opta_live_vs_post_audit_1h_xg_drift"]["milan_1h_post_audit_xg"],
            "milan_pre_exp": res["opta_live_vs_post_audit_1h_xg_drift"]["milan_1h_pre_match_expected_xg"],
        },
        "scoring_rules": res["proper_scoring_rules_1x2"],
    }, ensure_ascii=False, indent=2))
