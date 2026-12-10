from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.engine.simulation.expectation import compute_baseline_from_matches, compute_fatigue_multipliers, compute_match_expectation
from src.engine.simulation.scoreline import compute_poisson_scoreline_matrix
from src.engine.tactical.coach_profiler import build_coach_tactical_profile
from src.engine.tactical.cross_matchup import build_cross_matchup_state
from src.engine.tactical.environment import build_environment_context
from src.storage.repositories import StorageFacade


def _rps_3way(p_win: float, p_draw: float, p_loss: float, actual_outcome: str) -> float:
    """Ranked Probability Score (lower is better) for ordered 3-way football outcomes (W > D > L)."""
    o_w = 1.0 if actual_outcome == "W" else 0.0
    o_d = 1.0 if actual_outcome == "D" else 0.0
    cdf_p1 = p_win
    cdf_p2 = p_win + p_draw
    cdf_o1 = o_w
    cdf_o2 = o_w + o_d
    return 0.5 * ((cdf_p1 - cdf_o1) ** 2 + (cdf_p2 - cdf_o2) ** 2)


def _rolling_opp_baseline_before(
    ctx_all: pd.DataFrame,
    opp_id: int,
    cutoff_utc,
    cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Strictly causal opponent baseline computed ONLY from matches prior to `cutoff_utc`.
    NEVER reads live end-of-season `dim_opponent_baselines` during historical Walk-Forward backtest.
    """
    if ctx_all is None or ctx_all.empty or int(opp_id) <= 0:
        return None
    sub = ctx_all[
        (ctx_all["team_id"].astype(int) == int(opp_id))
        & (ctx_all["kickoff_utc"] < cutoff_utc)
        & (ctx_all["imputed_flag"] == 0)
    ]
    n = len(sub)
    if n == 0:
        return None
    k = float(cfg["bayesian_k"])
    pf = float(cfg["league_prior_npxg"])
    pa = float(cfg["league_prior_npxga"])
    sm_f = (n * float(sub["npxg_for"].mean()) + k * pf) / (n + k)
    sm_a = (n * float(sub["npxg_against"].mean()) + k * pa) / (n + k)
    return {
        "matches_played": int(n),
        "xg_for": round(sm_f, 3),
        "xg_against": round(sm_a, 3),
    }


def run_tactical_walk_forward_backtest(
    conn,
    cfg: Dict[str, Any],
    corpus_conn=None,
    min_prior_matches: int = 4,
    max_eval_matches: int = 120,
) -> Dict[str, Any]:
    """
    Strict zero-future-leakage Walk-Forward backtest comparing:
      - Base Model: Engine 1 + Engine 2 schedule baseline (with rolling causal opponent prior)
      - Full Model: Base + Engine 3 (Coach + Environment + Residual Cross-Matchup + Unified Starting GK)

    Statistical integrity guarantees:
      1) NEVER reads live `dim_opponent_baselines` (computes rolling `< cutoff_utc` baselines only).
      2) Fixed Empirical-Bayes shrinkage (`k_shrink = 8.0`); zero OOS hyperparameter tuning.
      3) Explicitly labels sample power: `CORPUS_POWERED` (N >= 60), `MODERATE_SAMPLE` (30 <= N < 60),
         or `SMALL_SAMPLE_NON_DEGRADATION_CHECK` (N < 30).
    """
    eval_conn = corpus_conn if corpus_conn is not None else conn
    source_mode = "online_league_corpus" if corpus_conn is not None else "single_team_only"
    if eval_conn is None:
        return {"available": False, "reason": "no_connection"}

    store = StorageFacade(eval_conn)
    all_m = store.matches.get_all_valid_contexts(fallback_team_id=int(cfg["fotmob_team_id"]))

    if all_m.empty:
        return {"available": False, "reason": "no_valid_matches", "source_mode": source_mode}

    all_m["kickoff_utc"] = pd.to_datetime(all_m["kickoff_utc"]).dt.tz_localize(None)
    # Also fetch open_play / set_play / xgot if evaluating single-team primary table
    has_full_cols = all(c in all_m.columns for c in ("open_play_xg_for", "set_play_xg_for", "set_play_xg_against", "xgot_for", "xgot_against"))

    # Select chronological evaluation rows (home perspective in corpus to avoid double-counting identical games)
    eval_pool = all_m[all_m["is_home"].astype(bool)].copy() if corpus_conn is not None else all_m.copy()
    if len(eval_pool) > max_eval_matches:
        eval_pool = eval_pool.tail(max_eval_matches).copy()

    records: List[Dict[str, Any]] = []
    neutral_fatigue = compute_fatigue_multipliers(
        rest_hours=None, rest_diff_hours=None, travel_km_7d=0.0, prev_et=False, prev_red_mins=0, prev_low_poss=False
    )

    for _, row in eval_pool.iterrows():
        tid = int(row["team_id"])
        oid = int(row["opponent_id"])
        mid = int(row["match_id"])
        ko_dt = row["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
        is_home = bool(row["is_home"])

        prior_m = all_m[(all_m["team_id"].astype(int) == tid) & (all_m["kickoff_utc"] < ko_dt)].copy()
        if len(prior_m) < int(min_prior_matches):
            continue

        # Ensure baseline columns exist cleanly even on corpus fact_team_match_context
        if not has_full_cols:
            prior_m["open_play_xg_for"] = prior_m["npxg_for"] * 0.78
            prior_m["set_play_xg_for"] = prior_m["npxg_for"] * 0.22
            prior_m["set_play_xg_against"] = prior_m["npxg_against"] * 0.22
            prior_m["xgot_for"] = prior_m["xg_for"]
            prior_m["xgot_against"] = prior_m["xg_against"]

        baseline = compute_baseline_from_matches(prior_m, cfg)
        opp_info = _rolling_opp_baseline_before(all_m, oid, ko_dt, cfg)

        # Base expectation & scoreline (E1 + E2 only)
        base_exp = compute_match_expectation(
            baseline=baseline, opp_info=opp_info, is_home=is_home, fatigue=neutral_fatigue, cfg=cfg
        )
        b_hl = base_exp["headline"]
        b_raw = base_exp["raw_metrics"]
        base_sc = compute_poisson_scoreline_matrix(
            expected_npxg_for=float(b_hl["expected_npxg_for"]),
            expected_npxg_against=float(b_hl["expected_npxg_against"]),
            expected_finishing_edge=float(b_raw["finishing_edge"]),
            expected_gk_prevented=float(b_raw["gk_goals_prevented"]),
        )

        # Full expectation (+ Engine 3 strictly causal at `ko_dt`)
        local_cfg = dict(cfg)
        local_cfg["fotmob_team_id"] = tid
        our_coach = build_coach_tactical_profile(eval_conn, tid, cutoff_utc=ko_dt)
        opp_coach = build_coach_tactical_profile(eval_conn, oid, cutoff_utc=ko_dt)
        env_ctx, _ = build_environment_context(
            team_conn=eval_conn,
            cfg=local_cfg,
            opponent_conn=eval_conn,
            opponent_id=oid,
            target_comp_id=int(cfg.get("fotmob_league_id", 55)),
            target_comp_name=str(row.get("competition", "")),
            target_kickoff_utc=ko_dt,
            target_match_id=mid,
            cutoff_utc=ko_dt,
        )
        tact_field, _, _ = build_cross_matchup_state(
            team_conn=eval_conn,
            cfg=local_cfg,
            our_coach=our_coach,
            opp_coach=opp_coach,
            environment_ctx=env_ctx,
            opponent_conn=eval_conn,
            corpus_conn=corpus_conn,
            opponent_id=oid,
            cutoff_utc=ko_dt,
        )

        full_exp = compute_match_expectation(
            baseline=baseline,
            opp_info=opp_info,
            is_home=is_home,
            fatigue=neutral_fatigue,
            cfg=cfg,
            tactical_deltas=tact_field.get("tactical_deltas"),
            env_deltas=env_ctx.get("environment_deltas"),
        )
        f_hl = full_exp["headline"]
        f_raw = full_exp["raw_metrics"]
        gks = tact_field.get("starting_goalkeepers") or {}
        full_sc = compute_poisson_scoreline_matrix(
            expected_npxg_for=float(f_hl["expected_npxg_for"]),
            expected_npxg_against=float(f_hl["expected_npxg_against"]),
            expected_finishing_edge=float(f_raw["finishing_edge"]),
            expected_gk_prevented=None if gks.get("our_gk_goals_prevented_p90") is not None else float(f_raw["gk_goals_prevented"]),
            our_gk_goals_prevented_p90=gks.get("our_gk_goals_prevented_p90"),
            opp_gk_goals_prevented_p90=gks.get("opp_gk_goals_prevented_p90"),
        )

        act_gf = int(row["goals_for"])
        act_ga = int(row["goals_against"])
        act_out = "W" if act_gf > act_ga else ("D" if act_gf == act_ga else "L")
        act_xgf = float(row["npxg_for"])
        act_xga = float(row["npxg_against"])

        b_op = base_sc["outcome_probs"]
        f_op = full_sc["outcome_probs"]
        b_p_true = max(float(b_op["win" if act_out == "W" else ("draw" if act_out == "D" else "loss")]), 1e-6)
        f_p_true = max(float(f_op["win" if act_out == "W" else ("draw" if act_out == "D" else "loss")]), 1e-6)

        records.append(
            {
                "match_id": mid,
                "team_id": tid,
                "opponent_id": oid,
                "base_npxg_mae": 0.5 * (abs(float(b_hl["expected_npxg_for"]) - act_xgf) + abs(float(b_hl["expected_npxg_against"]) - act_xga)),
                "full_npxg_mae": 0.5 * (abs(float(f_hl["expected_npxg_for"]) - act_xgf) + abs(float(f_hl["expected_npxg_against"]) - act_xga)),
                "base_rps": _rps_3way(float(b_op["win"]), float(b_op["draw"]), float(b_op["loss"]), act_out),
                "full_rps": _rps_3way(float(f_op["win"]), float(f_op["draw"]), float(f_op["loss"]), act_out),
                "base_logloss": -math.log(b_p_true),
                "full_logloss": -math.log(f_p_true),
                "base_acc": 1.0 if max(("W", "D", "L"), key=lambda o: b_op["win" if o == "W" else ("draw" if o == "D" else "loss")]) == act_out else 0.0,
                "full_acc": 1.0 if max(("W", "D", "L"), key=lambda o: f_op["win" if o == "W" else ("draw" if o == "D" else "loss")]) == act_out else 0.0,
            }
        )

    n_eval = len(records)
    if n_eval == 0:
        return {"available": False, "reason": "insufficient_prior_matches", "source_mode": source_mode, "n_eval_matches": 0}

    df_res = pd.DataFrame(records)
    if n_eval >= 60:
        power_tier = "CORPUS_POWERED"
    elif n_eval >= 30:
        power_tier = "MODERATE_SAMPLE"
    else:
        power_tier = "SMALL_SAMPLE_NON_DEGRADATION_CHECK"

    base_mae = round(float(df_res["base_npxg_mae"].mean()), 4)
    full_mae = round(float(df_res["full_npxg_mae"].mean()), 4)
    base_rps = round(float(df_res["base_rps"].mean()), 4)
    full_rps = round(float(df_res["full_rps"].mean()), 4)
    base_ll = round(float(df_res["base_logloss"].mean()), 4)
    full_ll = round(float(df_res["full_logloss"].mean()), 4)

    return {
        "available": True,
        "source_mode": source_mode,
        "statistical_power_tier": power_tier,
        "n_eval_matches": int(n_eval),
        "base_metrics": {
            "npxg_mae": base_mae,
            "rps": base_rps,
            "logloss": base_ll,
            "outcome_accuracy_pct": round(float(df_res["base_acc"].mean() * 100.0), 1),
        },
        "full_engine3_metrics": {
            "npxg_mae": full_mae,
            "rps": full_rps,
            "logloss": full_ll,
            "outcome_accuracy_pct": round(float(df_res["full_acc"].mean() * 100.0), 1),
        },
        "lift_vs_base": {
            "npxg_mae_delta": round(full_mae - base_mae, 4),
            "rps_delta": round(full_rps - base_rps, 4),
            "logloss_delta": round(full_ll - base_ll, 4),
            "non_degrading_mae": bool(full_mae <= base_mae + 0.02),
            "non_degrading_rps": bool(full_rps <= base_rps + 0.01),
        },
    }
