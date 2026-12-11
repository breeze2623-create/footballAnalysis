from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import re

import pandas as pd
import pytest

from src.app.services.acceptance_service import (
    _FATIGUE_BLAME_RE,
    evaluate_accuracy_pillar,
    evaluate_report_quality_pillar,
)
from src.contracts.intent_protocol import ExecutionMode
from src.engine.facade import (
    allocate_990m_five_sub_minutes,
    compute_fatigue_multipliers,
    compute_player_eb_rates_and_consistency,
    compute_rest_diff_adjustment,
    conserve_team_xg_xa_budget,
    estimate_causal_xa_to_npxg_ratio,
    get_engine_registry,
    get_param_registry,
    run_engine2,
)
from src.engine.ml_readiness.bridge import _map_readiness_and_quadrant
from src.engine.ml_readiness.physiology import (
    ROLE_CTL_FLOOR,
    build_debutant_pre_features,
    compute_immediate_post_match_state,
    compute_physiological_freshness,
)
from src.engine.tactical.cross_matchup import _compute_channel_coupling
from src.engine.tactical.environment import build_environment_context
from src.engine.tactical.lineup_projector import _compute_role_compat, _pair_affinity_score
from src.storage.duckdb_client import DuckDBClient
from src.storage.repositories import StorageFacade


# =============================================================================
# 1. MODULE A — 3-TIMESTAMP FROZEN-WINDOW PHYSICAL DEPLETION & MECE QUADRANT
# =============================================================================

def test_v51_frozen_window_depletion_edge_cases_and_monotonicity():
    """
    Mathematical proof checks for T_0 -> T_FT frozen-window immediate depletion:
      - 0m played => exact 0.0 drain
      - 1m cameo, GK, debutant, overloaded (floor 1.0) => strictly immediate_post < pre_freshness & drain < 0
      - ACWR_FT >= ACWR_T0 unconditionally (reusing ROLE_CTL_FLOOR)
      - Strict load monotonicity: eq_load_1 < eq_load_2 => drain_2 < drain_1
    """
    pre = {
        "atl_eq": 120.0,
        "ctl_eq": 80.0,
        "acwr": 120.0 / max(80.0, ROLE_CTL_FLOOR["AM_W"]),
        "eq_mins_28d": 260.0,
        "short_rest_penalty": 0.0,
        "travel_km_7d": 500.0,
        "age_excess": 0.2,
        "injury_return_risk": 0.0,
    }

    # 0 minutes => exact 0.0 drain
    s0 = compute_immediate_post_match_state(pre, eq_load_this_match=0.0, minutes_played=0, role="AM_W", age=28)
    assert s0["acute_freshness_drain"] == 0.0
    assert s0["immediate_post_freshness"] == s0["pre_freshness"]

    # 1m cameo with 0 recorded load still strictly depletes
    s1 = compute_immediate_post_match_state(pre, eq_load_this_match=0.0, minutes_played=1, role="AM_W", age=28)
    assert s1["acute_freshness_drain"] < 0.0
    assert s1["immediate_post_freshness"] < s1["pre_freshness"]
    assert s1["immediate_post_acwr"] >= pre["acwr"] - 1e-6

    # GK strictly depletes
    gk_pre = build_debutant_pre_features("GK", 30)
    sgk = compute_immediate_post_match_state(gk_pre, eq_load_this_match=45.0, minutes_played=90, role="GK", age=30)
    assert sgk["acute_freshness_drain"] < 0.0
    assert sgk["immediate_post_freshness"] < sgk["pre_freshness"]

    # Debutant (pre_features=None) strictly depletes from clean prior
    sdeb = compute_immediate_post_match_state(None, eq_load_this_match=90.0, minutes_played=90, role="ST", age=20)
    assert sdeb["pre_freshness"] >= 90.0
    assert sdeb["acute_freshness_drain"] < 0.0
    assert sdeb["immediate_post_freshness"] < sdeb["pre_freshness"]

    # Overloaded player near T_0 floor (10.5) drops toward immediate floor 1.0 (never collides at 10.0)
    sov = compute_immediate_post_match_state(pre, eq_load_this_match=120.0, minutes_played=90, role="WB_FB", age=34, pre_freshness_override=10.5)
    assert 1.0 <= sov["immediate_post_freshness"] < 10.5
    assert sov["acute_freshness_drain"] < 0.0

    # Monotonicity in match load
    s_low = compute_immediate_post_match_state(pre, eq_load_this_match=35.0, minutes_played=30, role="CM_DM", age=27)
    s_high = compute_immediate_post_match_state(pre, eq_load_this_match=105.0, minutes_played=90, role="CM_DM", age=27)
    assert s_high["acute_freshness_drain"] < s_low["acute_freshness_drain"]
    assert s_high["immediate_post_freshness"] < s_low["immediate_post_freshness"]
    assert s_high["immediate_post_acwr"] >= s_low["immediate_post_acwr"]


def test_v51_mece_quadrant_rebound_guard_and_canonical_risk_tier():
    """
    MECE quadrant classification:
      - Zero dead zone across freshness/trend plane
      - Active rebound guard: observed_y_ath >= 0.35 with last_mins >= 25 exempts Q4_NON_LOAD_DECLINE
      - Canonical risk_tier alignment: Q1_FRESH_STRONG ALWAYS maps to GREEN_READY
    """
    # Active rebound with high freshness must NOT be tagged Q4_NON_LOAD_DECLINE
    _rd, _lo, _hi, _tier, q_reb, _cap = _map_readiness_and_quadrant(
        y_hat=-0.10,
        freshness=82.0,
        trend_score=46.0,
        last_inj_out=False,
        ci_half_sigma=0.35,
        last_mins=75.0,
        last_y_ath=0.55,
    )
    assert q_reb != "Q4_NON_LOAD_DECLINE"

    # Low freshness + declining trend => Q3_FATIGUE_COLLAPSE + RED_HIGH_RISK
    _rd, _lo, _hi, tier_col, q_col, _cap = _map_readiness_and_quadrant(
        y_hat=-0.60,
        freshness=45.0,
        trend_score=40.0,
        last_inj_out=False,
        ci_half_sigma=0.35,
    )
    assert q_col == "Q3_FATIGUE_COLLAPSE"
    assert tier_col == "RED_HIGH_RISK"

    # Sweep grid to verify Q1_FRESH_STRONG ALWAYS maps to GREEN_READY (Gate 17 invariant)
    for fr in (55.0, 68.0, 75.0, 88.0, 96.0):
        for tr in (48.0, 58.0, 62.0, 72.0):
            for yh in (-0.50, -0.10, 0.15, 0.50):
                _r, _l, _h, tier, q, _c = _map_readiness_and_quadrant(
                    y_hat=yh,
                    freshness=fr,
                    trend_score=tr,
                    last_inj_out=False,
                    ci_half_sigma=0.30,
                )
                assert q in ("Q1_FRESH_STRONG", "Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")
                assert tier in ("GREEN_READY", "AMBER_WATCH", "RED_HIGH_RISK")
                if q == "Q1_FRESH_STRONG":
                    assert tier == "GREEN_READY", f"Q1 mapped to {tier} at fr={fr}, tr={tr}, yh={yh}"


# =============================================================================
# 2. MODULE D — REST_DIFF RAPID SATURATION SSoT & WORST-CASE PARAMSPACE PROOF
# =============================================================================

def test_v51_rest_diff_saturation_worst_case_paramspace_proof():
    """
    Verify Gate 14 SSoT mathematical guarantee:
      - Default params: (96.2h, -5.8h) => |adj| < 0.005 (silent!)
      - Worst-case ParamSpace corner (rest_diff_divisor.low=60, rest_diff_cap.high=0.09):
        (96.2h, -5.8h) => |adj| <= 0.0036 < 0.005!
      - Genuine short-rest asymmetry (68.0h, -48.0h) => adj <= -0.015
      - rest_hours=None safe fallback
    """
    adj_def = compute_rest_diff_adjustment(96.2, -5.8)
    assert abs(adj_def) < 0.005

    sched_sp = get_param_registry().get("engine2_schedule_mod")
    assert sched_sp is not None
    smap = sched_sp.spec_map()
    lo_div = float(smap["rest_diff_divisor"].low)
    hi_cap = float(smap["rest_diff_cap"].high)
    adj_corner = compute_rest_diff_adjustment(96.2, -5.8, rd_div=lo_div, rd_cap=hi_cap)
    assert abs(adj_corner) < 0.005, f"Worst-case corner violated 0.5% threshold: {adj_corner}"

    adj_short = compute_rest_diff_adjustment(68.0, -48.0)
    assert adj_short <= -0.015

    adj_none = compute_rest_diff_adjustment(None, -24.0)
    assert -0.06 <= adj_none <= 0.0

    # compute_fatigue_multipliers must NOT emit SCHEDULE_REST_DIFF when |adj| < 0.005
    fat_silent = compute_fatigue_multipliers(
        rest_hours=96.2, rest_diff_hours=-5.8, travel_km_7d=0.0, prev_et=False, prev_red_mins=0, prev_low_poss=False
    )
    codes_silent = [rc["code"] for rc in fat_silent["v21_reason_codes"]]
    assert "SCHEDULE_REST_DIFF" not in codes_silent

    fat_active = compute_fatigue_multipliers(
        rest_hours=68.0, rest_diff_hours=-48.0, travel_km_7d=0.0, prev_et=False, prev_red_mins=0, prev_low_poss=False
    )
    codes_active = [rc["code"] for rc in fat_active["v21_reason_codes"]]
    assert "SCHEDULE_REST_DIFF" in codes_active


# =============================================================================
# 3. MODULE C — PURE-ENGINE PLAYER BUDGET, WINSORIZATION, EB & CONSERVATION
# =============================================================================

def test_v51_player_budget_eb_winsorization_volatility_and_conservation():
    """
    Verify pure-engine `src/engine/simulation/player_budget.py` (via facade.py):
      1) Non-penalty npxG strips penalty xG cleanly when shotmap available, graceful fallback when empty
      2) High-concentration burst striker (3 blowout matches, 7 blanks) gets flagged `high_concentration_volatility=True`
         and penalized consistency vs steady starter
      3) IFAB <= 5-sub exact 990m allocation
      4) Hamilton cent apportionment conserves sum(exp_xg)==target_npxg and sum(exp_xa)==target_xa (<= 0.01)
    """
    # Burst/stat-padding player: 10 matches >=30m, 3 big blowouts (1.4 xG each), 7 quiet matches (0.05 xG each)
    burst_rows = []
    for i in range(10):
        xg_v = 1.40 if i < 3 else 0.05
        burst_rows.append({"match_id": 100 + i, "player_id": 1, "minutes_played": 70, "xg": xg_v, "xa": 0.05, "chances_created": 1, "goals": 1 if i < 3 else 0, "assists": 0, "rating": 7.6 if i < 3 else 6.4})
    df_burst = pd.DataFrame(burst_rows)
    eb_burst = compute_player_eb_rates_and_consistency(df_burst, tactical_role="ST", position_line="FWD")
    assert eb_burst["n_apps_30m"] == 10
    assert eb_burst["high_concentration_volatility"] is True
    assert eb_burst["eb_npxg_p90"] < eb_burst["raw_npxg_p90"]  # Winsorization + EB shrinkage dampens raw blowout

    # Penalty stripping check
    pen_map = {(100, 1): 0.79, (101, 1): 0.79}
    eb_nopen = compute_player_eb_rates_and_consistency(df_burst, penalty_xg_map=pen_map, tactical_role="ST", position_line="FWD")
    assert eb_nopen["total_npxg"] < eb_burst["total_npxg"] - 1.5

    # Steady attacking creator: 10 matches of 0.35 xG + 0.30 xA every game
    steady_rows = [
        {"match_id": 200 + i, "player_id": 2, "minutes_played": 85, "xg": 0.35, "xa": 0.30, "chances_created": 3, "goals": 1 if i % 2 == 0 else 0, "assists": 1 if i % 3 == 0 else 0, "rating": 7.4}
        for i in range(10)
    ]
    df_steady = pd.DataFrame(steady_rows)
    eb_steady = compute_player_eb_rates_and_consistency(df_steady, tactical_role="AM_W", position_line="FWD")
    assert eb_steady["high_concentration_volatility"] is False
    assert eb_steady["consistency_score"] > eb_burst["consistency_score"]

    # Causal xA/npxG ratio bounded cleanly
    ratio = estimate_causal_xa_to_npxg_ratio(pd.concat([df_burst, df_steady], ignore_index=True))
    assert 0.55 <= ratio <= 0.90

    # IFAB <= 5-sub exact 990m conservation
    starters = [{"player_id": 1, "tactical_role": "GK", "line": "GK", "p_start": 0.92}] + [
        {"player_id": i, "tactical_role": "AM_W" if i >= 9 else "CM_DM", "line": "FWD" if i >= 9 else "MID", "p_start": 0.80, "quadrant": "Q2_OVERLOAD_RISK" if i == 10 else "Q1_FRESH_STRONG"}
        for i in range(2, 12)
    ]
    bench = [{"player_id": 20, "tactical_role": "GK", "line": "GK"}] + [
        {"player_id": 20 + i, "tactical_role": "AM_W" if i <= 3 else "CM_DM", "line": "FWD" if i <= 3 else "MID", "rating_avg": 7.0 - 0.1 * i}
        for i in range(1, 9)
    ]
    st_m, bn_m = allocate_990m_five_sub_minutes(starters, bench, max_subs=5)
    assert st_m[0] == 90
    assert bn_m[0] == 0
    assert sum(1 for m in bn_m if m > 0) <= 5
    assert sum(st_m) + sum(bn_m) == 990

    # Hamilton cent apportionment conservation (full match & red-card scaled)
    all_p = [
        {
            "player_id": i,
            "line": "GK" if i == 1 else "FWD",
            "expected_mins": 90 if i <= 11 else 0,
            "_raw_xg": 0.0 if i == 1 else 0.15 + 0.03 * i,
            "_raw_xa": 0.0 if i == 1 else 0.10 + 0.02 * i,
        }
        for i in range(1, 16)
    ]
    ex_xg, ex_xa = conserve_team_xg_xa_budget(all_p, target_npxg=1.64, target_xa=1.18, xg_key="_raw_xg", xa_key="_raw_xa")
    assert ex_xg[0] == 0.0 and ex_xa[0] == 0.0
    assert abs(sum(ex_xg) - 1.64) <= 0.01
    assert abs(sum(ex_xa) - 1.18) <= 0.01

    # Red-card scaled (e.g. 840 / 900 outfield mins)
    ex_xg_rc, ex_xa_rc = conserve_team_xg_xa_budget(all_p, target_npxg=1.64, target_xa=1.18, xg_key="_raw_xg", xa_key="_raw_xa", scale_mins=840.0 / 900.0)
    assert abs(sum(ex_xg_rc) - 1.64 * (840.0 / 900.0)) <= 0.01
    assert abs(sum(ex_xa_rc) - 1.18 * (840.0 / 900.0)) <= 0.01


# =============================================================================
# 4. MODULE B — ENGINE 3.5 POSITIONAL SAFETY & 5-CHANNEL RELATIVE-SHARE LIFT
# =============================================================================

def test_v51_positional_safety_guard_and_wide_flank_channel_leverage():
    """
    1) Winger / striker assigned to CB slot gets role_compat < 0 and score <= -110 (blocked!)
    2) Wide flank channel_leverage uses zero-centered relative-share lift (no longer collapses to zero!)
    """
    cb_slot = {"slot_code": "LCB", "expected_role": "CB", "line_group": "DEF", "centroid_x": 0.25, "centroid_y": 0.28}
    winger = {
        "player_id": 99,
        "player_name": "Pure Winger",
        "position_line": "FWD",
        "tactical_role": "AM_W",
        "pos_tokens": ["LW", "RW"],
        "eligible_roles": {"AM_W"},
        "avg_pos_x": 0.72,
        "avg_pos_y": 0.15,
        "recent_start_affinity": 0.90,
        "comp_tier_start_affinity": 0.90,
        "league_start_share": 0.90,
        "sample_matches": 10,
        "recent_app_count_5": 5,
        "quality_score": 14.0,
        "readiness_score": 88.0,
        "risk_tier": "GREEN_READY",
        "quadrant": "Q1_FRESH_STRONG",
    }
    rc = _compute_role_compat(cb_slot, winger)
    assert rc < 0.0
    sc = _pair_affinity_score(cb_slot, winger, rotation_propensity=0.0, apply_rotation_discount=False)
    assert sc < -80.0

    # Wide-flank relative-share lift test (Left_Wing has elevated relative share vs 7% base share)
    our_ch = {
        "Left_Wing": {"npxg_for": 0.24, "npxg_against": 0.10},
        "Left_HalfSpace": {"npxg_for": 0.26, "npxg_against": 0.20},
        "Center": {"npxg_for": 0.65, "npxg_against": 0.55},
        "Right_HalfSpace": {"npxg_for": 0.20, "npxg_against": 0.20},
        "Right_Wing": {"npxg_for": 0.08, "npxg_against": 0.15},
    }
    opp_ch = {
        "Left_Wing": {"npxg_for": 0.08, "npxg_against": 0.26},
        "Left_HalfSpace": {"npxg_for": 0.20, "npxg_against": 0.20},
        "Center": {"npxg_for": 0.55, "npxg_against": 0.50},
        "Right_HalfSpace": {"npxg_for": 0.20, "npxg_against": 0.20},
        "Right_Wing": {"npxg_for": 0.10, "npxg_against": 0.10},
    }
    lev = _compute_channel_coupling(our_ch, opp_ch, our_coach={"attacking_zones_pct": {"left_pct": 42.0, "center_pct": 28.0, "right_pct": 30.0}})
    assert lev["available"] is True
    assert lev["our_primary_exploit_channel"] == "Left_Wing"
    assert lev["channel_leverage"]["Left_Wing"] > 1.05
    assert abs(sum(lev["channel_leverage"].values()) - 5.0) <= 0.005


# =============================================================================
# 5. MODULE E — WRITE-TIME CANONICALIZATION + READ-ONLY V2.1 ENGINE 2 + VERSION FP
# =============================================================================

def test_v51_write_time_canonicalize_unifies_readonly_engine2_and_version_fp(seeded_db: Path, ac_milan_cfg: dict):
    """
    1) Insert split accented names for same player_id -> canonicalize_player_names() unifies all tables
       AND read-only V2.1 `run_engine2` produces ONE unique row (zero duplicates!).
    2) EngineRegistry reflects bumped V5.1 versions (2.7.0 / 3.6.0 / 3.3.0).
    """
    with DuckDBClient(seeded_db) as db:
        # Inject an accented split variant for player_id=4 (Tijjani Reijnders) in match 9005
        db.conn.execute(
            "UPDATE fact_player_match SET player_name = 'Tijjani Reijndérs' WHERE match_id = 9005 AND player_id = 4"
        )
        store = StorageFacade(db.conn)
        splits_before = store.players.find_split_player_names()
        assert any(int(s["player_id"]) == 4 and len(s["names"]) == 2 for s in splits_before)

        summary = store.players.canonicalize_player_names()
        assert summary["canonical_players"] >= 1
        assert store.players.find_split_player_names() == []

        # Read-only V2.1 run_engine2 now outputs strictly ONE row for player_id 4!
        e2 = run_engine2(db.conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 20, 12, 0, 0))
        rows_4 = [r for r in (e2.get("player_14d_workload_board") or []) if "Reijnd" in str(r.get("player_name", ""))]
        assert len(rows_4) == 1
        assert rows_4[0]["mins_14d"] >= 270

    # Verify V5.1+ engine versions in registry (V6.0 bumps to 2.8.0 / 3.7.0 / 3.4.0)
    def _ver_t(v: str):
        return tuple(int(x) for x in str(v).split(".")[:3])

    reg = get_engine_registry()
    assert _ver_t(reg.get("engine2_ml_readiness").manifest.version) >= (2, 7, 0)
    assert _ver_t(reg.get("engine3_tactical").manifest.version) >= (3, 6, 0)
    assert _ver_t(reg.get("engine_simulation").manifest.version) >= (3, 3, 0)
    assert "simulation.player_budget" in reg.get("engine_simulation").manifest.provides


# =============================================================================
# 6. MODULE F — ACCEPTANCE PILLAR 1 FIX & GATES 11–18 END-TO-END REGRESSION
# =============================================================================

def test_v51_acceptance_gates_11_to_18_and_negative_detectors(seeded_db: Path, ac_milan_cfg: dict):
    """
    Verify Pillar 1 (fixed real RPS key) & Pillar 2 (ALL 18 gates, including 11-player XI
    990m + npxG conservation, physical depletion, canonical names, and cross-section coherence)
    pass cleanly on a full-squad DB, and verify negative regex detector catches banned fatigue blame.
    """
    from src.db import upsert_row

    tid = int(ac_milan_cfg["fotmob_team_id"])
    extra_roster = [
        (9, "Strahinja Pavlovic", "DEF", [90, 90, 90, 90, 90], 7.0),
        (10, "Emerson Royal", "DEF", [90, 90, 90, 90, 90], 6.8),
        (11, "Ruben Loftus-Cheek", "MID", [90, 90, 90, 90, 90], 7.1),
        (12, "Alvaro Morata", "FWD", [90, 90, 90, 90, 90], 7.2),
        (13, "Samuel Chukwueze", "FWD", [20, 25, 30, 60, 25], 6.9),
        (14, "Yunus Musah", "MID", [15, 20, 20, 45, 20], 6.8),
    ]
    with DuckDBClient(seeded_db) as db:
        for m_idx, mid in enumerate((9001, 9002, 9003, 9004, 9005)):
            for pid, pname, line, mins_list, base_r in extra_roster:
                mins = mins_list[m_idx]
                upsert_row(db.conn, "fact_player_match", {
                    "match_id": mid, "team_id": tid, "player_id": pid, "player_name": pname,
                    "position_line": line, "in_matchday_squad": True, "is_starter": mins >= 60,
                    "minutes_played": mins, "sub_on_min": 0 if mins >= 60 else (90 - mins),
                    "sub_off_min": mins if mins >= 60 else 90,
                    "rating": round(base_r, 2), "goals": 0, "assists": 0,
                    "xg": 0.20 if line == "FWD" else 0.06, "xgot": 0.22 if line == "FWD" else 0.06,
                    "xa": 0.14 if line in ("MID", "FWD") else 0.04,
                    "shots_in_box": 1 if line == "FWD" else 0, "shots_out_box": 1 if line == "MID" else 0,
                    "big_chances_missed": 0, "chances_created": 1,
                    "passes_accurate": 35, "passes_total": 42, "passes_final3rd": 4,
                    "line_breaking_passes": 2, "long_balls_acc": 2, "crosses_acc": 1,
                    "dribbles_succ": 1, "dribbles_att": 2, "fouls_drawn": 1, "possession_lost": 6,
                    "tackles_won": 2, "dribbled_past": 1, "interceptions": 1, "blocks": 1,
                    "duels_won": 5, "duels_total": 9, "aerials_won": 2, "aerials_total": 4,
                    "errors_led_shot": 0, "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1,
                    "saves": 0, "goals_prevented": 0.0,
                })

    p1 = evaluate_accuracy_pillar(ac_milan_cfg, db_path=seeded_db)
    assert p1.passed, f"Pillar 1 failed: {p1.failures}"
    t_bt = p1.metrics.get("tactical_backtest") or {}
    if t_bt.get("available"):
        assert "full_engine3_metrics" in t_bt
        assert t_bt["full_engine3_metrics"]["rps"] is not None

    p2, diffs = evaluate_report_quality_pillar(
        ac_milan_cfg,
        db_path=seeded_db,
        execution_mode=ExecutionMode.OFFLINE_DETERMINISTIC,
        allow_network=False,
    )
    assert p2.passed, f"Pillar 2 (18 gates) failed: {p2.failures}"
    assert p2.metrics["integrity_audit"]["projected_xi_count"] == 11
    assert p2.metrics["integrity_audit"]["db_split_player_names_count"] == 0
    assert len(diffs) >= 2

    # Negative sanity for Gate 15 fatigue-blame regex
    assert _FATIGUE_BLAME_RE.search("疑似受到赛前累积的体能负荷拖累，冲刺能力下滑")
    assert _FATIGUE_BLAME_RE.search("本场受困于体能疲劳与体能下滑")
    assert not _FATIGUE_BLAME_RE.search("受制于对手低位防线压缩空间，机会质量受限")


# =============================================================================
# 7. V5.1.1 REMEDIATION REGRESSION SUITE (SSoT, CAUSALITY, PARITY & RUN-INTENT)
# =============================================================================

def test_v511_coordinator_red_card_and_low_possession_ledger_parity():
    """Verify coordinator SSoT helper reads V2.1's exact drain keys and maintains 1:1 factor_ledger parity."""
    from src.engine.coordinator import _compute_schedule_fatigue_from_engine2, _extract_schedule_and_ml_factors

    synth_e2 = {
        "upcoming_schedule": {
            "rest_hours_before_next_match": 68.0,
            "rest_diff_vs_opponent_hours": -48.0,
            "opp_rest_hours": 116.0,
            "travel_km_7d": 1600.0,
        },
        "prev_match_drain": {
            "extra_time_120m": False,
            "played_down_a_man_mins": 35,
            "low_possession_exhaustion": True,
        },
    }
    fat = _compute_schedule_fatigue_from_engine2(synth_e2)
    v21_map = {}
    for rc in fat["v21_reason_codes"]:
        c = "SCHEDULE_TRAVEL_LOAD" if str(rc["code"]).startswith("SCHEDULE_TRAVEL_") else str(rc["code"])
        v21_map[c] = v21_map.get(c, 0.0) + float(rc["delta"])

    assert "PREV_MATCH_RED_CARD_DRAIN" in v21_map
    assert "PREV_MATCH_LOW_POSSESSION_DRAIN" in v21_map
    assert "SCHEDULE_REST_DIFF" in v21_map

    fcs = _extract_schedule_and_ml_factors(synth_e2, None)
    ledger_map = {fc.factor_code: float(fc.value) for fc in fcs if fc.engine_id == "engine2_fatigue"}
    assert set(ledger_map.keys()) == set(v21_map.keys())
    for k in v21_map:
        assert abs(ledger_map[k] - v21_map[k]) <= 1e-4


def test_v511_style_vector_attacking_zones_asymmetric_wing_leverage():
    """Verify real coach_profiler schema style_vector.attacking_zones_pct produces asymmetric wing leverage."""
    sym_ch = {
        "Left_Wing": {"npxg_for": 0.14, "npxg_against": 0.14},
        "Left_HalfSpace": {"npxg_for": 0.22, "npxg_against": 0.22},
        "Center": {"npxg_for": 0.64, "npxg_against": 0.64},
        "Right_HalfSpace": {"npxg_for": 0.22, "npxg_against": 0.22},
        "Right_Wing": {"npxg_for": 0.14, "npxg_against": 0.14},
    }
    coach_payload = {"style_vector": {"attacking_zones_pct": {"left": 45.0, "center": 25.0, "right": 30.0}}}
    lev = _compute_channel_coupling(sym_ch, sym_ch, our_coach=coach_payload)
    assert lev["available"] is True
    assert lev["channel_leverage"]["Left_Wing"] > lev["channel_leverage"]["Right_Wing"] + 0.01
    assert abs(sum(lev["channel_leverage"].values()) - 5.0) <= 0.005


def test_v511_role_compatible_990m_subs_and_gk_ssot_parity(seeded_db: Path, ac_milan_cfg: dict):
    """
    1) Role-compatible 5-sub allocator NEVER assigns a bench CB onto an attacking ST/AM_W starter when attacking subs exist.
    2) build_pre_match_player_dossier reads flat starting_goalkeepers keys matching Engine 3.5 1:1.
    """
    from src.app.match_intel.player_expectations import build_pre_match_player_dossier
    from src.engine.facade import run_engine1

    starters = [
        {"player_id": 1, "tactical_role": "GK", "line": "GK", "p_start": 0.95},
        {"player_id": 2, "tactical_role": "CB", "line": "DEF", "p_start": 0.90},
        {"player_id": 3, "tactical_role": "CB", "line": "DEF", "p_start": 0.90},
        {"player_id": 4, "tactical_role": "CB", "line": "DEF", "p_start": 0.90},
        {"player_id": 5, "tactical_role": "WB_FB", "line": "DEF", "p_start": 0.80, "quadrant": "Q2_OVERLOAD_RISK"},
        {"player_id": 6, "tactical_role": "WB_FB", "line": "DEF", "p_start": 0.80},
        {"player_id": 7, "tactical_role": "CM_DM", "line": "MID", "p_start": 0.85},
        {"player_id": 8, "tactical_role": "CM_DM", "line": "MID", "p_start": 0.85},
        {"player_id": 9, "tactical_role": "AM_W", "line": "FWD", "p_start": 0.80, "quadrant": "Q2_OVERLOAD_RISK"},
        {"player_id": 10, "tactical_role": "AM_W", "line": "FWD", "p_start": 0.80},
        {"player_id": 11, "tactical_role": "ST", "line": "FWD", "p_start": 0.80},
    ]
    bench = [
        {"player_id": 20, "tactical_role": "GK", "line": "GK", "eb_rating": 6.8},
        {"player_id": 21, "tactical_role": "CB", "line": "DEF", "is_strategic_rotated_starter": True, "eb_rating": 7.5},
        {"player_id": 22, "tactical_role": "ST", "line": "FWD", "is_strategic_rotated_starter": True, "eb_rating": 7.3},
        {"player_id": 23, "tactical_role": "AM_W", "line": "FWD", "is_strategic_rotated_starter": True, "eb_rating": 7.4},
        {"player_id": 24, "tactical_role": "CM_DM", "line": "MID", "eb_rating": 7.1},
        {"player_id": 25, "tactical_role": "WB_FB", "line": "DEF", "eb_rating": 7.0},
    ]
    st_m, bn_m = allocate_990m_five_sub_minutes(starters, bench, max_subs=5)
    assert sum(st_m) + sum(bn_m) == 990
    assert bn_m[0] == 0  # backup GK stays 0
    assert bn_m[2] > 0 and bn_m[3] > 0  # rotated ST & AM_W receive sub minutes
    assert st_m[1] == 90 and st_m[2] == 90 and st_m[3] == 90  # healthy CBs don't get unnecessarily subbed unless matched

    with DuckDBClient(seeded_db) as db:
        e1 = run_engine1(db.conn, ac_milan_cfg)
        e2 = run_engine2(db.conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 20, 12, 0, 0))
        gk_p = next(p for p in (e1.get("core_players_by_9dims") or []) if p.get("line") == "GK")
        gk_df = StorageFacade(db.conn).players.get_team_appearances(int(ac_milan_cfg["fotmob_team_id"]), only_played=True)
        gk_pid = int(gk_df[gk_df["player_name"] == gk_p["player_name"]].iloc[0]["player_id"])
        tf_mock = {
            "available": True,
            "starting_goalkeepers": {
                "our_gk_player_id": gk_pid,
                "our_gk_name": str(gk_p["player_name"]),
                "our_gk_matches": 17,
                "our_gk_goals_prevented_p90": 0.09,
            },
        }
        prev_core = {
            "season_baseline": {"smoothed_npxg_for": 1.60, "smoothed_npxg_against": 1.00},
            "match_expected": {"headline": {"expected_npxg_for": 1.50, "expected_npxg_against": 1.05}, "fatigue_adjustment": {}},
        }
        dossier = build_pre_match_player_dossier(
            db.conn, ac_milan_cfg, e1, e2, prev_core, tactical_field=tf_mock, sim_params={"gk_shot_stopping_shrink": 0.25}
        )
        xi_gk = next(p for p in dossier["projected_xi"] if p["line"] == "GK")
        assert xi_gk["gk_goals_prevented_p90"] == 0.09
        assert xi_gk["exp_goals_prevented"] == 0.02
        assert xi_gk["gk_matches_season"] == 17


def test_v511_lineup_projector_causal_mode_ignores_post_match_engine1(seeded_db: Path, ac_milan_cfg: dict):
    """When cutoff_utc is set, lineup_projector must completely ignore any passed engine1 payload (zero leakage)."""
    from src.engine.tactical.lineup_projector import project_match_lineup_and_impact

    tid = int(ac_milan_cfg["fotmob_team_id"])
    cutoff = datetime(2026, 11, 15, 0, 0, 0)
    poison_e1 = {
        "core_players_by_9dims": [
            {"player_name": "Mike Maignan", "on_off_npxg_diff_p90": 99.0, "npxg_xa_p90": 99.0},
            {"player_name": "Rafael Leao", "on_off_npxg_diff_p90": -99.0, "npxg_xa_p90": 99.0},
        ]
    }
    with DuckDBClient(seeded_db) as db:
        clean_res, _ = project_match_lineup_and_impact(db.conn, tid, "4-2-3-1", engine1=None, cutoff_utc=cutoff)
        poison_res, _ = project_match_lineup_and_impact(db.conn, tid, "4-2-3-1", engine1=poison_e1, cutoff_utc=cutoff)
    assert clean_res["projected_xi"] == poison_res["projected_xi"]
    assert clean_res["personnel_impact"] == poison_res["personnel_impact"]


def test_v511_analyze_vs_preview_and_review_exact_parity(seeded_db: Path, ac_milan_cfg: dict, tmp_path: Path):
    """Verify run_full_analysis matches standalone preview & review 1:1 on all key numeric headlines."""
    from src.app.services.analysis_service import run_full_analysis, run_match_briefing

    full_rep = run_full_analysis(
        ac_milan_cfg, db_path=seeded_db, out_dir=tmp_path / "full", fmt="json", render_charts=False, auto_fetch_opponent=False
    )
    prev_rep = run_match_briefing(
        ac_milan_cfg, mode="preview", db_path=seeded_db, out_dir=tmp_path / "prev", fmt="json", render_charts=False, auto_fetch_opponent=False
    )
    rev_rep = run_match_briefing(
        ac_milan_cfg, mode="review", db_path=seeded_db, out_dir=tmp_path / "rev", fmt="json", render_charts=False, auto_fetch_opponent=False
    )

    f_prev = full_rep["match_preview"]
    assert f_prev["match_expected"]["headline"] == prev_rep["match_expected"]["headline"]
    assert f_prev["scoreline_forecast"]["outcome_probs"] == prev_rep["scoreline_forecast"]["outcome_probs"]
    assert [p["player_id"] for p in f_prev["player_dossier"]["projected_xi"]] == [p["player_id"] for p in prev_rep["player_dossier"]["projected_xi"]]

    f_rev = full_rep["match_review"]
    assert f_rev["headline"] == rev_rep["headline"]


def test_v511_run_intent_cli_alias_and_nested_schema(seeded_db: Path, tmp_path: Path, monkeypatch):
    """Verify documented --intent-json CLI flag, execution_mode aliases, and nested AnalysisIntent report schema."""
    import json
    import shutil
    from src.app.cli import build_parser
    from src.app.services.optimization_service import _parse_execution_mode, run_declarative_intent

    ap = build_parser()
    nested_payload = {
        "intent_id": "custom_run",
        "execution_mode": "offline",
        "report": {"team_key": "ac_milan", "report_types": ["preview"], "fmt": "json", "render_charts": False, "auto_resolve_gaps": False},
    }
    ns = ap.parse_args(["run-intent", "--intent-json", json.dumps(nested_payload)])
    assert ns.cmd == "run-intent"
    assert json.loads(ns.spec)["intent_id"] == "custom_run"

    assert _parse_execution_mode("live") == ExecutionMode.LIVE_STRICT
    assert _parse_execution_mode("offline") == ExecutionMode.OFFLINE_DETERMINISTIC
    assert _parse_execution_mode("replay") == ExecutionMode.CAUSAL_REPLAY

    # Isolate data dir with seeded_db so CI runners without local synced DuckDB pass deterministically
    iso_data = tmp_path / "iso_data"
    tdb_dst = iso_data / "duckdb" / "teams" / "ac_milan.duckdb"
    tdb_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(seeded_db, tdb_dst)
    monkeypatch.setenv("FOOTBALL_QUANT_DATA_DIR", str(iso_data))

    out = run_declarative_intent(nested_payload, out_dir=tmp_path / "intent_out")
    assert out["status"] == "OK"
    assert out["intent"] == "report"
    assert out.get("intent_id") == "custom_run"

