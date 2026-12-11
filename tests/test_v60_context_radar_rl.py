from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from src.app.services.acceptance_service import (
    _FAKE_OPTICAL_RE,
    _V60_JARGON_RE,
    _extract_player_physical_radar_text,
    _run_gate19_synthetic_probes,
    _run_gate20_ball_security_probe,
    _run_gate21_etact_atl_independence_probe,
    _strip_markup_visible_text,
)
from src.app.services.analysis_service import run_match_briefing
from src.app.services.compatibility_service import run_compatibility_check
from src.common.paths import get_project_root, get_team_db_path
from src.common.config import load_team_config
from src.contracts.param_protocol import BreakingChangeLevel
from src.contracts.radar_protocol import SINGLE_MATCH_GK_AXES, SINGLE_MATCH_OUTFIELD_AXES
from src.engine.calibration.cv_splitter import (
    build_purged_expanding_folds,
    purge_mdp_transitions,
)
from src.engine.calibration.physical_rl_trainer import _fit_pevi_from_arrays
from src.engine.ml_readiness.rl_policy import evaluate_pevi_q_base_matrix
from src.engine.facade import (
    classify_fine_tactical_role,
    compute_context_expected_rating,
    compute_context_multipliers,
    compute_player_multidim_radar,
    compute_schedule_conservation,
    compute_single_match_effort_audit_row,
    evaluate_banister_mdp_q_base,
    get_param_registry,
    integrate_player_timeline,
    integrate_team_timeline,
    simulate_counterfactual_freshness,
)
from src.ingestion.fotmob_parser import PARSER_VERSION, _normalize_distance_km


def test_v60_parser_optical_unit_normalization_and_version():
    assert PARSER_VERSION == "6.0.0"
    assert _normalize_distance_km(10540, minutes_played=90) == pytest.approx(10.54, abs=1e-3)
    assert _normalize_distance_km(11.2, minutes_played=90) == pytest.approx(11.2, abs=1e-3)
    assert _normalize_distance_km(0, minutes_played=90) is None
    assert _normalize_distance_km(-2.5, minutes_played=90) is None
    assert _normalize_distance_km(25.0, minutes_played=90) is None
    assert _normalize_distance_km(10.5, minutes_played=0) is None
    assert _normalize_distance_km(None, minutes_played=90) is None


def test_v60_timeline_lpgo_exogenous_entry_gd_and_stoppage_time():
    events = [
        {"period": 1, "minute": 15, "added_time": 0, "event_type": "GOAL", "is_home": True, "player_id": 101},
        {"period": 1, "minute": 45, "added_time": 3, "event_type": "GOAL", "is_home": True, "player_id": 102},
        {"period": 2, "minute": 60, "added_time": 0, "event_type": "GOAL", "is_home": True, "player_id": 103},
        {"period": 2, "minute": 90, "added_time": 2, "event_type": "RED_CARD", "is_home": False, "player_id": 205},
    ]
    tl_team = integrate_team_timeline(events, is_home=True, total_mins=90)
    assert tl_team["lead2_plus_mins"] >= 40.0
    assert tl_team["w_lead2_plus"] > 0.40

    # Player 103 entered at 55' when score was already +2, then scored at 60' -> LPGO must exclude their own goal!
    tl_p103 = integrate_player_timeline(
        events, is_home=True, is_starter=False, player_id=103, minutes_played=35, sub_on_min=55, sub_off_min=90, total_mins=90
    )
    assert tl_p103["entry_gd"] == 2
    assert tl_p103["w_lead2_plus"] == pytest.approx(1.0, abs=0.05)

    # Late sub at 70' when score is already +3 -> entry_gd == +3
    tl_late_sub = integrate_player_timeline(
        events, is_home=True, is_starter=False, player_id=109, minutes_played=20, sub_on_min=70, sub_off_min=90, total_mins=90
    )
    assert tl_late_sub["entry_gd"] == 3
    assert tl_late_sub["w_lead2_plus"] == pytest.approx(1.0, abs=0.01)


def test_v60_gate19_schedule_conservation_and_red_card_exemption():
    ok, errs = _run_gate19_synthetic_probes()
    assert ok, f"Gate 19 synthetic probes failed: {errs}"

    # Red-card exemption: a player sent off at 25m must NOT get compressed up/down like a normal short sub
    r_sub_clean = compute_context_expected_rating(
        base_rating=7.3, minutes=25.0, is_starter=False, entry_gd=3.0,
        team_net_edge_no_env=0.2, c_sched_player=0.30, red_cards=0,
    )
    r_starter_red = compute_context_expected_rating(
        base_rating=7.3, minutes=25.0, is_starter=True, entry_gd=0.0,
        team_net_edge_no_env=0.2, c_sched_player=0.0, red_cards=1,
    )
    assert r_starter_red > r_sub_clean + 0.35


def test_v60_multidim_radar_ball_security_fine_roles_and_divergence():
    bs_ok, bs_err = _run_gate20_ball_security_probe()
    assert bs_ok, bs_err

    # Deterministic 7-tier fine role split
    assert classify_fine_tactical_role("WB_FB", formation="3-5-2", slot_code="LWB") == "WB_3BACK"
    assert classify_fine_tactical_role("WB_FB", formation="4-3-3", slot_code="LB") == "FB_4BACK"
    assert classify_fine_tactical_role("CM_DM", slot_code="CDM") == "DM_ANCHOR"
    assert classify_fine_tactical_role("CM_DM", slot_code="LCM", prior_def_p90=2.5, prior_xa_p90=0.25) == "CM_B2B"

    # Outfield 8-dim and GK 5-dim completeness
    hist_gk = pd.DataFrame(
        [
            {
                "minutes_played": 90, "gk_goals_prevented": 0.35, "saves": 4, "saves_inside_box": 2,
                "high_claims": 2, "sweeper_clearances": 1, "passes_accurate": 28, "passes_total": 34,
                "long_balls_accurate": 6, "errors_led_to_shot": 0, "possession_lost": 6,
            }
            for _ in range(4)
        ]
    )
    tl_0 = {"w_lead2_plus": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0, "w_man_down": 0.0, "w_man_up": 0.0}
    m_gk = compute_context_multipliers(tl_ctx=tl_0, c_sched_player=0.0, is_starter=True, role="GK")
    rad_gk = compute_player_multidim_radar(
        player_id=10, player_name="Keeper", coarse_role="GK", season_history_df=hist_gk,
        context_multipliers=m_gk, tl_ctx=tl_0, actual_match_row=hist_gk.iloc[0].to_dict(), minutes_for_shrink=90.0,
    )
    assert rad_gk["is_gk"] is True
    assert list(rad_gk["axes"]) == list(SINGLE_MATCH_GK_AXES)
    for ax in SINGLE_MATCH_GK_AXES:
        assert 0.0 <= rad_gk["context_expected_scores"][ax] <= 100.0
        assert 0.0 <= rad_gk["actual_scores"][ax] <= 100.0


def test_v60_effort_atl_independence_and_banister_mdp_monotonicity():
    et_ok, et_err = _run_gate21_etact_atl_independence_probe()
    assert et_ok, et_err

    rl_defs = get_param_registry().get("engine2_physical_rl").defaults()
    # Counterfactual next-match freshness must strictly decrease with minutes played (0m > 30m > 60m > 90m)
    cf = simulate_counterfactual_freshness(
        atl_eq=95.0, ctl_eq=70.0, hours_to_next=72.0, effort_mu=0.0, role_metabolic=1.15
    )
    assert cf["0m"]["next_freshness"] > cf["30m"]["next_freshness"] > cf["60m"]["next_freshness"] > cf["90m"]["next_freshness"]

    # High-ATL veteran ahead of big match has stronger protection value vs fresh player
    q_fresh = evaluate_banister_mdp_q_base(
        atl_eq=35.0, ctl_eq=70.0, acwr=0.85, rest_hours=144.0, age=24.0,
        effort_mu=0.3, hours_to_next=168.0, u_curr=0.90, u_next=0.60,
        hazard_weights=[-3.8, 0.85, 0.45, 0.25, 0.25, 0.65], rl_params=rl_defs, role_metabolic=1.0,
    )
    q_overloaded = evaluate_banister_mdp_q_base(
        atl_eq=170.0, ctl_eq=85.0, acwr=1.55, rest_hours=64.0, age=34.0,
        effort_mu=-1.1, hours_to_next=72.0, u_curr=0.65, u_next=0.95,
        hazard_weights=[-3.8, 0.85, 0.45, 0.25, 0.25, 0.65], rl_params=rl_defs, role_metabolic=1.15,
    )
    prot_fresh = max(q_fresh["A0_REST"], q_fresh["A1_BENCH_SUB"], q_fresh["A2_STARTER_TACTICAL_CAP"]) - q_fresh["A3_STARTER_FULL"]
    prot_overloaded = max(q_overloaded["A0_REST"], q_overloaded["A1_BENCH_SUB"], q_overloaded["A2_STARTER_TACTICAL_CAP"]) - q_overloaded["A3_STARTER_FULL"]
    assert prot_overloaded > prot_fresh
    # Fresh healthy player must strictly prefer A3_STARTER_FULL (no trivial A1/A0 dominance!)
    assert max(q_fresh, key=lambda a: q_fresh[a]) == "A3_STARTER_FULL"
    assert max(q_overloaded, key=lambda a: q_overloaded[a]) in ("A0_REST", "A1_BENCH_SUB", "A2_STARTER_TACTICAL_CAP")


def test_v60_cross_role_divergence_guard_st_vs_wb():
    # Striker cameo (23m) with positive attacking primary & low def_duel must NEVER trigger CROSS_ROLE_BOOST_PRIMARY_SLIP
    hist_st = pd.DataFrame(
        [
            {
                "minutes_played": 90, "npxg": 0.45, "xg": 0.45, "xgot": 0.50, "shots_in_box": 3,
                "xa": 0.15, "chances_created": 1, "passes_final3rd": 4, "line_breaking_passes": 1,
                "passes_accurate": 18, "passes_total": 24, "dribbles_succ": 1, "dribbles_att": 2,
                "fouls_drawn": 1, "possession_lost": 8, "tackles_won": 1, "interceptions": 0,
                "blocks": 0, "clearances": 0, "duels_won": 4, "duels_total": 9, "aerials_won": 2,
                "aerials_total": 4, "touches": 36, "recoveries": 2,
            }
            for _ in range(5)
        ]
    )
    act_st = dict(hist_st.iloc[0].to_dict(), minutes_played=23, npxg=0.38, xg=0.38, xgot=0.40, shots_in_box=2, tackles_won=0, interceptions=0, duels_won=1, duels_total=4, dribbled_past=1)
    tl_lead = {"w_lead2_plus": 1.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0, "w_man_down": 0.0, "w_man_up": 0.0, "leverage_weight": 0.45}
    m_st = compute_context_multipliers(tl_ctx=tl_lead, c_sched_player=0.25, is_starter=False, role="ST")
    rad_st = compute_player_multidim_radar(
        player_id=99, player_name="Test Striker", coarse_role="ST", season_history_df=hist_st,
        context_multipliers=m_st, tl_ctx=tl_lead, actual_match_row=act_st, minutes_for_shrink=23.0, context_conserved_flag=True,
    )
    assert rad_st["role_divergence_code"] != "CROSS_ROLE_BOOST_PRIMARY_SLIP"

    # Wingback (80m) with huge attacking creation boost but defensive collapse DOES trigger CROSS_ROLE_BOOST_PRIMARY_SLIP
    hist_wb = pd.DataFrame(
        [
            {
                "minutes_played": 90, "npxg": 0.12, "xg": 0.12, "xgot": 0.12, "shots_in_box": 1,
                "xa": 0.20, "chances_created": 2, "crosses_acc": 2, "passes_final3rd": 6, "line_breaking_passes": 2,
                "passes_accurate": 34, "passes_total": 42, "dribbles_succ": 1, "dribbles_att": 2,
                "fouls_drawn": 1, "possession_lost": 10, "tackles_won": 3, "interceptions": 2,
                "blocks": 1, "clearances": 2, "duels_won": 7, "duels_total": 12, "aerials_won": 1,
                "aerials_total": 2, "touches": 64, "recoveries": 6,
            }
            for _ in range(5)
        ]
    )
    act_wb = dict(
        hist_wb.iloc[0].to_dict(),
        minutes_played=80, npxg=0.55, xg=0.55, xgot=0.65, xa=0.65, chances_created=5, crosses_acc=4,
        tackles_won=0, interceptions=0, blocks=0, clearances=0, dribbled_past=4, errors_led_shot=1, duels_won=1, duels_total=10,
    )
    tl_eq = {"w_lead2_plus": 0.0, "w_lead1_late": 0.0, "w_trail1": 0.0, "w_trail2_plus": 0.0, "w_man_down": 0.0, "w_man_up": 0.0, "leverage_weight": 1.0}
    m_wb = compute_context_multipliers(tl_ctx=tl_eq, c_sched_player=0.0, is_starter=True, role="WB_FB")
    rad_wb = compute_player_multidim_radar(
        player_id=98, player_name="Test Wingback", coarse_role="WB_FB", formation="3-4-2-1", slot_code="RWB",
        season_history_df=hist_wb, context_multipliers=m_wb, tl_ctx=tl_eq, actual_match_row=act_wb, minutes_for_shrink=80.0,
    )
    assert rad_wb["role_divergence_code"] == "CROSS_ROLE_BOOST_PRIMARY_SLIP"


def test_v60_stage_e_purged_terminal_injury_retention_and_pevi_monotonicity():
    # Verify RL utility governance constants are locked (tunable=False)
    rl_sp = get_param_registry().get("engine2_physical_rl")
    assert rl_sp is not None
    smap = rl_sp.spec_map()
    for k in ("fqi_gamma", "rl_reward_collapse_pen", "rl_reward_injury_pen", "vorp_replacement_baseline"):
        assert smap[k].tunable is False

    # Purged RL splitter must KEEP done=1 terminal injury rows while purging healthy transitions whose team_next_ko >= val_start
    df_tr = pd.DataFrame(
        [
            {"match_id": 1, "kickoff_utc": pd.Timestamp("2026-09-01"), "team_next_ko": pd.Timestamp("2026-09-06"), "injured_sub_out": False, "inj_unavail_within_10_5d": False, "injury_obs_utc": pd.NaT},
            {"match_id": 2, "kickoff_utc": pd.Timestamp("2026-09-12"), "team_next_ko": pd.Timestamp("2026-09-18"), "injured_sub_out": False, "inj_unavail_within_10_5d": False, "injury_obs_utc": pd.NaT},
            {"match_id": 3, "kickoff_utc": pd.Timestamp("2026-09-02"), "team_next_ko": pd.NaT, "injured_sub_out": True, "inj_unavail_within_10_5d": True, "injury_obs_utc": pd.Timestamp("2026-09-02")},
        ]
    )
    kept = purge_mdp_transitions(df_tr, val_start_utc=pd.Timestamp("2026-09-15"), injury_window_days=10.5)
    assert 3 in set(kept["match_id"].tolist())  # done=1 injury retained
    assert int(kept.loc[kept["match_id"] == 3, "done_t"].iloc[0]) == 1
    assert 2 not in set(kept["match_id"].tolist())  # healthy transition crossing val_start purged

    # Joint-Incremental Linear PEVI-FQI produces finite, bounded Q-matrix across all 4 actions
    rng = np.random.default_rng(7)
    n = 120
    s_mat = rng.normal(0.0, 1.0, size=(n, 8))
    sn_mat = s_mat + rng.normal(0.0, 0.2, size=(n, 8))
    act_idx = rng.integers(0, 4, size=n)
    rew = rng.normal(0.4, 0.3, size=n)
    done = (rng.random(n) < 0.08).astype(float)
    dd = np.full(n, 5.0)
    model = _fit_pevi_from_arrays(s_mat, sn_mat, rew, act_idx, done, dd, rl_sp.defaults())
    q_mat = evaluate_pevi_q_base_matrix(s_mat[:10], model)
    assert q_mat.shape == (10, 4)
    assert np.all(np.isfinite(q_mat))


def test_v60_architecture_stage0_context_and_l1_compatibility():
    root = get_project_root()
    ctx_dir = root / "src" / "engine" / "context"
    assert ctx_dir.exists()
    for py_f in ctx_dir.glob("*.py"):
        tree = ast.parse(py_f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in ("src.engine.ml_readiness", "src.engine.tactical", "src.engine.simulation", "src.engine.calibration", "src.app"):
                    assert not node.module.startswith(forbidden), f"Stage-0 context violation in {py_f.name}: {node.module}"

    compat = run_compatibility_check()
    assert compat.max_level != BreakingChangeLevel.L2_BREAKING
    assert compat.requires_user_confirmation is False


def test_v60_editorial_anti_jargon_and_scoped_optical_regex():
    clean_html = "<div><span>数据正常</span><script type='application/javascript'>var mode='OPTICAL_DIRECT';</script></div>"
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(clean_html)) == []
    dirty_html = "<div>本场竞技活力（Kalman变动）</div>"
    assert "Kalman" in _V60_JARGON_RE.findall(_strip_markup_visible_text(dirty_html))

    # Scoped anti-fake-optical must ignore Engine 2 team 7-day travel km while blocking fabricated player km/h
    md_ok = "## 3. 本场预期\n- 近7天客场旅途消耗 1200km。\n## 4. 赛后体能消耗\n| 球员 | 本场跑动 |\n|---|---|\n| A | 📊 赛事动作估算 指数 62 vs 预期 60 |\n"
    assert _FAKE_OPTICAL_RE.findall(_extract_player_physical_radar_text(md_ok)) == []
    md_fake = "## 4. 赛后体能消耗\n| 球员 | 本场跑动 |\n|---|---|\n| A | 实测跑动 11.2公里 / 33.4km/h |\n"
    assert len(_FAKE_OPTICAL_RE.findall(_extract_player_physical_radar_text(md_fake))) >= 1


def test_v60_ac_milan_match_6112256_golden_regression(tmp_path: Path):
    """
    Golden regression on AC Milan vs Sunderland (match_id=6112256):
      - Modrić & Moreira (late +3 lead subs before Napoli): fairly compressed exp_rating, NOT wrongly flagged UNDERPERFORMED
      - Bartesaghi (defensive slip starter): remains UNDERPERFORMED (not whitewashed by 3-0 scoreline)
      - Pavlović (45m starter): fair half-time expectation compression
      - Pulisic: complete 8-dim radar with primary vs cross-role decomposition, NOT falsely tagged CROSS_ROLE_BOOST_PRIMARY_SLIP
      - Zero jargon leaks, zero fabricated player optical km/km/h, 2x3 radar SVG/PNG generated, zero bare <script>
    """
    db_p = get_team_db_path("ac_milan", for_write=False)
    if not db_p.exists():
        pytest.skip("Live ac_milan.duckdb not available in isolated test environment")
    import duckdb as _duckdb
    with _duckdb.connect(str(db_p), read_only=True) as _chk_conn:
        try:
            _cnt = _chk_conn.execute(
                "SELECT COUNT(*) FROM fact_matches_all_comps WHERE match_id = 6112256"
            ).fetchone()[0]
        except Exception:
            _cnt = 0
    if int(_cnt or 0) <= 0:
        pytest.skip("Live match_id=6112256 not populated in ac_milan.duckdb (isolated CI runner)")

    cfg = load_team_config("ac_milan")
    rev = run_match_briefing(
        cfg,
        mode="review",
        match_id=6112256,
        db_path=db_p,
        out_dir=tmp_path,
        fmt="all",
        render_charts=True,
        use_cache=False,
        auto_fetch_opponent=False,
    )
    assert rev.get("available") is True
    pe = rev.get("player_evaluation") or {}
    all_p = {str(p.get("player_name") or "").lower(): p for p in (pe.get("all_players") or [])}

    def _find(substr: str):
        for k, v in all_p.items():
            if substr in k:
                return v
        return None

    modric = _find("modric") or _find("modrić")
    moreira = _find("moreira")
    bartesaghi = _find("bartesaghi")
    pavlovic = _find("pavlovic") or _find("pavlović")
    pulisic = _find("pulisic")

    if modric is not None:
        assert modric["exp_rating"] < modric["season_base_rating"] - 0.15
        assert modric["status"] != "UNDERPERFORMED"
        assert modric["player_radar"] is not None
    if moreira is not None:
        assert moreira["exp_rating"] < moreira["season_base_rating"] - 0.15
        assert moreira["status"] != "UNDERPERFORMED"
    if bartesaghi is not None:
        assert bartesaghi["status"] == "UNDERPERFORMED"
    if pavlovic is not None:
        assert pavlovic["exp_rating"] < pavlovic["season_base_rating"] - 0.05
    if pulisic is not None:
        rad = pulisic["player_radar"]
        assert rad is not None
        assert len(rad["axes"]) == len(SINGLE_MATCH_OUTFIELD_AXES)
        assert "primary_role_delta" in rad and "cross_role_delta" in rad
        assert rad["role_divergence_code"] != "CROSS_ROLE_BOOST_PRIMARY_SLIP"

    rev_md = (tmp_path / "ac_milan_match_review_6112256.md").read_text(encoding="utf-8")
    rev_html = (tmp_path / "ac_milan_match_review_6112256.html").read_text(encoding="utf-8")
    assert "<script>" not in rev_html
    assert _V60_JARGON_RE.findall(rev_md) == []
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(rev_html)) == []
    assert (tmp_path / "charts" / "ac_milan_match_review_6112256_player_radars.svg").exists()
    assert (tmp_path / "charts" / "ac_milan_match_review_6112256_player_radars.png").exists()


def test_v60r2_mc_timeline_five_state_propagation_to_prematch_context():
    """Verify compute_mc_timeline_15m emits real 5-state scoreline probs and feeds pre-match player context."""
    from src.engine.facade import compute_mc_timeline_15m, compute_prematch_mc_player_context

    mc = compute_mc_timeline_15m(lam_for=2.6, lam_ag=0.6, n_sims=4000, seed=42)
    assert "bins" in mc and len(mc["bins"]) == 6
    b_late = mc["bins"][4]  # 60-75'
    prob_sum = (
        b_late["p_lead2_plus"] + b_late["p_lead1"] + b_late["p_draw"]
        + b_late["p_trail1"] + b_late["p_trail2_plus"]
    )
    assert abs(prob_sum - 1.0) < 1e-4
    assert b_late["p_lead2_plus"] > 0.20

    ctx = compute_prematch_mc_player_context(
        mc_timeline_15m=mc,
        is_starter=False,
        expected_mins=20.0,
        role="CM_DM",
        base_rating=7.1,
        team_net_edge_no_env=1.2,
        u_curr=0.72,
        u_next=0.95,
        hours_to_next=72.0,
        upcoming_matches_10d=3,
        is_dead_rubber=False,
        player_elasticity=1.0,
        xi_mean_elasticity=0.9,
    )
    tl_ctx = ctx["timeline_context"]
    assert tl_ctx["w_lead2_plus"] > 0.15
    assert tl_ctx["entry_gd"] > 0.30
    assert ctx["c_sched_player"] > 0.05


def test_v60r2_mdp_panel_nonzero_duel_motor_and_causal_effort_mu():
    """Verify build_player_mdp_raw_panel reads exact causal_panel columns -> non-zero y_duel_motor & causal effort_mu_pre."""
    from src.common.paths import get_master_lake_db_path
    from src.contracts.param_protocol import DatasetScopeSpec
    from src.engine.calibration.dataset_builder import build_player_mdp_raw_panel
    from src.storage.duckdb_client import DuckDBClient

    lake_p = get_master_lake_db_path()
    if not lake_p.exists():
        pytest.skip("Historical lake DB not present in isolated environment")
    cfg = load_team_config("ac_milan")
    scope = DatasetScopeSpec(league_id=55, league_slug="serie-a", competition_only=True, season_only=True)
    with DuckDBClient(lake_p) as db:
        try:
            _n_lake = db.conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps").fetchone()[0]
        except Exception:
            _n_lake = 0
        if int(_n_lake or 0) < 20:
            pytest.skip("Historical lake DB not populated in isolated CI environment")
        mdp, _ = build_player_mdp_raw_panel(db.conn, cfg, scope)
    assert not mdp.empty
    assert float(mdp["y_duel_motor"].abs().mean()) > 0.05
    assert "effort_mu_pre" in mdp.columns and "next_effort_mu_pre" in mdp.columns
    assert float(mdp["effort_mu_pre"].abs().mean()) > 0.01


def test_v60r2_team_level_post_fifa_alert_not_triggered_by_bench_player_rest():
    """An unused bench player resting 320h must NOT trigger post_fifa_window_alert when the team played 72h earlier."""
    from datetime import datetime, timedelta
    import duckdb
    from src.engine.ml_readiness.effort_model import build_team_effort_and_rl_pass0
    from src.storage.schema import init_schema

    conn = duckdb.connect(":memory:")
    init_schema(conn)
    target_ko = datetime(2026, 3, 15, 19, 45)
    team_last_ko = target_ko - timedelta(hours=72)
    conn.execute(
        """
        INSERT INTO fact_matches_all_comps (match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc, is_home, goals_for, goals_against)
        VALUES (10, 100, 200, 'Opp', 'Serie A', ?, TRUE, 2, 0)
        """,
        [team_last_ko],
    )
    cfg = {"fotmob_team_id": 100, "fotmob_league_slug": "serie-a", "fotmob_league_id": 55}
    team_players_ml = [
        {"player_id": 1, "tactical_role": "CM_DM", "line": "MID", "age": 26, "physiological_freshness": 78.0, "readiness_score": 76.0, "atl_eq": 120.0, "acwr": 1.0, "quadrant": "Q1_FRESH_STRONG", "risk_tier": "GREEN_READY", "is_available_for_selection": True, "hours_since_last_match": 72.0},
        {"player_id": 2, "tactical_role": "CM_DM", "line": "MID", "age": 24, "physiological_freshness": 92.0, "readiness_score": 80.0, "atl_eq": 30.0, "acwr": 0.5, "quadrant": "Q1_FRESH_STRONG", "risk_tier": "GREEN_READY", "is_available_for_selection": True, "hours_since_last_match": 320.0},
    ]
    build_team_effort_and_rl_pass0(conn, cfg, team_players_ml, target_ko=target_ko)
    by_id = {int(p["player_id"]): p for p in team_players_ml}
    assert by_id[2]["post_fifa_window_alert"] is False
    assert by_id[1]["post_fifa_window_alert"] is False
    conn.close()


def test_v60r2_gk_exempt_from_context_conserved_and_gets_gk_exempt_channel():
    """GKs must never be flagged context_conserved and must receive GK_EXEMPT effort channel in Pass 0."""
    from datetime import datetime, timedelta
    import duckdb
    from src.engine.ml_readiness.effort_model import build_team_effort_and_rl_pass0
    from src.engine.simulation.player_expectation_context import compute_postmatch_player_context
    from src.storage.schema import init_schema

    ctx_res = compute_postmatch_player_context(
        timeline_events=[],
        is_home=True,
        is_starter=True,
        sub_on_min=0,
        sub_off_min=90,
        minutes_played=90,
        total_mins=90,
        player_id=99,
        role="GK",
        base_rating=7.1,
        team_net_edge_no_env=0.6,
        u_curr=0.70,
        u_next=0.95,
        hours_to_next=72.0,
        upcoming_matches_10d=3,
        is_dead_rubber=False,
        player_elasticity=0.6,
        fallback_goals_for=3,
        fallback_goals_against=0,
    )
    assert ctx_res["context_conserved_flag"] is False

    conn = duckdb.connect(":memory:")
    init_schema(conn)
    target_ko = datetime(2026, 3, 15, 19, 45)
    conn.execute(
        """
        INSERT INTO fact_matches_all_comps (match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc, is_home, goals_for, goals_against)
        VALUES (10, 100, 200, 'Opp', 'Serie A', ?, TRUE, 2, 0)
        """,
        [target_ko - timedelta(hours=72)],
    )
    cfg = {"fotmob_team_id": 100, "fotmob_league_slug": "serie-a", "fotmob_league_id": 55}
    team_players_ml = [
        {"player_id": 99, "tactical_role": "GK", "line": "GK", "age": 30, "physiological_freshness": 92.0, "readiness_score": 86.0, "atl_eq": 40.0, "acwr": 0.9, "quadrant": "Q1_FRESH_STRONG", "risk_tier": "GREEN_READY", "is_available_for_selection": True},
    ]
    build_team_effort_and_rl_pass0(conn, cfg, team_players_ml, target_ko=target_ko)
    gk_o = team_players_ml[0]
    assert gk_o["effort_channel"] == "GK_EXEMPT"
    assert gk_o["effort_alert_code"] == "GK_EXEMPT"
    conn.close()

