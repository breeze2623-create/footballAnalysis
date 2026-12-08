from datetime import datetime, timedelta
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.cli import cmd_analyze, cmd_backtest_fatigue
from src.db import get_conn, upsert_row
from src.engine2_ml_readiness import (
    OUTFIELD_FEATURES,
    OUTFIELD_MONOTONE_CST,
    OUTFIELD_PRIOR_W,
    SignConstrainedHierarchicalRidge,
    age_recovery_tau_days,
    build_causal_feature_panel,
    compute_match_equivalent_load,
    compute_physiological_freshness,
    run_engine2_ml_readiness,
)
from src.fetcher_fotmob import parse_and_store_match, parse_and_store_match_both_teams


def _seed_synthetic_fatigue_db(db_path: Path, n_matches: int = 10, mutate_last_match: bool = False) -> Path:
    """Create a coherent offline 10-match DB comparing GK, steady MID, declining MID (Rabiot pattern),
    declining ST (Ramos ground-duel collapse with static headers), and old vs young players."""
    conn = get_conn(db_path)
    tid = 8564
    base_dt = datetime(2026, 9, 15, 19, 45, 0)

    # Opponents baseline
    for opp_id, name, xgf, xga in [
        (101, "Inter", 1.75, 1.00),
        (102, "Roma", 1.45, 1.20),
        (103, "Parma", 1.05, 1.80),
        (104, "Lecce", 1.00, 1.70),
    ]:
        upsert_row(conn, "dim_opponent_baselines", {
            "team_id": opp_id, "team_name": name, "league_id": 55, "matches_played": 12,
            "season_xg_for": xgf * 12, "season_xg_against": xga * 12,
            "smoothed_xg_for_pm": xgf, "smoothed_xg_against_pm": xga,
            "updated_utc": base_dt,
        })

    # Realistic schedule including a 18-day FIFA break between match 5 and 6, then congested 3-4d games
    day_offsets = [0, 4, 8, 12, 16, 34, 38, 42, 46, 50][:n_matches]
    opps = [(102, "Roma"), (103, "Parma"), (101, "Inter"), (104, "Lecce")]

    for idx, d_off in enumerate(day_offsets):
        mid = 70001 + idx
        ko = base_dt + timedelta(days=d_off)
        opp_id, opp_name = opps[idx % len(opps)]
        is_home = (idx % 2 == 0)
        is_late_block = idx >= 5

        ctx_row = {
            "match_id": mid, "team_id": tid, "opponent_id": opp_id, "opponent_name": opp_name,
            "competition": "Serie A", "kickoff_utc": ko, "is_home": is_home,
            "goals_for": 2, "goals_against": 1, "xg_for": 1.6, "xg_against": 1.0,
            "npxg_for": 1.6, "npxg_against": 1.0, "possession_pct": 54.0,
            "own_half_passes_for": 180, "opp_half_passes_for": 230,
            "own_half_passes_against": 170, "opp_half_passes_against": 150,
            "def_actions_for": 30, "def_actions_against": 28,
            "total_duels_density": 155, "is_extra_time": False,
            "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 90, "total_mins": 90, "imputed_flag": 0,
        }
        upsert_row(conn, "fact_team_match_context", ctx_row)
        upsert_row(conn, "fact_matches_all_comps", {
            **ctx_row,
            "open_play_xg_for": 1.3, "open_play_xg_against": 0.8,
            "set_play_xg_for": 0.3, "set_play_xg_against": 0.2,
            "xgot_for": 1.7, "xgot_against": 1.0,
            "box_touches_for": 28, "box_touches_against": 14,
            "poss_won_final3rd_for": 5,
        })
        upsert_row(conn, "fact_match_weather", {
            "match_id": mid, "temperature": 18.0, "relative_humidity": 65.0,
            "precipitation": 0.0, "wind_speed": 2.0, "description": "Clear",
        })

        def _base_player(pid, name, line, role, age, **kw):
            row = {
                "match_id": mid, "team_id": tid, "player_id": pid, "player_name": name,
                "position_line": line, "in_matchday_squad": True, "is_starter": True,
                "minutes_played": 90, "sub_on_min": 0, "sub_off_min": 90, "rating": 7.1,
                "goals": 0, "assists": 0, "xg": 0.1, "xgot": 0.1, "xa": 0.1,
                "shots_in_box": 1, "shots_out_box": 0, "big_chances_missed": 0, "chances_created": 1,
                "passes_accurate": 45, "passes_total": 52, "passes_final3rd": 6, "line_breaking_passes": 4,
                "long_balls_acc": 2, "crosses_acc": 1, "dribbles_succ": 1, "dribbles_att": 2,
                "fouls_drawn": 1, "possession_lost": 1, "tackles_won": 2, "dribbled_past": 1,
                "interceptions": 2, "blocks": 1, "duels_won": 6, "duels_total": 10,
                "aerials_won": 1, "aerials_total": 2, "errors_led_shot": 0,
                "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1,
                "saves": 0, "goals_prevented": 0.0, "high_claims": 0, "sweeper_actions": 0,
                "distance_km": 0.0, "sprints": 0,
                "age": age, "tactical_role": role, "formation": "3-4-2-1", "pos_x": 0.5, "pos_y": 0.5,
                "recoveries": 5, "touches": 68, "touches_opp_box": 2, "clearances": 1,
                "headed_clearances": 0, "defensive_actions_total": 6, "duels_lost": 4,
                "diving_saves": 0, "xgot_faced": 0.0, "punches": 0, "injured_sub_out": False,
            }
            row.update(kw)
            upsert_row(conn, "fact_player_match", row)

        # 1. Steady GK (Maignan pattern): identical 90m every game, low metabolic drain
        _base_player(
            1001, "Mike Maignan", "GK", "GK", 31,
            passes_accurate=28, passes_total=36, duels_won=0, duels_total=0, duels_lost=0,
            aerials_won=0, aerials_total=0, dribbles_succ=0, dribbles_att=0,
            tackles_won=0, interceptions=0, blocks=0, dribbled_past=0, possession_lost=0,
            recoveries=8, touches=42, touches_opp_box=0, defensive_actions_total=1,
            saves=2, diving_saves=1, goals_prevented=0.15, xgot_faced=0.8, high_claims=1, sweeper_actions=1,
        )

        # 2. Steady CB (young 23yo)
        _base_player(
            1002, "Steady CB", "DEF", "CB", 23,
            duels_won=7, duels_total=10, duels_lost=3, aerials_won=3, aerials_total=4,
            recoveries=5, touches=74, touches_opp_box=0, defensive_actions_total=8, clearances=4,
        )

        # 3. Steady CM (24yo) — stable strong metrics across all 10 games
        _base_player(
            1003, "Steady CM", "MID", "CM_DM", 24,
            duels_won=7, duels_total=10, duels_lost=3, aerials_won=1, aerials_total=2,
            dribbles_succ=2, dribbles_att=2, recoveries=7, touches=78, touches_opp_box=3,
            defensive_actions_total=7, dribbled_past=0, possession_lost=0,
        )

        # 4. Declining Older CM (Rabiot pattern, 31yo) — strong early, collapses in late congested block
        if not is_late_block:
            _base_player(
                1004, "Declining Rabiot", "MID", "CM_DM", 31,
                duels_won=8, duels_total=10, duels_lost=2, aerials_won=1, aerials_total=1,
                dribbles_succ=2, dribbles_att=2, recoveries=7, touches=80, touches_opp_box=5,
                defensive_actions_total=7, dribbled_past=0, possession_lost=0,
            )
        else:
            _base_player(
                1004, "Declining Rabiot", "MID", "CM_DM", 31,
                duels_won=2, duels_total=10, duels_lost=8, aerials_won=1, aerials_total=2,
                dribbles_succ=0, dribbles_att=2, recoveries=2, touches=48, touches_opp_box=1,
                defensive_actions_total=2, dribbled_past=3, possession_lost=4, fouls_committed=3,
                injured_sub_out=(mutate_last_match and idx == n_matches - 1),
            )

        # 5. Declining ST (Ramos pattern, 25yo) — static headers stay high (4/5), but ground duels (0/6) & work-rate collapse!
        if not is_late_block:
            _base_player(
                1005, "Declining Ramos", "FWD", "ST", 25,
                duels_won=7, duels_total=12, duels_lost=5, aerials_won=3, aerials_total=5,
                dribbles_succ=2, dribbles_att=3, recoveries=4, touches=44, touches_opp_box=6,
                defensive_actions_total=4, dribbled_past=0, possession_lost=1,
            )
        else:
            _base_player(
                1005, "Declining Ramos", "FWD", "ST", 25,
                duels_won=4, duels_total=11, duels_lost=7, aerials_won=4, aerials_total=5,  # 0/6 ground duels!
                dribbles_succ=0, dribbles_att=3, recoveries=0, touches=24, touches_opp_box=1,
                defensive_actions_total=0, tackles_won=0, interceptions=0, blocks=0, clearances=0,
                dribbled_past=2, possession_lost=4, fouls_committed=3,
            )

        # 6. Steady ST (25yo) — identical minutes to Declining Ramos, stable ground agility & work-rate
        _base_player(
            1006, "Steady ST", "FWD", "ST", 25,
            duels_won=7, duels_total=12, duels_lost=5, aerials_won=3, aerials_total=5,
            dribbles_succ=2, dribbles_att=3, recoveries=4, touches=44, touches_opp_box=6,
            defensive_actions_total=4, dribbled_past=0, possession_lost=1,
        )

        # 7. Veteran 36yo CM with identical stats to Steady CM (24yo) — tests pure age recovery effect
        _base_player(
            1007, "Veteran CM", "MID", "CM_DM", 36,
            duels_won=7, duels_total=10, duels_lost=3, aerials_won=1, aerials_total=2,
            dribbles_succ=2, dribbles_att=2, recoveries=7, touches=78, touches_opp_box=3,
            defensive_actions_total=7, dribbled_past=0, possession_lost=0,
        )

        # Apply intentional drastic mutation on the last match when testing zero-leakage
        if mutate_last_match and idx == n_matches - 1:
            _base_player(
                1003, "Steady CM", "MID", "CM_DM", 24,
                duels_won=0, duels_total=12, duels_lost=12, recoveries=0, touches=10,
                defensive_actions_total=0, dribbled_past=6, possession_lost=8, injured_sub_out=True,
            )

    upsert_row(conn, "meta_upcoming_fixture", {
        "team_id": tid, "next_match_id": 79999, "next_opponent_id": 101,
        "next_opponent_name": "Inter", "next_competition": "Serie A",
        "next_kickoff_utc": base_dt + timedelta(days=day_offsets[-1] + 4),
        "next_is_home": True,
        "opp_last_kickoff_utc": base_dt + timedelta(days=day_offsets[-1]),
        "updated_utc": base_dt + timedelta(days=day_offsets[-1] + 1),
    })
    return db_path


def test_parser_extracts_public_bio_roles_injury_sub_and_weather(tmp_path):
    """Verify FotMob 2026 age, 6-role layout, sub role inheritance, recoveries/touches/line breaking passes,
    injuredPlayerOut, weather, unavailable, and both-teams corpus parsing."""
    conn = get_conn(tmp_path / "parse_v25.duckdb")
    match_json = {
        "general": {
            "matchId": 990001, "leagueName": "Serie A", "matchTimeUTCDate": "2026-12-06T19:45:00Z",
            "homeTeam": {"id": 8564, "name": "AC Milan"}, "awayTeam": {"id": 10167, "name": "Parma"},
        },
        "header": {"teams": [{"score": 1}, {"score": 0}], "status": {"utcTime": "2026-12-06T19:45:00Z", "reason": {"short": "FT"}}},
        "content": {
            "weather": {"temperature": 25.0, "relativeHumidity": 78.0, "precipitation": 1.2, "windSpeed": 3.0, "description": "Rain"},
            "matchFacts": {
                "events": {
                    "events": [
                        {
                            "type": "Substitution", "time": 68, "isHome": True, "injuredPlayerOut": True,
                            "swap": [{"id": 502, "name": "Jashari"}, {"id": 501, "name": "Rabiot"}],
                        }
                    ]
                }
            },
            "stats": {"Periods": None},  # Also test null-safety on stats!
            "shotmap": {"shots": []},
            "lineup": {
                "homeTeam": {
                    "formation": "3-4-2-1",
                    "starters": [
                        {"id": 500, "name": "Maignan", "positionId": 11, "usualPlayingPositionId": 0, "age": 31, "horizontalLayout": {"x": 0.10, "y": 0.50}},
                        {"id": 501, "name": "Rabiot", "positionId": 84, "usualPlayingPositionId": 2, "age": 31, "horizontalLayout": {"x": 0.68, "y": 0.70}},
                        {"id": 503, "name": "Moreira", "positionId": 62, "usualPlayingPositionId": 3, "age": 22, "horizontalLayout": {"x": 0.49, "y": 0.88}},
                        {"id": 504, "name": "Tomori", "positionId": 33, "usualPlayingPositionId": 1, "age": 28, "horizontalLayout": {"x": 0.29, "y": 0.79}},
                    ],
                    "subs": [
                        {"id": 502, "name": "Jashari", "positionId": 0, "usualPlayingPositionId": 2, "age": 24},
                    ],
                    "unavailable": [
                        {"id": 599, "name": "Injured Guy", "age": 27, "unavailability": {"type": "injury", "injuryId": 42, "expectedReturn": "Mid Dec"}},
                    ],
                },
                "awayTeam": {
                    "formation": "4-4-2",
                    "starters": [
                        {"id": 601, "name": "Valeri", "positionId": 38, "usualPlayingPositionId": 1, "age": 27, "horizontalLayout": {"x": 0.28, "y": 0.12}},
                    ],
                    "subs": [],
                    "unavailable": [],
                },
            },
            "playerStats": {
                "500": {"teamId": 8564, "name": "Maignan", "isGoalkeeper": True, "stats": [{"stats": {
                    "Minutes played": {"stat": {"value": 90}}, "Saves": {"stat": {"value": 3}},
                    "Diving save": {"stat": {"value": 2}}, "xGOT faced": {"stat": {"value": 1.1}},
                }}]},
                "501": {"teamId": 8564, "name": "Rabiot", "isGoalkeeper": False, "stats": [{"stats": {
                    "Minutes played": {"stat": {"value": 68}}, "Recoveries": {"stat": {"value": 6}},
                    "Touches": {"stat": {"value": 58}}, "Touches in opposition box": {"stat": {"value": 4}},
                    "Line breaking passes": {"stat": {"value": 9}}, "Duels lost": {"stat": {"value": 5}},
                }}]},
                "502": {"teamId": 8564, "name": "Jashari", "isGoalkeeper": False, "stats": [{"stats": {"Minutes played": {"stat": {"value": 22}}}}]},
                "503": {"teamId": 8564, "name": "Moreira", "isGoalkeeper": False, "stats": [{"stats": {"Minutes played": {"stat": {"value": 90}}}}]},
                "504": {"teamId": 8564, "name": "Tomori", "isGoalkeeper": False, "stats": [{"stats": {"Minutes played": {"stat": {"value": 90}}}}]},
                "601": {"teamId": 10167, "name": "Valeri", "isGoalkeeper": False, "stats": [{"stats": {"Minutes played": {"stat": {"value": 90}}}}]},
            },
        },
    }

    assert parse_and_store_match_both_teams(conn, match_json) == 2
    assert conn.execute("SELECT COUNT(*) FROM fact_team_match_context WHERE match_id = 990001").fetchone()[0] == 2
    w = conn.execute("SELECT temperature, relative_humidity, precipitation FROM fact_match_weather WHERE match_id = 990001").fetchone()
    assert w == (25.0, 78.0, 1.2)
    u = conn.execute("SELECT player_id, unavail_type, injury_id FROM fact_player_unavailable WHERE match_id = 990001").fetchone()
    assert u == (599, "injury", 42)

    roles = dict(conn.execute("SELECT player_id, tactical_role FROM fact_player_match WHERE match_id = 990001").fetchall())
    assert roles[500] == "GK"
    assert roles[501] == "AM_W"
    assert roles[502] == "AM_W"  # Inherited from subbed-off Rabiot!
    assert roles[503] == "WB_FB"  # 3-4-2-1 wide wingback!
    assert roles[504] == "CB"     # 3-4-2-1 outer center-back!
    assert roles[601] == "WB_FB"  # 4-4-2 left fullback!

    rab = conn.execute(
        "SELECT age, recoveries, touches, touches_opp_box, line_breaking_passes, duels_lost, injured_sub_out FROM fact_player_match WHERE player_id = 501"
    ).fetchone()
    assert rab == (31, 6, 58, 4, 9, 5, True)


def test_position_gk_low_drain_and_athletic_decline_detection(tmp_path, ac_milan_cfg):
    """GK must have strictly lower physiological drain than outfielders at identical minutes,
    and declining players (Rabiot & Ramos patterns) must score strictly lower than steady peers."""
    db_path = _seed_synthetic_fatigue_db(tmp_path / "syn.duckdb", n_matches=10)
    conn = get_conn(db_path)
    res = run_engine2_ml_readiness(conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 5, 12, 0, 0))
    assert res["available"] is True
    by_name = {p["player_name"]: p for p in res["players"]}

    gk = by_name["Mike Maignan"]
    cb = by_name["Steady CB"]
    cm = by_name["Steady CM"]
    vet_cm = by_name["Veteran CM"]
    dec_rabiot = by_name["Declining Rabiot"]
    dec_ramos = by_name["Declining Ramos"]
    steady_st = by_name["Steady ST"]

    # 1. Position-aware physiological load: identical 90m/game -> GK << CB < CM
    assert gk["eq_mins_14d"] < cb["eq_mins_14d"] < cm["eq_mins_14d"]
    assert gk["physiological_freshness"] > cb["physiological_freshness"] > cm["physiological_freshness"]

    # 2. Age recovery monotonicity: 36yo CM recovers slower than 24yo CM under identical load & stats
    assert age_recovery_tau_days(36) > age_recovery_tau_days(24)
    assert vet_cm["atl_eq"] > cm["atl_eq"]
    assert vet_cm["physiological_freshness"] < cm["physiological_freshness"]

    # 3. Athletic decline detection: Rabiot pattern strictly lower than Steady CM
    assert dec_rabiot["athletic_trend_score"] < cm["athletic_trend_score"] - 10.0
    assert dec_rabiot["readiness_score"] < cm["readiness_score"] - 8.0
    assert dec_rabiot["cusum_neg"] > cm["cusum_neg"]

    # 4. Ground-duel & work-rate collapse detection (Ramos pattern) despite high static aerial wins (4/5)!
    assert dec_ramos["athletic_trend_score"] < steady_st["athletic_trend_score"] - 8.0
    assert dec_ramos["readiness_score"] < steady_st["readiness_score"] - 4.0


def test_strict_zero_future_leakage(tmp_path, ac_milan_cfg):
    """Mutating future match t+1 must produce ZERO (<1e-9) difference in causal features & readiness at time t."""
    db_clean = _seed_synthetic_fatigue_db(tmp_path / "clean.duckdb", n_matches=10, mutate_last_match=False)
    db_mut = _seed_synthetic_fatigue_db(tmp_path / "mut.duckdb", n_matches=10, mutate_last_match=True)

    # Cut strictly BEFORE match 10 (day offset 50 -> 2026-11-04 19:45; match 9 is day offset 46 -> 2026-10-31 19:45)
    cutoff = datetime(2026, 11, 2, 12, 0, 0)
    r_clean = run_engine2_ml_readiness(get_conn(db_clean), ac_milan_cfg, ref_utc=cutoff, include_backtest=False)
    r_mut = run_engine2_ml_readiness(get_conn(db_mut), ac_milan_cfg, ref_utc=cutoff, include_backtest=False)

    map_c = {p["player_id"]: p for p in r_clean["players"]}
    map_m = {p["player_id"]: p for p in r_mut["players"]}
    assert set(map_c.keys()) == set(map_m.keys())
    for pid in map_c:
        for field in ("readiness_score", "physiological_freshness", "athletic_trend_score", "predicted_athletic_delta_sigma", "atl_eq", "kalman_level"):
            assert abs(map_c[pid][field] - map_m[pid][field]) < 1e-9, f"Leakage on pid={pid} field={field}"


def test_sign_constrained_ridge_never_inverts_physiology():
    """Even under adversarial spurious correlation, physiological monotonicity constraints must hold strictly."""
    rng = np.random.default_rng(7)
    n = 120
    data = {f: rng.normal(0, 1, size=n) for f in OUTFIELD_FEATURES}
    data["player_id"] = rng.integers(1, 10, size=n)
    data["minutes_played"] = np.full(n, 90)
    # Adversarial target: positively correlated with acute load (anti-physiological!)
    data["y_ath"] = 2.5 * data["atl_eq_scaled"] - 2.0 * data["kalman_level"] + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame(data)

    m = SignConstrainedHierarchicalRidge(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST, OUTFIELD_PRIOR_W, alpha=10.0).fit(df)
    for idx, cst in enumerate(OUTFIELD_MONOTONE_CST):
        if cst < 0:
            assert m.coef_[idx] <= 1e-9, f"Positive coef on negative-monotone feature {OUTFIELD_FEATURES[idx]}: {m.coef_[idx]}"
        else:
            assert m.coef_[idx] >= -1e-9, f"Negative coef on positive-monotone feature {OUTFIELD_FEATURES[idx]}: {m.coef_[idx]}"


def test_fifa_break_widens_kalman_uncertainty_without_nan(tmp_path, ac_milan_cfg):
    """Long 18-day international breaks must widen Kalman variance safely with zero NaNs."""
    db_path = _seed_synthetic_fatigue_db(tmp_path / "brk.duckdb", n_matches=10)
    panel, _ = build_causal_feature_panel(get_conn(db_path), ac_milan_cfg)
    assert not panel.empty
    assert not panel[OUTFIELD_FEATURES].isna().any().any()

    cm_rows = panel[panel["player_id"] == 1003].sort_values("kickoff_utc").reset_index(drop=True)
    # Match index 5 is right after the 18-day break (day 16 -> day 34); match index 4 had a 4-day gap
    assert cm_rows.loc[5, "kalman_var"] > cm_rows.loc[4, "kalman_var"]


def test_analyze_and_backtest_end_to_end_with_quadrant_charts(tmp_path, ac_milan_cfg):
    """End-to-end cmd_analyze & cmd_backtest_fatigue must emit Engine 2.5 JSON, quadrant SVG/PNG, MD, and HTML cleanly."""
    db_path = _seed_synthetic_fatigue_db(tmp_path / "e2e.duckdb", n_matches=10)
    out_dir = tmp_path / "outputs"

    report = cmd_analyze(ac_milan_cfg, db_path=db_path, out_dir=out_dir)
    assert report["engine2_ml_readiness"]["available"] is True
    assert "ml_readiness_quadrant" in report["artifacts"]

    svg_f = out_dir / "charts" / "ac_milan_ml_readiness_quadrant.svg"
    png_f = out_dir / "charts" / "ac_milan_ml_readiness_quadrant.png"
    assert svg_f.exists() and svg_f.read_text(encoding="utf-8").startswith("<svg")
    assert png_f.exists() and png_f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    md_txt = (out_dir / "ac_milan_report.md").read_text(encoding="utf-8")
    html_txt = (out_dir / "ac_milan_report.html").read_text(encoding="utf-8")
    assert "引擎 2.5" in md_txt and "ac_milan_ml_readiness_quadrant" in md_txt
    assert "引擎 2.5" in html_txt and "生理负荷充沛度" in html_txt

    bt = cmd_backtest_fatigue(
        ac_milan_cfg,
        db_path=db_path,
        corpus_db_path=db_path,
        out_dir=out_dir,
        replay_players=["Declining Rabiot", "Declining Ramos", "Mike Maignan"],
    )
    assert (out_dir / "ac_milan_fatigue_backtest.json").exists()
    assert (out_dir / "ac_milan_fatigue_backtest.md").exists()
    assert len(bt["player_replays"]["Declining Rabiot"]) == 10


def test_squad_readiness_bridge_monotonicity_and_gk_exemption():
    """Engine 2.5 -> Application bridge must penalize core outfield injury/decline monotonically
    and strictly exempt GK workload from outfield attack/defense/pressing multipliers."""
    from src.engine2_ml_readiness import summarize_squad_readiness_for_match
    from src.match_radar import _compute_fatigue_multipliers

    def _mk_player(pid, name, line, role, age, raw14, eq14, eq28, atl, fresh, trend, rd, tier, quad, inj=False):
        return {
            "player_id": pid, "player_name": name, "position_line": line, "tactical_role": role,
            "age": age, "sample_matches": 10, "raw_mins_14d": raw14, "eq_mins_14d": eq14,
            "eq_mins_28d": eq28, "atl_eq": atl, "physiological_freshness": fresh,
            "athletic_trend_score": trend, "readiness_score": rd, "risk_tier": tier,
            "quadrant": quad, "last_match_injured_out": inj,
            "triggers_manual_gate_10": (quad == "Q4_NON_LOAD_DECLINE" or inj),
            "top_drivers": ["mock"], "recommended_minutes_cap": "mock",
        }

    fresh_squad = {
        "available": True,
        "players": [
            _mk_player(1, "Mike Maignan", "GK", "GK", 31, 0, 0, 0, 0, 96.0, 74.0, 80.0, "GREEN_READY", "Q1_FRESH_STRONG"),
            _mk_player(2, "CB1", "DEF", "CB", 25, 180, 155, 320, 60, 84.0, 74.0, 79.0, "GREEN_READY", "Q1_FRESH_STRONG"),
            _mk_player(3, "MID1", "MID", "CM_DM", 26, 180, 195, 350, 70, 82.0, 75.0, 80.0, "GREEN_READY", "Q1_FRESH_STRONG"),
            _mk_player(4, "FWD1", "FWD", "ST", 25, 180, 170, 340, 65, 83.0, 74.0, 79.0, "GREEN_READY", "Q1_FRESH_STRONG"),
        ],
    }
    # Same outfielders, but GK played heavy 270m in 14d (still healthy trend) -> MUST have ZERO effect on outfield deltas!
    gk_heavy_squad = {
        "available": True,
        "players": [
            _mk_player(1, "Mike Maignan", "GK", "GK", 31, 270, 95, 220, 48, 86.0, 74.0, 78.0, "GREEN_READY", "Q1_FRESH_STRONG"),
            *fresh_squad["players"][1:],
        ],
    }
    # Degraded outfielders: MID1 injured-out RED + FWD1 in Q4 decline
    degraded_squad = {
        "available": True,
        "players": [
            fresh_squad["players"][0],
            fresh_squad["players"][1],
            _mk_player(3, "Rabiot", "MID", "CM_DM", 31, 180, 210, 420, 120, 50.0, 58.0, 46.0, "RED_HIGH_RISK", "Q3_FATIGUE_COLLAPSE", inj=True),
            _mk_player(4, "Ramos", "FWD", "ST", 25, 180, 175, 350, 70, 83.0, 59.0, 69.0, "AMBER_WATCH", "Q4_NON_LOAD_DECLINE"),
        ],
    }

    b_fresh = summarize_squad_readiness_for_match(fresh_squad)
    b_gk = summarize_squad_readiness_for_match(gk_heavy_squad)
    b_deg = summarize_squad_readiness_for_match(degraded_squad)

    # 1. Strict GK exemption: GK minutes change produces EXACTLY 0.0 delta on outfield attack/defense/press!
    for k in ("ml_attack_delta", "ml_defense_delta", "ml_press_delta"):
        assert b_fresh["orthogonal_deltas"][k] == b_gk["orthogonal_deltas"][k]

    # 2. Monotone degradation when core outfielders suffer injury-out & Q4 decline
    assert b_deg["orthogonal_deltas"]["ml_attack_delta"] < b_fresh["orthogonal_deltas"]["ml_attack_delta"]
    assert b_deg["orthogonal_deltas"]["ml_defense_delta"] < b_fresh["orthogonal_deltas"]["ml_defense_delta"]
    assert b_deg["orthogonal_deltas"]["ml_press_delta"] < b_fresh["orthogonal_deltas"]["ml_press_delta"]

    # 3. Coupled _compute_fatigue_multipliers responds directionally & preserves V2.1 baseline auditability
    m_v21 = _compute_fatigue_multipliers(96.0, 0.0, 0.0, False, 0, False, ml_bridge=None)
    m_deg = _compute_fatigue_multipliers(96.0, 0.0, 0.0, False, 0, False, ml_bridge=b_deg)
    assert m_v21["ml_bridge_applied"] is False
    assert m_deg["ml_bridge_applied"] is True
    assert m_deg["v21_multipliers"]["attack_multiplier"] == m_v21["attack_multiplier"]
    assert m_deg["attack_multiplier"] < m_v21["attack_multiplier"]
    assert m_deg["defense_concede_multiplier"] > m_v21["defense_concede_multiplier"]
    assert m_deg["ppda_multiplier"] > m_v21["ppda_multiplier"]


def test_causal_match_physical_audit_zero_leakage_and_migration(tmp_path, ac_milan_cfg):
    """Mutating target match t (including injuredPlayerOut) must have ZERO (<1e-9) effect on pre-match
    squad readiness & pre_match_expected, while accurately capturing post-match injury-sub & readiness drops."""
    from src.engine2_ml_readiness import build_causal_match_physical_audit
    from src.match_radar import build_post_match_review

    db_clean = _seed_synthetic_fatigue_db(tmp_path / "audit_clean.duckdb", n_matches=10, mutate_last_match=False)
    db_mut = _seed_synthetic_fatigue_db(tmp_path / "audit_mut.duckdb", n_matches=10, mutate_last_match=True)

    target_mid = 70010  # Match 10 (idx=9 -> 70001 + 9)
    c_clean = get_conn(db_clean)
    c_mut = get_conn(db_mut)

    audit_clean = build_causal_match_physical_audit(c_clean, ac_milan_cfg, target_match_id=target_mid)
    audit_mut = build_causal_match_physical_audit(c_mut, ac_milan_cfg, target_match_id=target_mid)
    assert audit_clean["available"] is True and audit_mut["available"] is True

    # 1. Strict zero-leakage on pre_match_squad_bridge orthogonal deltas & line readiness
    for k, v in audit_clean["pre_match_squad_bridge"]["orthogonal_deltas"].items():
        assert abs(v - audit_mut["pre_match_squad_bridge"]["orthogonal_deltas"][k]) < 1e-9

    rev_clean = build_post_match_review(c_clean, ac_milan_cfg, match_id=target_mid, physical_audit=audit_clean)
    rev_mut = build_post_match_review(c_mut, ac_milan_cfg, match_id=target_mid, physical_audit=audit_mut)
    for k, v in rev_clean["pre_match_expected"]["raw_metrics"].items():
        assert abs(v - rev_mut["pre_match_expected"]["raw_metrics"][k]) < 1e-9

    # 2. Post-match audit catches mutated injured_sub_out players and reflects readiness collapse
    assert "Steady CM" in audit_mut["summary"]["injured_sub_outs"]
    assert "Declining Rabiot" in audit_mut["summary"]["injured_sub_outs"]
    cm_mut = next(r for r in audit_mut["player_audit_rows"] if r["player_name"] == "Steady CM")
    assert cm_mut["injured_sub_out"] is True
    assert cm_mut["post_readiness"] < cm_mut["pre_readiness"] - 15.0

