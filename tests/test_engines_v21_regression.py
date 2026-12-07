from datetime import datetime
from src.db import get_conn, upsert_row
from src.engine1_talent import _gs_weight, _slice_channel, run_engine1
from src.engine2_fatigue import _haversine_km, run_engine2


def test_engine1_v21_math_exactness(seeded_db, ac_milan_cfg):
    conn = get_conn(seeded_db)
    res = run_engine1(conn, ac_milan_cfg)
    t = res["team_engine1"]

    # 5 total matches: 4 with xG, 1 cup imputed
    assert t["matches_total"] == 5
    assert t["matches_with_xg"] == 4
    assert t["imputed_cup_matches"] == 1

    # Bayesian smoothed NPxG: valid npxg_for = [2.4, 1.5, 1.9, 1.6] -> mean = 1.85; (4*1.85 + 5*1.32) / 9 = 14.0 / 9 = 1.56
    assert t["bayesian_smoothed_npxg_pm"] == round((4 * 1.85 + 5 * 1.32) / 9.0, 2)
    # valid npxg_against = [0.6, 1.2, 1.0, 1.5] -> mean = 1.075; (4*1.075 + 5*1.32) / 9 = 10.9 / 9 = 1.21
    assert t["bayesian_smoothed_npxga_pm"] == round((4 * 1.075 + 5 * 1.32) / 9.0, 2)

    # Open play diff total: (1.9-0.4) + (1.2-0.9) + (1.5-0.8) + (1.3-1.1) = 1.5 + 0.3 + 0.7 + 0.2 = 2.70
    assert t["open_play_xg_diff_total"] == 2.7
    # Set play diff total: (0.5-0.2) + (0.3-0.3) + (0.4-0.2) + (0.3-0.4) = 0.3 + 0 + 0.2 - 0.1 = 0.40
    assert t["set_play_xg_diff_total"] == 0.4

    # Five channels all present and MECE
    assert set(t["five_channels"].keys()) == {"Left_Wing", "Left_HalfSpace", "Center", "Right_HalfSpace", "Right_Wing"}
    assert sum(c["shots_for"] for c in t["five_channels"].values()) == 20

    # Core players (>=270m) vs small sample (<270m)
    core_names = {p["player_name"] for p in res["core_players_by_9dims"]}
    small_names = {p["player_name"] for p in res["small_sample_watch"]}
    assert "Mike Maignan" in core_names
    assert "Tijjani Reijnders" in core_names
    assert "Francesco Camarda" in small_names
    assert core_names.isdisjoint(small_names)

    # TM muscle injury joined cleanly to Fikayo Tomori
    tomori = [p for p in res["core_players_by_9dims"] if p["player_name"] == "Fikayo Tomori"][0]
    assert tomori["is_muscle_injury"] is True
    assert tomori["current_tm_injury"] == "Hamstring strain"
    assert tomori["availability_squad_pct"] == 100.0


def test_engine1_helpers():
    assert _gs_weight(0) == 1.0
    assert _gs_weight(-1) == 1.0
    assert _gs_weight(2) == 0.7
    assert _gs_weight(-3) == 0.3
    # Dynamic width 68 vs 100
    assert _slice_channel(5.0, 68.0) == "Left_Wing"
    assert _slice_channel(34.0, 68.0) == "Center"
    assert _slice_channel(90.0, 100.0) == "Right_Wing"


def test_engine2_v21_fatigue_and_null_nat_safety(seeded_db, ac_milan_cfg):
    conn = get_conn(seeded_db)
    res = run_engine2(conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 20, 12, 0, 0))

    up = res["upcoming_schedule"]
    assert up["next_opponent"] == "Roma"
    assert up["rest_hours_before_next_match"] == 66.0
    assert up["under_72h_red_zone"] is True
    assert up["rest_diff_vs_opponent_hours"] == -30.0

    # Prev match is 9005 (Inter, valid): own_half_passes_for=210, def_actions_against=22 -> 9.55
    assert res["prev_match_drain"]["prev_opp_proxy_ppda"] == round(210 / 22, 2)
    assert res["prev_match_drain"]["imputed_from_10m_median"] is False

    # 14d workload lights (cut_14d = Nov 21 12:00 - 14d = Nov 7 12:00 -> covers matches 9002, 9003, 9004, 9005 -> 4*90=360m RED!)
    wl_map = {w["player_name"]: w for w in res["player_14d_workload_board"]}
    assert wl_map["Tijjani Reijnders"]["mins_14d"] == 360
    assert wl_map["Tijjani Reijnders"]["load_light"] == "RED_HIGH_RISK"
    assert wl_map["Fikayo Tomori"]["mins_14d"] == 270
    assert wl_map["Fikayo Tomori"]["load_light"] == "AMBER_WATCH"

    # Regression: NULL opp_last_kickoff_utc (pandas NaT) must NOT crash
    conn.execute("UPDATE meta_upcoming_fixture SET opp_last_kickoff_utc = NULL")
    res_null = run_engine2(conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 20, 12, 0, 0))
    assert res_null["upcoming_schedule"]["rest_diff_vs_opponent_hours"] is None

    # Regression: Haversine sanity (Milan -> Rome ~ 477 km one-way)
    dist = _haversine_km(45.4781, 9.1240, 41.9341, 12.4547)
    assert 450.0 < dist < 510.0


def test_engine2_cup_median_imputation(seeded_db, ac_milan_cfg):
    """When latest match has imputed_flag=1, prev_match_drain must impute from prior valid matches median."""
    conn = get_conn(seeded_db)
    # Remove match 9005 so latest match becomes 9004 (Coppa Italia, imputed_flag=1)
    conn.execute("DELETE FROM fact_matches_all_comps WHERE match_id = 9005")
    res = run_engine2(conn, ac_milan_cfg, ref_utc=datetime(2026, 11, 17, 12, 0, 0))
    assert res["prev_match_drain"]["imputed_from_10m_median"] is True
    assert res["prev_match_drain"]["prev_opp_proxy_ppda"] > 0
    assert res["prev_match_drain"]["prev_duel_event_density"] > 0
