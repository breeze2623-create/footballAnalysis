from datetime import datetime, timedelta
import json
from pathlib import Path
import pytest
from src.db import get_conn, upsert_row


@pytest.fixture()
def ac_milan_cfg() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "ac_milan.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


@pytest.fixture()
def seeded_db(tmp_path, ac_milan_cfg):
    """Create an isolated DuckDB seeded with realistic multi-comp matches, shots, 4-line players, baselines, injuries, and upcoming fixture."""
    db_path = tmp_path / "test_quant.duckdb"
    conn = get_conn(db_path)
    tid = ac_milan_cfg["fotmob_team_id"]
    base_dt = datetime(2026, 11, 1, 18, 0, 0)

    # Opponent baselines (strong opponent 101 Inter, average 102 Roma, weak 103 Lecce)
    opponents = [
        (101, "Inter", 15, 28.5, 13.5, (28.5 + 5 * 1.32) / 20, (13.5 + 5 * 1.32) / 20),
        (102, "Roma", 15, 20.0, 19.5, (20.0 + 5 * 1.32) / 20, (19.5 + 5 * 1.32) / 20),
        (103, "Lecce", 15, 13.0, 27.0, (13.0 + 5 * 1.32) / 20, (27.0 + 5 * 1.32) / 20),
    ]
    for oid, oname, mp, xgf, xga, smf, sma in opponents:
        upsert_row(conn, "dim_opponent_baselines", {
            "team_id": oid, "team_name": oname, "league_id": 55, "matches_played": mp,
            "season_xg_for": xgf, "season_xg_against": xga,
            "smoothed_xg_for_pm": round(smf, 3), "smoothed_xg_against_pm": round(sma, 3),
            "updated_utc": base_dt,
        })

    # 5 finished matches: 3 Serie A (valid), 1 UCL unknown opp (valid), 1 Coppa Italia (imputed_flag=1), plus latest match vs strong opp Inter
    matches = [
        {
            "match_id": 9001, "opponent_id": 103, "opponent_name": "Lecce", "competition": "Serie A",
            "kickoff_utc": base_dt, "is_home": True, "goals_for": 3, "goals_against": 0,
            "xg_for": 2.4, "xg_against": 0.6, "npxg_for": 2.4, "npxg_against": 0.6,
            "open_play_xg_for": 1.9, "open_play_xg_against": 0.4, "set_play_xg_for": 0.5, "set_play_xg_against": 0.2,
            "xgot_for": 2.8, "xgot_against": 0.5, "possession_pct": 62.0,
            "own_half_passes_for": 190, "opp_half_passes_for": 290, "own_half_passes_against": 160, "opp_half_passes_against": 110,
            "box_touches_for": 32, "box_touches_against": 10, "poss_won_final3rd_for": 8,
            "def_actions_for": 20, "def_actions_against": 18, "total_duels_density": 145,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 55, "total_mins": 90, "imputed_flag": 0,
        },
        {
            "match_id": 9002, "opponent_id": 102, "opponent_name": "Roma", "competition": "Serie A",
            "kickoff_utc": base_dt + timedelta(days=7), "is_home": False, "goals_for": 1, "goals_against": 1,
            "xg_for": 1.5, "xg_against": 1.2, "npxg_for": 1.5, "npxg_against": 1.2,
            "open_play_xg_for": 1.2, "open_play_xg_against": 0.9, "set_play_xg_for": 0.3, "set_play_xg_against": 0.3,
            "xgot_for": 1.6, "xgot_against": 1.4, "possession_pct": 51.0,
            "own_half_passes_for": 200, "opp_half_passes_for": 210, "own_half_passes_against": 190, "opp_half_passes_against": 195,
            "box_touches_for": 22, "box_touches_against": 18, "poss_won_final3rd_for": 5,
            "def_actions_for": 22, "def_actions_against": 21, "total_duels_density": 160,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 90, "total_mins": 90, "imputed_flag": 0,
        },
        {
            "match_id": 9003, "opponent_id": 9999, "opponent_name": "Club Brugge", "competition": "Champions League",
            "kickoff_utc": base_dt + timedelta(days=11), "is_home": True, "goals_for": 2, "goals_against": 1,
            "xg_for": 1.9, "xg_against": 1.0, "npxg_for": 1.9, "npxg_against": 1.0,
            "open_play_xg_for": 1.5, "open_play_xg_against": 0.8, "set_play_xg_for": 0.4, "set_play_xg_against": 0.2,
            "xgot_for": 2.1, "xgot_against": 1.2, "possession_pct": 56.0,
            "own_half_passes_for": 180, "opp_half_passes_for": 250, "own_half_passes_against": 170, "opp_half_passes_against": 140,
            "box_touches_for": 27, "box_touches_against": 15, "poss_won_final3rd_for": 6,
            "def_actions_for": 19, "def_actions_against": 20, "total_duels_density": 150,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 85, "total_mins": 90, "imputed_flag": 0,
        },
        {
            "match_id": 9004, "opponent_id": 8888, "opponent_name": "Bari", "competition": "Coppa Italia",
            "kickoff_utc": base_dt + timedelta(days=15), "is_home": True, "goals_for": 2, "goals_against": 0,
            "xg_for": 0.0, "xg_against": 0.0, "npxg_for": 0.0, "npxg_against": 0.0,
            "open_play_xg_for": 0.0, "open_play_xg_against": 0.0, "set_play_xg_for": 0.0, "set_play_xg_against": 0.0,
            "xgot_for": 0.0, "xgot_against": 0.0, "possession_pct": 65.0,
            "own_half_passes_for": 0, "opp_half_passes_for": 0, "own_half_passes_against": 0, "opp_half_passes_against": 0,
            "box_touches_for": 0, "box_touches_against": 0, "poss_won_final3rd_for": 0,
            "def_actions_for": 0, "def_actions_against": 0, "total_duels_density": 0,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 60, "total_mins": 90, "imputed_flag": 1,
        },
        {
            "match_id": 9005, "opponent_id": 101, "opponent_name": "Inter", "competition": "Serie A",
            "kickoff_utc": base_dt + timedelta(days=18), "is_home": False, "goals_for": 2, "goals_against": 1,
            "xg_for": 1.6, "xg_against": 1.5, "npxg_for": 1.6, "npxg_against": 1.5,
            "open_play_xg_for": 1.3, "open_play_xg_against": 1.1, "set_play_xg_for": 0.3, "set_play_xg_against": 0.4,
            "xgot_for": 1.9, "xgot_against": 1.6, "possession_pct": 46.0,
            "own_half_passes_for": 210, "opp_half_passes_for": 195, "own_half_passes_against": 200, "opp_half_passes_against": 225,
            "box_touches_for": 21, "box_touches_against": 24, "poss_won_final3rd_for": 7,
            "def_actions_for": 25, "def_actions_against": 22, "total_duels_density": 178,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
            "close_game_mins": 90, "total_mins": 90, "imputed_flag": 0,
        },
    ]

    for m in matches:
        m["team_id"] = tid
        upsert_row(conn, "fact_matches_all_comps", m)

    # Shot events across all 5 channels (y in [0..68] pitch width)
    channel_ys = [6.0, 20.0, 34.0, 48.0, 62.0]
    for m in matches:
        if m["imputed_flag"] == 1:
            continue
        mid = m["match_id"]
        opp_id = m["opponent_id"]
        for i, y_val in enumerate(channel_ys):
            upsert_row(conn, "fact_shot_events", {
                "shot_id": f"{mid}_f_{i}", "match_id": mid, "team_id": tid,
                "player_id": 500 + i, "player_name": f"Fwd_{i}", "minute": 10 + i * 16,
                "x": 92.0, "y": y_val, "xg": round(m["npxg_for"] / 5.0, 3), "xgot": round(m["xgot_for"] / 5.0, 3),
                "is_goal": (i == 0), "is_penalty": False, "situation": "RegularPlay", "shot_type": "RightFoot",
                "goal_diff_at_shot": 0 if i < 3 else (2 if mid == 9001 else 1), "is_11v11": True,
            })
            upsert_row(conn, "fact_shot_events", {
                "shot_id": f"{mid}_a_{i}", "match_id": mid, "team_id": opp_id,
                "player_id": 900 + i, "player_name": f"Opp_{i}", "minute": 15 + i * 15,
                "x": 90.0, "y": y_val, "xg": round(m["npxg_against"] / 5.0, 3), "xgot": round(m["xgot_against"] / 5.0, 3),
                "is_goal": (i == 1 and m["goals_against"] > 0), "is_penalty": False, "situation": "RegularPlay", "shot_type": "LeftFoot",
                "goal_diff_at_shot": 0, "is_11v11": True,
            })

    # 4-line players (GK, DEF, MID, FWD core >=270m + small-sample <270m + bench sub)
    roster = [
        (1, "Mike Maignan", "GK", [90, 90, 90, 90, 90], 7.4),
        (2, "Fikayo Tomori", "DEF", [90, 90, 90, 0, 90], 7.1),
        (3, "Theo Hernandez", "DEF", [90, 90, 90, 90, 90], 7.3),
        (4, "Tijjani Reijnders", "MID", [90, 90, 90, 90, 90], 7.6),
        (5, "Youssouf Fofana", "MID", [90, 60, 90, 60, 90], 7.0),
        (6, "Rafael Leao", "FWD", [90, 90, 75, 45, 90], 7.5),
        (7, "Christian Pulisic", "FWD", [90, 90, 90, 90, 90], 7.7),
        (8, "Francesco Camarda", "FWD", [0, 20, 15, 45, 0], 6.6),  # small sample <270m
    ]
    for m_idx, m in enumerate(matches):
        mid = m["match_id"]
        for pid, pname, line, mins_list, base_r in roster:
            mins = mins_list[m_idx]
            upsert_row(conn, "fact_player_match", {
                "match_id": mid, "team_id": tid, "player_id": pid, "player_name": pname,
                "position_line": line, "in_matchday_squad": True, "is_starter": mins >= 60,
                "minutes_played": mins, "sub_on_min": 0 if mins >= 60 else (90 - mins if mins > 0 else 0),
                "sub_off_min": mins if mins >= 60 else (90 if mins > 0 else 0),
                "rating": round(base_r + (0.2 if m_idx % 2 == 0 else -0.15), 2) if mins > 0 else 0.0,
                "goals": 1 if (pid in (6, 7) and m_idx % 2 == 0 and mins > 0) else 0,
                "assists": 1 if (pid == 4 and m_idx % 2 == 0 and mins > 0) else 0,
                "xg": 0.45 if (line == "FWD" and mins > 0) else (0.15 if (line == "MID" and mins > 0) else 0.03),
                "xgot": 0.55 if (line == "FWD" and mins > 0) else (0.18 if (line == "MID" and mins > 0) else 0.03),
                "xa": 0.30 if (line in ("MID", "FWD") and mins > 0) else 0.05,
                "shots_in_box": 2 if (line == "FWD" and mins > 0) else 0,
                "shots_out_box": 1 if (line == "MID" and mins > 0) else 0,
                "big_chances_missed": 0, "chances_created": 2 if (line in ("MID", "FWD") and mins > 0) else 0,
                "passes_accurate": 42 if mins > 0 else 0, "passes_total": 50 if mins > 0 else 0,
                "passes_final3rd": 6 if (line in ("MID", "DEF") and mins > 0) else 2,
                "line_breaking_passes": 4 if (line == "MID" and mins > 0) else 1,
                "long_balls_acc": 4 if (line in ("GK", "DEF") and mins > 0) else 1,
                "crosses_acc": 2 if (pid in (3, 7) and mins > 0) else 0,
                "dribbles_succ": 3 if (pid == 6 and mins > 0) else (1 if mins > 0 else 0),
                "dribbles_att": 5 if (pid == 6 and mins > 0) else (2 if mins > 0 else 0),
                "fouls_drawn": 2 if (line == "FWD" and mins > 0) else 1,
                "possession_lost": 12 if (pid == 6 and mins > 0) else (6 if mins > 0 else 0),
                "tackles_won": 3 if (line in ("DEF", "MID") and mins > 0) else 1,
                "dribbled_past": 1 if (mins > 0 and line != "GK") else 0,
                "interceptions": 2 if (line in ("DEF", "MID") and mins > 0) else 0,
                "blocks": 1 if (line == "DEF" and mins > 0) else 0,
                "duels_won": 6 if mins > 0 else 0, "duels_total": 10 if mins > 0 else 0,
                "aerials_won": 3 if (line == "DEF" and mins > 0) else 1,
                "aerials_total": 5 if (line == "DEF" and mins > 0) else 2,
                "errors_led_shot": 0, "yellow_cards": 1 if (pid == 2 and m_idx == 1) else 0, "red_cards": 0,
                "fouls_committed": 1 if mins > 0 else 0,
                "saves": 4 if (line == "GK" and mins > 0) else 0,
                "goals_prevented": 0.45 if (line == "GK" and mins > 0) else 0.0,
                "high_claims": 1 if (line == "GK" and mins > 0) else 0,
                "sweeper_actions": 1 if (line == "GK" and mins > 0) else 0,
                "distance_km": 0.0, "sprints": 0,
            })

    # TM Injury fixture
    upsert_row(conn, "fact_injuries_meta", {
        "player_name_norm": "fikayotomori", "club_id": 5,
        "muscle_injury_flag": 1, "impact_injury_flag": 0,
        "current_injury": "Hamstring strain", "updated_utc": base_dt + timedelta(days=18),
    })

    # Upcoming fixture (only 66 hours rest -> RED ZONE!)
    next_ko = base_dt + timedelta(days=18, hours=66)
    opp_last_ko = base_dt + timedelta(days=16, hours=18)  # Nov 18 12:00 -> opp has 96h rest -> rest_diff = -30.0h
    upsert_row(conn, "meta_upcoming_fixture", {
        "team_id": tid, "next_match_id": 9901,
        "next_opponent_id": 102, "next_opponent_name": "Roma",
        "next_competition": "Serie A", "next_kickoff_utc": next_ko,
        "next_is_home": True, "opp_last_kickoff_utc": opp_last_ko,
        "updated_utc": base_dt + timedelta(days=18, hours=3),
    })

    conn.close()
    return db_path
