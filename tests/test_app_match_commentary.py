from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from src.app.match_intel.opponent_profiler import build_opponent_profile
from src.app.match_intel.player_expectations import _parse_formation_slots, build_post_match_player_evaluation
from src.app.match_intel.scoreline_model import compute_scoreline_forecast, rank_actual_scoreline
from src.app.radar.match_model import build_post_match_review
from src.app.rendering.charts_png import save_player_delta_png, save_scoreline_forecast_png
from src.app.rendering.charts_svg import render_player_delta_svg, render_scoreline_forecast_svg
from src.app.rendering.html_renderer import render_match_preview_html, render_match_review_html
from src.app.services.analysis_service import run_match_briefing
from src.common.config import load_team_config
from src.storage.duckdb_client import DuckDBClient
from src.storage.repositories import StorageFacade
from src.storage.snapshot_store import PreMatchSnapshotStore


def _seed_team_and_opponent_dbs(tmp_path: Path):
    """Build deterministic multi-match team DB (AC Milan) + rich opponent DB (Inter) for V3.1 tests."""
    cfg = load_team_config("ac_milan")
    tid = int(cfg["fotmob_team_id"])  # 8564
    opp_id = 8636  # Inter

    team_db = tmp_path / "team.duckdb"
    opp_db = tmp_path / "opp_inter.duckdb"
    base_dt = datetime(2026, 10, 1, 18, 45, 0)

    roster = [
        (1001, "Mike Maignan", "GK", "GK", 30, 7.1, 0.0, 0.0, 0, 0, 0.3),
        (1002, "Fikayo Tomori", "DEF", "CB", 28, 7.0, 0.05, 0.02, 0, 0, 0.0),
        (1003, "Malick Thiaw", "DEF", "CB", 24, 6.9, 0.04, 0.01, 0, 0, 0.0),
        (1004, "Theo Hernandez", "DEF", "FB_WB", 28, 7.3, 0.14, 0.22, 0, 0, 0.0),
        (1005, "Davide Calabria", "DEF", "FB_WB", 29, 6.8, 0.03, 0.08, 0, 0, 0.0),
        (1006, "Tijjani Reijnders", "MID", "B2B_CM", 27, 7.4, 0.22, 0.20, 0, 0, 0.0),
        (1007, "Youssouf Fofana", "MID", "DM", 26, 7.1, 0.08, 0.10, 0, 0, 0.0),
        (1008, "Ruben Loftus-Cheek", "MID", "B2B_CM", 29, 6.9, 0.15, 0.12, 0, 0, 0.0),
        (1009, "Star Striker", "FWD", "CF", 26, 7.1, 0.42, 0.10, 0, 0, 0.0),
        (1010, "Cold Winger", "FWD", "WING_AM", 25, 7.2, 0.30, 0.25, 0, 0, 0.0),
        (1011, "Christian Pulisic", "FWD", "WING_AM", 27, 7.5, 0.34, 0.26, 0, 0, 0.0),
        (1012, "Super Sub", "FWD", "WING_AM", 23, 6.8, 0.25, 0.15, 0, 0, 0.0),
    ]

    with DuckDBClient(team_db) as db:
        st = StorageFacade(db.conn)
        st.baselines.upsert_baselines([
            {
                "team_id": tid, "team_name": "AC Milan", "league_id": 55, "matches_played": 10,
                "season_xg_for": 18.0, "season_xg_against": 9.8,
                "smoothed_xg_for_pm": 1.68, "smoothed_xg_against_pm": 1.08,
                "updated_utc": base_dt,
            },
            {
                "team_id": opp_id, "team_name": "Inter", "league_id": 55, "matches_played": 10,
                "season_xg_for": 19.5, "season_xg_against": 9.0,
                "smoothed_xg_for_pm": 1.75, "smoothed_xg_against_pm": 1.02,
                "updated_utc": base_dt,
            },
            {
                "team_id": 9901, "team_name": "Verona", "league_id": 55, "matches_played": 10,
                "season_xg_for": 10.5, "season_xg_against": 16.5,
                "smoothed_xg_for_pm": 1.12, "smoothed_xg_against_pm": 1.54,
                "updated_utc": base_dt,
            },
        ])

        # Seed 4 baseline matches (8801..8804) + 5th match (8805 vs Inter) with deliberate player extremes
        for i in range(5):
            mid = 8801 + i
            ko = base_dt + timedelta(days=5 * i)
            is_target_5 = (i == 4)
            m_opp_id = opp_id if is_target_5 else 9901
            m_opp_name = "Inter" if is_target_5 else "Verona"
            gf, ga = (2, 1) if is_target_5 else (2, 1)

            match_row = {
                "match_id": mid, "team_id": tid, "opponent_id": m_opp_id, "opponent_name": m_opp_name,
                "competition": "Serie A", "kickoff_utc": ko, "is_home": (i % 2 == 0),
                "goals_for": gf, "goals_against": ga,
                "xg_for": 1.95 if is_target_5 else 1.75, "xg_against": 1.15 if is_target_5 else 0.95,
                "npxg_for": 1.95 if is_target_5 else 1.75, "npxg_against": 1.15 if is_target_5 else 0.95,
                "open_play_xg_for": 1.55 if is_target_5 else 1.35, "open_play_xg_against": 0.90 if is_target_5 else 0.75,
                "set_play_xg_for": 0.40, "set_play_xg_against": 0.25 if is_target_5 else 0.20,
                "xgot_for": 2.45 if is_target_5 else 1.85, "xgot_against": 1.30 if is_target_5 else 1.05,
                "possession_pct": 56.0, "own_half_passes_for": 210, "opp_half_passes_for": 285,
                "own_half_passes_against": 190, "opp_half_passes_against": 195,
                "box_touches_for": 29, "box_touches_against": 18, "poss_won_final3rd_for": 6,
                "def_actions_for": 22, "def_actions_against": 19, "total_duels_density": 118,
                "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
                "close_game_mins": 85, "total_mins": 95, "imputed_flag": 0,
            }
            st.matches.upsert_match(match_row)
            st.matches.upsert_team_context({
                k: match_row[k] for k in (
                    "match_id", "team_id", "opponent_id", "opponent_name", "competition", "kickoff_utc",
                    "is_home", "goals_for", "goals_against", "xg_for", "xg_against", "npxg_for", "npxg_against",
                    "possession_pct", "own_half_passes_for", "opp_half_passes_for", "own_half_passes_against",
                    "opp_half_passes_against", "def_actions_for", "def_actions_against", "total_duels_density",
                    "is_extra_time", "red_card_mins_for", "red_card_mins_against", "close_game_mins", "total_mins", "imputed_flag",
                )
            })

            # Shots across channels (Right_HalfSpace y=50 on 68 pitch -> ratio 0.735; Left_HalfSpace y=22 -> ratio 0.32)
            st.matches.upsert_shots([
                {
                    "shot_id": f"{mid}_1", "match_id": mid, "team_id": tid, "player_id": 1009, "player_name": "Star Striker",
                    "minute": 24, "x": 96.0, "y": 50.0, "xg": 0.45, "xgot": 0.85 if is_target_5 else 0.50,
                    "is_goal": True, "is_penalty": False, "situation": "RegularPlay", "shot_type": "RightFoot",
                    "goal_diff_at_shot": 0, "is_11v11": True,
                },
                {
                    "shot_id": f"{mid}_2", "match_id": mid, "team_id": tid, "player_id": 1009, "player_name": "Star Striker",
                    "minute": 68, "x": 98.0, "y": 51.0, "xg": 0.40, "xgot": 0.78 if is_target_5 else 0.42,
                    "is_goal": True, "is_penalty": False, "situation": "RegularPlay", "shot_type": "LeftFoot",
                    "goal_diff_at_shot": 1, "is_11v11": True,
                },
                {
                    "shot_id": f"{mid}_3", "match_id": mid, "team_id": m_opp_id, "player_id": 2001, "player_name": "Lautaro Martinez",
                    "minute": 52, "x": 95.0, "y": 20.0, "xg": 0.48, "xgot": 0.62,
                    "is_goal": True, "is_penalty": False, "situation": "RegularPlay", "shot_type": "RightFoot",
                    "goal_diff_at_shot": 1, "is_11v11": True,
                },
            ])

            p_rows = []
            for pid, pname, line, role, age, base_r, b_xg, b_xa, _, _, b_gp in roster:
                is_sub = (pid == 1012)
                mins = 22 if is_sub else (55 if (is_target_5 and pid == 1010) else 90)
                if is_sub and i < 2:
                    # Ensure Super Sub starts with < 270m before match 5, or stays small sample
                    mins = 20
                rating = base_r
                goals, assists = 0, 0
                xg, xgot, xa = b_xg, b_xg * 1.05, b_xa
                bcm, err_s, drb_p, inj_out = 0, 0, 1, False
                du_w, du_t, recov = 6, 10, 6
                if is_target_5 and pid == 1009:
                    # Massive Overperformer
                    rating, goals, assists = 8.9, 2, 0
                    xg, xgot, xa = 0.55, 1.45, 0.12
                    du_w, du_t, recov = 10, 12, 8
                elif is_target_5 and pid == 1010:
                    # Massive Underperformer + Injury Sub-Out
                    rating, goals, assists = 5.3, 0, 0
                    xg, xgot, xa = 0.72, 0.10, 0.02
                    bcm, err_s, drb_p, inj_out = 2, 1, 4, True
                    du_w, du_t, recov = 1, 10, 1
                elif is_target_5 and pid == 1001:
                    rating = 7.4
                    b_gp = 0.55

                p_rows.append({
                    "match_id": mid, "team_id": tid, "player_id": pid, "player_name": pname,
                    "position_line": line, "in_matchday_squad": True, "is_starter": not is_sub,
                    "minutes_played": mins, "sub_on_min": 68 if is_sub else 0,
                    "sub_off_min": 55 if inj_out else 90,
                    "rating": rating, "goals": goals, "assists": assists,
                    "xg": xg, "xgot": xgot, "xa": xa,
                    "shots_in_box": 2 if line == "FWD" else 0, "shots_out_box": 1 if line in ("MID", "FWD") else 0,
                    "big_chances_missed": bcm, "chances_created": 3 if pid in (1006, 1011) else 1,
                    "passes_accurate": 42, "passes_total": 50,
                    "passes_final3rd": 8 if line == "MID" else 4, "line_breaking_passes": 3,
                    "long_balls_acc": 4 if line == "GK" else 2, "crosses_acc": 1,
                    "dribbles_succ": 2 if line == "FWD" else 1, "dribbles_att": 3,
                    "fouls_drawn": 1, "possession_lost": 19 if (is_target_5 and pid == 1010) else 8,
                    "tackles_won": 3 if line in ("DEF", "MID") else 1, "dribbled_past": drb_p,
                    "interceptions": 2 if line in ("DEF", "MID") else 0, "blocks": 1 if line == "DEF" else 0,
                    "duels_won": du_w, "duels_total": du_t, "aerials_won": 2 if line == "DEF" else 1, "aerials_total": 3,
                    "errors_led_shot": err_s, "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1,
                    "saves": 4 if line == "GK" else 0, "goals_prevented": b_gp if line == "GK" else 0.0,
                    "high_claims": 1 if line == "GK" else 0, "sweeper_actions": 1 if line == "GK" else 0,
                    "distance_km": 0.0, "sprints": 0, "age": age, "tactical_role": role, "formation": "4-2-3-1",
                    "pos_x": 0.5, "pos_y": 0.5, "recoveries": recov, "touches": 58, "touches_opp_box": 5 if line == "FWD" else 1,
                    "clearances": 3 if line == "DEF" else 0, "headed_clearances": 1 if line == "DEF" else 0,
                    "defensive_actions_total": 6 if line in ("DEF", "MID") else 2, "duels_lost": du_t - du_w,
                    "diving_saves": 2 if line == "GK" else 0, "xgot_faced": 1.3 if line == "GK" else 0.0,
                    "punches": 1 if line == "GK" else 0, "injured_sub_out": inj_out,
                })
            st.players.upsert_player_matches(p_rows)

        # Upcoming fixture (match_id=8806 vs Inter at home)
        st.matches.upsert_upcoming_fixture({
            "team_id": tid,
            "next_match_id": 8806,
            "next_opponent_id": opp_id,
            "next_opponent_name": "Inter",
            "next_competition": "Serie A",
            "next_kickoff_utc": base_dt + timedelta(days=26),
            "next_is_home": True,
            "opp_last_kickoff_utc": base_dt + timedelta(days=20),
            "updated_utc": base_dt + timedelta(days=22),
        })

    # Seed rich Opponent DB for Inter (4 matches before 8806, including 8805!)
    with DuckDBClient(opp_db) as odb:
        ost = StorageFacade(odb.conn)
        for j in range(4):
            omid = 8805 if j == 3 else (9501 + j)
            oko = base_dt + timedelta(days=5 * (j + 1))
            m_row = {
                "match_id": omid, "team_id": opp_id, "opponent_id": tid if j == 3 else 9902,
                "opponent_name": "AC Milan" if j == 3 else "Bologna",
                "competition": "Serie A", "kickoff_utc": oko, "is_home": (j % 2 == 0),
                "goals_for": 1 if j == 3 else 2, "goals_against": 2 if j == 3 else 1,
                "xg_for": 1.65, "xg_against": 1.05, "npxg_for": 1.60, "npxg_against": 1.00,
                "open_play_xg_for": 1.15, "open_play_xg_against": 0.78,
                "set_play_xg_for": 0.45, "set_play_xg_against": 0.22,
                "xgot_for": 1.75, "xgot_against": 1.10, "possession_pct": 58.5,
                "own_half_passes_for": 220, "opp_half_passes_for": 310,
                "own_half_passes_against": 165, "opp_half_passes_against": 180,
                "box_touches_for": 30, "box_touches_against": 16, "poss_won_final3rd_for": 7,
                "def_actions_for": 21, "def_actions_against": 18, "total_duels_density": 115,
                "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0,
                "close_game_mins": 85, "total_mins": 95, "imputed_flag": 0,
            }
            ost.matches.upsert_match(m_row)
            ost.matches.upsert_team_context({
                k: m_row[k] for k in (
                    "match_id", "team_id", "opponent_id", "opponent_name", "competition", "kickoff_utc",
                    "is_home", "goals_for", "goals_against", "xg_for", "xg_against", "npxg_for", "npxg_against",
                    "possession_pct", "own_half_passes_for", "opp_half_passes_for", "own_half_passes_against",
                    "opp_half_passes_against", "def_actions_for", "def_actions_against", "total_duels_density",
                    "is_extra_time", "red_card_mins_for", "red_card_mins_against", "close_game_mins", "total_mins", "imputed_flag",
                )
            })
            ost.matches.upsert_shots([
                {
                    "shot_id": f"o_{omid}_1", "match_id": omid, "team_id": opp_id, "player_id": 2001, "player_name": "Lautaro Martinez",
                    "minute": 35, "x": 96.0, "y": 20.0, "xg": 0.55, "xgot": 0.65,
                    "is_goal": True, "is_penalty": False, "situation": "RegularPlay", "shot_type": "RightFoot",
                    "goal_diff_at_shot": 0, "is_11v11": True,
                },
                {
                    "shot_id": f"o_{omid}_2", "match_id": omid, "team_id": tid, "player_id": 1009, "player_name": "Star Striker",
                    "minute": 70, "x": 95.0, "y": 50.0, "xg": 0.45, "xgot": 0.50,
                    "is_goal": False, "is_penalty": False, "situation": "RegularPlay", "shot_type": "RightFoot",
                    "goal_diff_at_shot": 0, "is_11v11": True,
                },
            ])
            ost.players.upsert_player_matches([
                {
                    "match_id": omid, "team_id": opp_id, "player_id": 2001, "player_name": "Lautaro Martinez",
                    "position_line": "FWD", "in_matchday_squad": True, "is_starter": True, "minutes_played": 90,
                    "sub_on_min": 0, "sub_off_min": 90, "rating": 7.8, "goals": 1, "assists": 0, "xg": 0.58, "xgot": 0.65, "xa": 0.14,
                    "shots_in_box": 3, "shots_out_box": 1, "big_chances_missed": 0, "chances_created": 2,
                    "passes_accurate": 24, "passes_total": 30, "passes_final3rd": 6, "line_breaking_passes": 1,
                    "long_balls_acc": 0, "crosses_acc": 0, "dribbles_succ": 2, "dribbles_att": 3, "fouls_drawn": 2,
                    "possession_lost": 9, "tackles_won": 1, "dribbled_past": 0, "interceptions": 1, "blocks": 0,
                    "duels_won": 7, "duels_total": 12, "aerials_won": 2, "aerials_total": 4, "errors_led_shot": 0,
                    "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1, "saves": 0, "goals_prevented": 0.0,
                    "high_claims": 0, "sweeper_actions": 0, "distance_km": 0.0, "sprints": 0, "age": 28,
                    "tactical_role": "CF", "formation": "3-5-2", "pos_x": 0.5, "pos_y": 0.5, "recoveries": 4,
                    "touches": 44, "touches_opp_box": 7, "clearances": 0, "headed_clearances": 0,
                    "defensive_actions_total": 2, "duels_lost": 5, "diving_saves": 0, "xgot_faced": 0.0,
                    "punches": 0, "injured_sub_out": False,
                },
                {
                    "match_id": omid, "team_id": opp_id, "player_id": 2002, "player_name": "Nicolo Barella",
                    "position_line": "MID", "in_matchday_squad": True, "is_starter": True, "minutes_played": 90,
                    "sub_on_min": 0, "sub_off_min": 90, "rating": 7.6, "goals": 0, "assists": 1, "xg": 0.14, "xgot": 0.15, "xa": 0.34,
                    "shots_in_box": 1, "shots_out_box": 1, "big_chances_missed": 0, "chances_created": 4,
                    "passes_accurate": 58, "passes_total": 66, "passes_final3rd": 11, "line_breaking_passes": 4,
                    "long_balls_acc": 3, "crosses_acc": 1, "dribbles_succ": 2, "dribbles_att": 3, "fouls_drawn": 2,
                    "possession_lost": 7, "tackles_won": 3, "dribbled_past": 1, "interceptions": 2, "blocks": 0,
                    "duels_won": 8, "duels_total": 13, "aerials_won": 1, "aerials_total": 2, "errors_led_shot": 0,
                    "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1, "saves": 0, "goals_prevented": 0.0,
                    "high_claims": 0, "sweeper_actions": 0, "distance_km": 0.0, "sprints": 0, "age": 29,
                    "tactical_role": "B2B_CM", "formation": "3-5-2", "pos_x": 0.5, "pos_y": 0.5, "recoveries": 8,
                    "touches": 82, "touches_opp_box": 3, "clearances": 1, "headed_clearances": 0,
                    "defensive_actions_total": 6, "duels_lost": 5, "diving_saves": 0, "xgot_faced": 0.0,
                    "punches": 0, "injured_sub_out": False,
                },
                {
                    "match_id": omid, "team_id": opp_id, "player_id": 2003, "player_name": "Alessandro Bastoni",
                    "position_line": "DEF", "in_matchday_squad": True, "is_starter": True, "minutes_played": 90,
                    "sub_on_min": 0, "sub_off_min": 90, "rating": 7.4, "goals": 0, "assists": 0, "xg": 0.05, "xgot": 0.05, "xa": 0.12,
                    "shots_in_box": 0, "shots_out_box": 0, "big_chances_missed": 0, "chances_created": 1,
                    "passes_accurate": 64, "passes_total": 70, "passes_final3rd": 9, "line_breaking_passes": 4,
                    "long_balls_acc": 4, "crosses_acc": 1, "dribbles_succ": 1, "dribbles_att": 1, "fouls_drawn": 0,
                    "possession_lost": 5, "tackles_won": 3, "dribbled_past": 0, "interceptions": 3, "blocks": 2,
                    "duels_won": 6, "duels_total": 9, "aerials_won": 3, "aerials_total": 4, "errors_led_shot": 0,
                    "yellow_cards": 0, "red_cards": 0, "fouls_committed": 1, "saves": 0, "goals_prevented": 0.0,
                    "high_claims": 0, "sweeper_actions": 0, "distance_km": 0.0, "sprints": 0, "age": 27,
                    "tactical_role": "CB", "formation": "3-5-2", "pos_x": 0.5, "pos_y": 0.5, "recoveries": 6,
                    "touches": 85, "touches_opp_box": 1, "clearances": 4, "headed_clearances": 2,
                    "defensive_actions_total": 9, "duels_lost": 3, "diving_saves": 0, "xgot_faced": 0.0,
                    "punches": 0, "injured_sub_out": False,
                },
                {
                    "match_id": omid, "team_id": opp_id, "player_id": 2004, "player_name": "Yann Sommer",
                    "position_line": "GK", "in_matchday_squad": True, "is_starter": True, "minutes_played": 90,
                    "sub_on_min": 0, "sub_off_min": 90, "rating": 7.2, "goals": 0, "assists": 0, "xg": 0.0, "xgot": 0.0, "xa": 0.0,
                    "shots_in_box": 0, "shots_out_box": 0, "big_chances_missed": 0, "chances_created": 0,
                    "passes_accurate": 28, "passes_total": 34, "passes_final3rd": 0, "line_breaking_passes": 0,
                    "long_balls_acc": 4, "crosses_acc": 0, "dribbles_succ": 0, "dribbles_att": 0, "fouls_drawn": 0,
                    "possession_lost": 3, "tackles_won": 0, "dribbled_past": 0, "interceptions": 0, "blocks": 0,
                    "duels_won": 0, "duels_total": 0, "aerials_won": 0, "aerials_total": 0, "errors_led_shot": 0,
                    "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0, "saves": 4, "goals_prevented": 0.35,
                    "high_claims": 1, "sweeper_actions": 1, "distance_km": 0.0, "sprints": 0, "age": 37,
                    "tactical_role": "GK", "formation": "3-5-2", "pos_x": 0.5, "pos_y": 0.5, "recoveries": 2,
                    "touches": 40, "touches_opp_box": 0, "clearances": 0, "headed_clearances": 0,
                    "defensive_actions_total": 0, "duels_lost": 0, "diving_saves": 2, "xgot_faced": 1.35,
                    "punches": 1, "injured_sub_out": False,
                },
            ])
        ost.players.upsert_unavailable([
            {
                "match_id": 8805, "team_id": opp_id, "player_id": 2099, "player_name": "Hakan Calhanoglu",
                "age": 32, "unavail_type": "injury", "injury_id": 12, "expected_return": "2026-11-10",
            }
        ])

    return cfg, team_db, opp_db, base_dt


def test_scoreline_model_invariants_and_monotonicity():
    """Poisson + Dixon-Coles probabilities must sum to 1.0, obey strict monotonicity, and generate 3 playbooks."""
    base = compute_scoreline_forecast(1.55, 1.15, our_team_name="AC Milan", opp_team_name="Inter")
    op = base["outcome_probs"]
    assert abs((op["win"] + op["draw"] + op["loss"]) - 1.0) < 1e-3
    assert abs((op["win_pct"] + op["draw_pct"] + op["loss_pct"]) - 100.0) < 1e-6
    mat_sum = sum(sum(r) for r in base["matrix_5x5"])
    assert abs(mat_sum - 1.0) < 1e-3
    assert len(base["top_scorelines"]) == 6
    probs = [s["prob"] for s in base["top_scorelines"]]
    assert probs == sorted(probs, reverse=True)
    assert len(base["scenarios"]) == 3
    assert [s["code"] for s in base["scenarios"]] == ["A_BASE", "B_FAST_START", "C_ADVERSE_GRIND"]

    # Monotonicity checks
    stronger = compute_scoreline_forecast(2.25, 1.15)
    weaker_def = compute_scoreline_forecast(1.55, 1.85)
    assert stronger["outcome_probs"]["win"] > base["outcome_probs"]["win"]
    assert weaker_def["outcome_probs"]["loss"] > base["outcome_probs"]["loss"]

    # Scoreline rank calibration
    top1 = base["top_scorelines"][0]
    chk_hit = rank_actual_scoreline(base, top1["goals_for"], top1["goals_against"])
    assert chk_hit["available"] is True
    assert chk_hit["actual_score_pre_rank"] == 1
    assert "Top-3" in chk_hit["calibration_tag"]


def test_formation_slot_parser_always_sums_to_11():
    """Every valid 3-tier and 4-tier formation (especially 4-4-1-1, 4-2-3-1, 3-4-2-1) must map to strictly 11 starters."""
    for form in ("4-3-3", "3-5-2", "4-4-2", "4-4-1-1", "4-2-3-1", "3-4-2-1", "4-1-4-1", "5-3-1-1", "3-4-3", None):
        slots = _parse_formation_slots(form)
        assert slots["GK"] == 1
        assert sum(slots.values()) == 11, f"Formation {form} summed to {sum(slots.values())}: {slots}"
    assert _parse_formation_slots("4-4-1-1") == {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}
    assert _parse_formation_slots("4-2-3-1") == {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}


def test_opponent_profiler_full_bidirectional_and_baseline_fallback(tmp_path):
    """Opponent profiler must extract rich formation/players/channels from DB and never fabricate in fallback mode."""
    cfg, team_db, opp_db, base_dt = _seed_team_and_opponent_dbs(tmp_path)

    with DuckDBClient(team_db) as tdb, DuckDBClient(opp_db) as odb:
        # Level A: Full bidirectional before match 8806
        prof_rich = build_opponent_profile(
            opp_id=8636,
            opp_name="Inter",
            opp_baseline={"xg_for": 1.75, "xg_against": 1.02, "matches_played": 10},
            team_conn=tdb.conn,
            our_team_id=int(cfg["fotmob_team_id"]),
            opponent_conn=odb.conn,
            cutoff_utc=base_dt + timedelta(days=26),
        )
        assert prof_rich["data_tier"] == "FULL_BIDIRECTIONAL"
        assert prof_rich["primary_formation"] == "3-5-2"
        assert prof_rich["tactical_metrics"]["sample_matches"] == 4
        assert prof_rich["key_players"]["available"] is True
        assert prof_rich["key_players"]["top_attackers"][0]["player_name"] == "Lautaro Martinez"
        assert prof_rich["five_channels"] is not None
        assert len(prof_rich["unavailable_players"]) == 1
        assert prof_rich["unavailable_players"][0]["player_name"] == "Hakan Calhanoglu"

        # Strict cutoff check: before match 8805 (days=20), match 8805 itself must be excluded -> only 3 prior matches
        prof_pre5 = build_opponent_profile(
            opp_id=8636,
            opp_name="Inter",
            opp_baseline={"xg_for": 1.75, "xg_against": 1.02, "matches_played": 10},
            team_conn=tdb.conn,
            our_team_id=int(cfg["fotmob_team_id"]),
            opponent_conn=odb.conn,
            cutoff_utc=base_dt + timedelta(days=20),
        )
        assert prof_pre5["tactical_metrics"]["sample_matches"] == 3

        # Level B: Unseen cross-league opponent -> explicit fallback, ZERO fabrication
        prof_fb = build_opponent_profile(
            opp_id=77777,
            opp_name="Sunderland",
            opp_baseline=None,
            team_conn=tdb.conn,
            our_team_id=int(cfg["fotmob_team_id"]),
            opponent_conn=None,
        )
        assert prof_fb["data_tier"] == "BASELINE_FALLBACK"
        assert prof_fb["primary_formation"] is None
        assert prof_fb["key_players"]["available"] is False
        assert "不编造" in prof_fb["data_tier_label"]


def test_auto_fetch_opponent_triggered_when_missing_and_skipped_when_local_ready(tmp_path, monkeypatch):
    """Mandatory bidirectional mode must auto-invoke sync_opponent_recent_data when local data < 3 matches and skip when corpus already has >=3."""
    cfg, team_db, opp_db, _ = _seed_team_and_opponent_dbs(tmp_path)
    monkeypatch.delenv("FOOTBALL_QUANT_OFFLINE", raising=False)
    out_dir = tmp_path / "out"
    snap_store = PreMatchSnapshotStore(tmp_path / "snaps")

    # Case 1: No local corpus/opponent DB for Inter -> auto_fetch_opponent=True MUST invoke sync_opponent_recent_data
    with patch("src.app.services.analysis_service.sync_opponent_recent_data") as mock_sync:
        mock_sync.return_value = {
            "status": "synced",
            "opponent_id": 8636,
            "db_path": str(opp_db),
            "matches_available": 4,
            "fetched_new": 4,
        }
        payload = run_match_briefing(
            cfg,
            mode="preview",
            db_path=team_db,
            corpus_db_path=None,
            out_dir=out_dir,
            render_charts=False,
            use_cache=False,
            auto_fetch_opponent=True,
            snapshot_store=snap_store,
        )
        assert mock_sync.call_count == 1
        assert mock_sync.call_args.kwargs["opponent_id"] == 8636
        assert mock_sync.call_args.kwargs["allow_network"] is True
        assert payload["opponent_profile"]["data_tier"] == "FULL_BIDIRECTIONAL"
        assert payload["opponent_profile"]["primary_formation"] == "3-5-2"

    # Case 2: Pass corpus_db_path already containing 4 matches for Inter -> ZERO network fetch!
    with patch("src.app.services.analysis_service.sync_opponent_recent_data") as mock_sync:
        payload2 = run_match_briefing(
            cfg,
            mode="preview",
            db_path=team_db,
            corpus_db_path=opp_db,
            out_dir=out_dir,
            render_charts=False,
            use_cache=False,
            auto_fetch_opponent=True,
            snapshot_store=snap_store,
        )
        assert mock_sync.call_count == 0
        assert payload2["opponent_profile"]["data_tier"] == "FULL_BIDIRECTIONAL"


def test_pre_match_broadcaster_preview_and_post_match_snapshot_reconciliation(tmp_path):
    """End-to-end broadcaster workflow: Pre-Match Preview saves snapshot & renders full charts -> Post-Match Review reconciles snapshot & diffs."""
    cfg, team_db, opp_db, _ = _seed_team_and_opponent_dbs(tmp_path)
    out_dir = tmp_path / "out"
    snap_store = PreMatchSnapshotStore(tmp_path / "snaps")

    # 1) Pre-Match Preview (using opp_db as corpus so full bidirectional works offline)
    prev = run_match_briefing(
        cfg,
        mode="preview",
        db_path=team_db,
        corpus_db_path=opp_db,
        out_dir=out_dir,
        render_charts=True,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=snap_store,
    )
    assert prev["available"] is True
    assert prev["broadcaster_cue_sheet"]["headline_pitch"]
    assert len(prev["broadcaster_cue_sheet"]["three_storylines"]) == 3
    assert prev["player_dossier"]["available"] is True
    assert len(prev["player_dossier"]["projected_xi"]) == 11
    assert any(p["exp_xg"] > 0 for p in prev["player_dossier"]["projected_xi"])
    assert any(p["line"] == "GK" and p["exp_xgot_faced"] > 0 for p in prev["player_dossier"]["projected_xi"])
    assert len(prev["tactical_matchup"]["axes_matrix"]) == 5
    assert prev["opponent_profile"]["primary_formation"] == "3-5-2"
    assert (out_dir / "charts" / "ac_milan_match_preview_scoreline.svg").exists()
    assert (out_dir / "charts" / "ac_milan_match_preview_scoreline.png").exists()

    prev_md = (out_dir / "ac_milan_match_preview.md").read_text(encoding="utf-8")
    assert "解说台 60 秒播报提要" in prev_md
    assert "双向战术分析" in prev_md
    assert "赛况推理、比分概率分布与比赛剧本" in prev_md
    assert "详细球员技术数据与本场个人预期" in prev_md
    assert "第 10 项人工一票否决核查清单" in prev_md

    # 2) Freeze a pre-match snapshot explicitly BEFORE kickoff for match_id=8805, then run Post-Match Review on 8805
    snap_store.save_snapshot(cfg["team_key"], prev, match_id=8805, as_of_utc=datetime(2026, 10, 15, 12, 0, 0))
    rev = run_match_briefing(
        cfg,
        mode="review",
        match_id=8805,
        db_path=team_db,
        corpus_db_path=opp_db,
        out_dir=out_dir,
        render_charts=True,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=snap_store,
    )
    assert rev["available"] is True
    assert rev["pre_vs_post_diff"]["snapshot_source"] == "saved_pre_match_snapshot"
    assert rev["pre_vs_post_diff"]["scoreline_check"]["available"] is True
    assert rev["verdict_banner"]["authenticity_tag"]
    assert len(rev["key_insights"]) >= 4
    assert len(rev["tactical_review"]["tactical_highlights"]) >= 1
    assert len(rev["tactical_review"]["tactical_flaws"]) >= 1
    assert len(rev["tactical_review"]["channel_comparison"]) == 5
    assert len(rev["tactical_review"]["match_events_timeline"]) >= 3
    assert len(rev["key_data_updates"]["team_posterior_updates"]) == 3

    # Verify Overperformer & Underperformer accuracy + root causes
    pe = rev["player_evaluation"]
    assert pe["mvp"]["player_name"] == "Star Striker"
    assert any(p["player_name"] == "Star Striker" for p in pe["overperformers"])
    cold_rows = [p for p in pe["underperformers"] if p["player_name"] == "Cold Winger"]
    assert len(cold_rows) == 1
    cold_causes = " ".join(cold_rows[0]["causes"])
    assert "错失" in cold_causes
    assert "致命失误" in cold_causes
    assert "伤退" in cold_causes

    # Verify opponent spotlight populated from opp_db
    assert pe["opponent_match_players"]["available"] is True
    assert pe["opponent_match_players"]["formation"] == "3-5-2"

    # Verify Diverging Bar Chart, Post-Match Physical Shift Chart & clean human Markdown/HTML (zero raw engineering jargon)
    assert (out_dir / "charts" / "ac_milan_match_review_8805_player_delta.svg").exists()
    assert (out_dir / "charts" / "ac_milan_match_review_8805_player_delta.png").exists()
    assert (out_dir / "charts" / "ac_milan_match_review_8805_physical_shift.svg").exists()
    assert (out_dir / "charts" / "ac_milan_match_review_8805_physical_shift.png").exists()
    rev_md = (out_dir / "ac_milan_match_review_8805.md").read_text(encoding="utf-8")
    assert "解说台赛后复盘总览" in rev_md
    assert "核心 Insights" in rev_md
    assert "超出预期球员" in rev_md
    assert "低于预期球员" in rev_md
    assert "赛后体能状态与本场消耗变化" in rev_md
    assert "ac_milan_match_review_8805_physical_shift.png" in rev_md
    assert "重要数据更新账本" in rev_md
    assert "第 10 项人工一票否决核查清单" in rev_md

    # Strict anti-jargon guardrails on finished human-readable reports
    for forbidden in (
        "causal_prior_history",
        "ON_EXPECTATION",
        "OVERPERFORMED",
        "UNDERPERFORMED",
        "Q1_FRESH_STRONG",
        "Q4_NON_LOAD_DECLINE",
        "y_ath",
        "opponent_db",
        "Deterministic Bivariate Poisson",
        "dim_opponent_baselines",
    ):
        assert forbidden not in prev_md, f"Raw jargon '{forbidden}' leaked into preview MD"
        assert forbidden not in rev_md, f"Raw jargon '{forbidden}' leaked into review MD"


def test_post_match_player_expectations_strict_zero_future_leakage(tmp_path):
    """Mutating match 8805's stats or adding a future match 8809 must produce <1e-9 drift in match 8805's pre-match player baselines."""
    cfg, team_db, opp_db, base_dt = _seed_team_and_opponent_dbs(tmp_path)
    m5_ko = base_dt + timedelta(days=20)

    with DuckDBClient(team_db) as db:
        rev1 = build_post_match_review(db.conn, cfg, match_id=8805)
        pe1 = build_post_match_player_evaluation(db.conn, cfg, 8805, m5_ko, rev1)
        base_map_1 = {
            p["player_id"]: (p["exp_rating"], p["exp_xg"], p["exp_xa"], p["base_duel_pct"])
            for p in pe1["all_players"]
        }

        # Mutate Star Striker's stats IN match 8805 (keeping minutes_played=90 identical)
        db.conn.execute(
            "UPDATE fact_player_match SET rating = 4.2, goals = 0, xg = 3.50, xa = 2.20, duels_won = 0 WHERE match_id = 8805 AND player_id = 1009"
        )
        # Also insert a FUTURE match 8809 after m5_ko
        st = StorageFacade(db.conn)
        st.matches.upsert_match({
            "match_id": 8809, "team_id": int(cfg["fotmob_team_id"]), "opponent_id": 9901, "opponent_name": "Verona",
            "competition": "Serie A", "kickoff_utc": base_dt + timedelta(days=30), "is_home": True,
            "goals_for": 5, "goals_against": 0, "xg_for": 4.5, "xg_against": 0.2, "npxg_for": 4.5, "npxg_against": 0.2,
            "open_play_xg_for": 4.0, "open_play_xg_against": 0.2, "set_play_xg_for": 0.5, "set_play_xg_against": 0.0,
            "xgot_for": 4.8, "xgot_against": 0.2, "possession_pct": 70.0, "own_half_passes_for": 200, "opp_half_passes_for": 400,
            "own_half_passes_against": 120, "opp_half_passes_against": 100, "box_touches_for": 45, "box_touches_against": 5,
            "poss_won_final3rd_for": 10, "def_actions_for": 25, "def_actions_against": 12, "total_duels_density": 110,
            "is_extra_time": False, "red_card_mins_for": 0, "red_card_mins_against": 0, "close_game_mins": 20, "total_mins": 95, "imputed_flag": 0,
        })
        st.players.upsert_player_matches([{
            "match_id": 8809, "team_id": int(cfg["fotmob_team_id"]), "player_id": 1009, "player_name": "Star Striker",
            "position_line": "FWD", "in_matchday_squad": True, "is_starter": True, "minutes_played": 90,
            "sub_on_min": 0, "sub_off_min": 90, "rating": 9.9, "goals": 5, "assists": 2, "xg": 3.2, "xgot": 3.8, "xa": 1.2,
            "shots_in_box": 8, "shots_out_box": 2, "big_chances_missed": 0, "chances_created": 5,
            "passes_accurate": 30, "passes_total": 32, "passes_final3rd": 10, "line_breaking_passes": 2,
            "long_balls_acc": 0, "crosses_acc": 0, "dribbles_succ": 5, "dribbles_att": 5, "fouls_drawn": 2,
            "possession_lost": 3, "tackles_won": 2, "dribbled_past": 0, "interceptions": 1, "blocks": 0,
            "duels_won": 12, "duels_total": 12, "aerials_won": 4, "aerials_total": 4, "errors_led_shot": 0,
            "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0, "saves": 0, "goals_prevented": 0.0,
            "high_claims": 0, "sweeper_actions": 0, "distance_km": 0.0, "sprints": 0, "age": 26,
            "tactical_role": "CF", "formation": "4-2-3-1", "pos_x": 0.5, "pos_y": 0.5, "recoveries": 5,
            "touches": 60, "touches_opp_box": 12, "clearances": 0, "headed_clearances": 0,
            "defensive_actions_total": 3, "duels_lost": 0, "diving_saves": 0, "xgot_faced": 0.0, "punches": 0, "injured_sub_out": False,
        }])

        rev2 = build_post_match_review(db.conn, cfg, match_id=8805)
        pe2 = build_post_match_player_evaluation(db.conn, cfg, 8805, m5_ko, rev2)
        base_map_2 = {
            p["player_id"]: (p["exp_rating"], p["exp_xg"], p["exp_xa"], p["base_duel_pct"])
            for p in pe2["all_players"]
        }

    for pid in base_map_1:
        for v1, v2 in zip(base_map_1[pid], base_map_2[pid]):
            assert abs(float(v1) - float(v2)) < 1e-9, f"Future leakage detected for player {pid}: {v1} vs {v2}"


def test_new_charts_and_broadcaster_html_xss_escaping(tmp_path):
    """New SVG/PNG charts and Broadcaster Desk HTML renderers must generate valid assets and escape untrusted HTML."""
    xss = "<script>alert(9)</script>"
    sf = compute_scoreline_forecast(1.8, 1.0, our_team_name=xss, opp_team_name=xss)
    sc_svg = render_scoreline_forecast_svg(xss, xss, xss, xss, sf)
    assert "<script>" not in sc_svg
    assert "&lt;script&gt;" in sc_svg
    assert save_scoreline_forecast_png(tmp_path / "sc.png", "Title", "Sub", "Milan", "Inter", sf) is True
    assert (tmp_path / "sc.png").stat().st_size > 1000

    p_rows = [
        {"player_name": xss, "line": "FWD", "minutes_played": 90, "perf_vs_exp_score": 1.65, "status": "OVERPERFORMED", "short_note": xss},
        {"player_name": "Low Player", "line": "DEF", "minutes_played": 75, "perf_vs_exp_score": -1.25, "status": "UNDERPERFORMED", "short_note": "评5.5, 失误1次"},
    ]
    pd_svg = render_player_delta_svg(xss, xss, p_rows)
    assert "<script>" not in pd_svg
    assert save_player_delta_png(tmp_path / "pd.png", "Title", "Sub", p_rows) is True
    assert (tmp_path / "pd.png").stat().st_size > 1000

    # Verify full broadcaster preview & review HTML escape XSS cleanly
    prev_html = render_match_preview_html(
        xss,
        {
            "available": True,
            "fixture": {"opponent": xss, "competition": "Serie A", "venue_label": "主场"},
            "match_expected": {
                "headline": {"expected_npxg_for": 1.8, "expected_npxg_against": 1.0, "expected_net_npxg": 0.8},
                "opponent_baseline": {"opp_smoothed_xg_for": 1.1, "opp_smoothed_xg_against": 1.4, "source": xss},
                "fatigue_adjustment": {"attack_multiplier": 1.0, "defense_concede_multiplier": 1.0, "ppda_multiplier": 1.0, "reasons": [xss]},
            },
            "comparison_table": [],
            "broadcaster_cue_sheet": {
                "match_tone_label": xss, "headline_pitch": xss, "win_draw_loss_str": "55/25/20",
                "top_scoreline_summary": "2-1", "three_storylines": [xss], "watch_windows": [xss], "key_risk_alert": xss,
            },
            "tactical_matchup": {
                "our_formation": "4-2-3-1", "opp_formation": xss,
                "axes_matrix": [{"dimension": xss, "our_side": xss, "opp_side": xss, "verdict": xss}],
                "our_tactical_keys": [xss], "opponent_threat_keys": [xss], "key_1v1_battles": [{"matchup": xss, "focus": xss}],
            },
            "scoreline_forecast": sf,
        },
        svg_scoreline=sc_svg,
    )
    assert "<script>" not in prev_html
    assert "第 10 项人工一票否决核查清单" in prev_html

    rev_html = render_match_review_html(
        xss,
        {
            "available": True,
            "match_info": {"match_id": 1, "opponent": xss, "competition": "Serie A", "venue_label": "主场", "score": "2-1"},
            "headline": {"actual_npxg_for": 1.9, "actual_npxg_against": 1.0, "adjusted_npxg_for": 1.8, "adjusted_npxg_against": 1.0},
            "bayesian_posterior_update": {"prior_smoothed_npxg_for": 1.4, "posterior_smoothed_npxg_for": 1.5, "delta_npxg_for": 0.1},
            "comparison_table": [],
            "verdict_banner": {"authenticity_tag": xss, "authenticity_tone": "green", "headline_summary": xss, "mvp_text": xss, "top_overperformer_text": xss, "top_underperformer_text": xss, "injury_alert_text": xss},
            "key_insights": [{"category": xss, "title": xss, "detail": xss}],
            "tactical_review": {"tactical_highlights": [{"tag": xss, "title": xss, "evidence": xss}], "tactical_flaws": [{"tag": xss, "title": xss, "evidence": xss}], "tactical_deviations": [], "channel_comparison": [], "match_events_timeline": [{"minute": 10, "type": "GOAL", "text": xss}]},
            "player_highlights_and_flaws": {"highlights": [{"badge": "MVP", "player_name": xss, "line": "FWD", "stat_line": xss, "commentary": xss}], "flaws": []},
        },
        svg_player_delta=pd_svg,
    )
    assert "<script>" not in rev_html
    assert "第 10 项人工一票否决核查清单" in rev_html
