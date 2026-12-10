from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

from src.app.rendering.theme import fmt_factor_contribution_zh
from src.app.services.analysis_service import run_match_briefing
from src.contracts.engine_protocol import (
    ConfidenceTier,
    FactorContribution,
    FactorDomain,
)
from src.engine.facade import (
    QuantEngineFacade,
    compute_match_expectation,
    compute_poisson_scoreline_matrix,
    decompose_player_two_stage_delta,
)
from src.engine.tactical.coach_profiler import build_coach_tactical_profile
from src.engine.tactical.cross_matchup import build_cross_matchup_state
from src.engine.tactical.drift_audit import build_post_match_tactical_drift
from src.engine.tactical.environment import build_environment_context
from src.ingestion.fotmob_parser import _canonical_competition_id, parse_and_store_team_environment
from src.storage.duckdb_client import DuckDBClient, compute_db_fingerprint
from src.storage.repositories import StorageFacade
from src.storage.snapshot_store import PreMatchSnapshotStore


def _base_cfg() -> dict:
    return {
        "team_key": "test_milan",
        "team_name": "AC Milan",
        "fotmob_team_id": 8564,
        "fotmob_league_id": 55,
        "fotmob_league_slug": "serie-a",
        "bayesian_k": 5,
        "league_prior_npxg": 1.32,
        "league_prior_npxga": 1.32,
        "min_player_minutes": 270,
        "sliding_window_minutes": 900,
        "home_stadium": {"lat": 45.478, "lon": 9.124},
        "stadium_coords": {"Parma": [44.795, 10.338], "Sunderland": [54.914, -1.388]},
    }


def _seed_v32_synthetic_db(db_path: Path) -> None:
    """Seed a clean multi-match synthetic DB matching exact V3.2 schema columns."""
    with DuckDBClient(db_path) as db:
        conn = db.conn
        conn.execute(
            """
            INSERT INTO dim_opponent_baselines
            (team_id, team_name, league_id, matches_played, season_xg_for, season_xg_against, smoothed_xg_for_pm, smoothed_xg_against_pm, updated_utc)
            VALUES
              (8564, 'AC Milan', 55, 10, 18.0, 9.5, 1.80, 0.95, CURRENT_TIMESTAMP),
              (10167, 'Parma', 55, 10, 10.5, 14.5, 1.05, 1.45, CURRENT_TIMESTAMP),
              (9875, 'Napoli', 55, 10, 16.5, 10.5, 1.65, 1.05, CURRENT_TIMESTAMP),
              (8472, 'Sunderland', 47, 10, 11.5, 15.0, 1.15, 1.50, CURRENT_TIMESTAMP)
            """
        )
        base_dt = datetime(2026, 9, 1, 18, 0, 0)
        for i in range(8):
            mid = 700001 + i
            ko = base_dt + timedelta(days=7 * i)
            is_el = i in (3, 6)
            comp = "Europa League" if is_el else "Serie A"
            comp_id = 73 if is_el else 55
            opp_id = 10167 if i % 2 == 0 else 9875
            opp_nm = "Parma" if opp_id == 10167 else "Napoli"
            opp_form = "3-5-2" if opp_id == 10167 else "4-3-3"
            our_form = "3-4-2-1" if i != 4 else "4-3-3"
            is_home = (i % 2 == 0)
            gf, ga = (2, 1) if i % 3 != 0 else (1, 1)

            # fact_matches_all_comps (both Milan & Opponent rows)
            for (t_id, o_id, o_nm, home_f, g_f, g_a, xg_f, xg_a, op_f, op_a, sp_f, sp_a, xgot_f, xgot_a, poss, own_p, opp_p, own_pa, opp_pa, bt_f, bt_a, da_f, da_a) in [
                (8564, opp_id, opp_nm, is_home, gf, ga, 1.75, 0.90, 1.40, 0.70, 0.35, 0.20, 1.85, 0.85, 58.0, 140, 260, 180, 170, 30, 16, 18, 16),
                (opp_id, 8564, "AC Milan", not is_home, ga, gf, 0.90, 1.75, 0.70, 1.40, 0.20, 0.35, 0.85, 1.85, 42.0, 180, 170, 140, 260, 16, 30, 16, 18),
            ]:
                conn.execute(
                    """
                    INSERT INTO fact_matches_all_comps (
                      match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc, is_home,
                      goals_for, goals_against, xg_for, xg_against, npxg_for, npxg_against,
                      open_play_xg_for, open_play_xg_against, set_play_xg_for, set_play_xg_against,
                      xgot_for, xgot_against, possession_pct,
                      own_half_passes_for, opp_half_passes_for, own_half_passes_against, opp_half_passes_against,
                      box_touches_for, box_touches_against, poss_won_final3rd_for,
                      def_actions_for, def_actions_against, total_duels_density,
                      is_extra_time, red_card_mins_for, red_card_mins_against, close_game_mins, total_mins, imputed_flag
                    ) VALUES (
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 6, ?, ?, 130, FALSE, 0, 0, 75, 90, 0
                    )
                    """,
                    [mid, t_id, o_id, o_nm, comp, ko, home_f, g_f, g_a, xg_f, xg_a, xg_f, xg_a, op_f, op_a, sp_f, sp_a, xgot_f, xgot_a, poss, own_p, opp_p, own_pa, opp_pa, bt_f, bt_a, da_f, da_a],
                )
                conn.execute(
                    """
                    INSERT INTO fact_team_match_context (
                      match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc, is_home,
                      goals_for, goals_against, xg_for, xg_against, npxg_for, npxg_against,
                      possession_pct, own_half_passes_for, opp_half_passes_for, own_half_passes_against, opp_half_passes_against,
                      def_actions_for, def_actions_against, total_duels_density,
                      is_extra_time, red_card_mins_for, red_card_mins_against, close_game_mins, total_mins, imputed_flag
                    ) VALUES (
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 130, FALSE, 0, 0, 75, 90, 0
                    )
                    """,
                    [mid, t_id, o_id, o_nm, comp, ko, home_f, g_f, g_a, xg_f, xg_a, xg_f, xg_a, poss, own_p, opp_p, own_pa, opp_pa, da_f, da_a],
                )

            # Tactical meta for BOTH teams (1-game touchline ban caretaker Caridi for Parma in i == 4)
            parma_cid = 99999 if (opp_id == 10167 and i == 4) else (5001 if opp_id == 10167 else 5002)
            parma_cname = "Gaetano Caridi" if parma_cid == 99999 else ("Alberto Gilardino" if opp_id == 10167 else "Antonio Conte")
            conn.execute(
                """
                INSERT INTO fact_match_tactical_meta (
                  match_id, team_id, kickoff_utc, competition_id, competition_name,
                  coach_id, coach_name, formation, opp_team_id, opp_coach_id, opp_coach_name, opp_formation,
                  att_zone_left, att_zone_center, att_zone_right,
                  att_zone_h1_left, att_zone_h1_center, att_zone_h1_right,
                  att_zone_h2_left, att_zone_h2_center, att_zone_h2_right, starter_avg_age
                ) VALUES
                (?, 8564, ?, ?, ?, 1001, 'Massimiliano Allegri', ?, ?, ?, ?, ?, 42.0, 26.0, 32.0, 38.0, 28.0, 34.0, 48.0, 22.0, 30.0, 25.5),
                (?, ?, ?, ?, ?, ?, ?, ?, 8564, 1001, 'Massimiliano Allegri', ?, 30.0, 30.0, 40.0, 32.0, 28.0, 40.0, 28.0, 32.0, 40.0, 24.8)
                """,
                [
                    mid, ko, comp_id, comp, our_form, opp_id, parma_cid, parma_cname, opp_form,
                    mid, opp_id, ko, comp_id, comp, parma_cid, parma_cname, opp_form, our_form,
                ],
            )

            # Substitutions
            conn.execute(
                """
                INSERT INTO fact_match_substitutions (
                  match_id, team_id, sub_seq, kickoff_utc, minute,
                  player_in_id, player_in_name, player_in_role,
                  player_out_id, player_out_name, player_out_role,
                  score_diff_at_sub, injured_out
                ) VALUES
                (?, 8564, 1, ?, 62, 201, 'Samuel Chukwueze', 'AM_W', 202, 'Christian Pulisic', 'AM_W', 1, FALSE),
                (?, 8564, 2, ?, 74, 203, 'Youssouf Fofana', 'CM_DM', 204, 'Tijjani Reijnders', 'CM_DM', 1, FALSE),
                (?, ?, 1, ?, 66, 301, 'Ange-Yoan Bonny', 'ST', 302, 'Mateo Pellegrino', 'ST', -1, FALSE)
                """,
                [mid, ko, mid, ko, mid, opp_id, ko],
            )

            # Shots across 6 15m buckets & 5 channels
            for s_idx, (s_min, sy) in enumerate([(12, 18.0), (28, 34.0), (41, 48.0), (58, 22.0), (72, 35.0), (84, 52.0)]):
                conn.execute(
                    """
                    INSERT INTO fact_shot_events (
                      shot_id, match_id, team_id, player_id, player_name, minute, x, y, xg, xgot,
                      is_goal, is_penalty, situation, shot_type, goal_diff_at_shot, is_11v11
                    ) VALUES (?, ?, 8564, 202, 'Christian Pulisic', ?, 95.0, ?, 0.25, 0.30, ?, FALSE, 'RegularPlay', 'RightFoot', ?, TRUE)
                    """,
                    [f"{mid}_m_{s_idx}", mid, s_min, sy, s_idx == 1, 1 if s_idx > 1 else 0],
                )
            for s_idx, (s_min, sy) in enumerate([(22, 34.0), (65, 50.0)]):
                conn.execute(
                    """
                    INSERT INTO fact_shot_events (
                      shot_id, match_id, team_id, player_id, player_name, minute, x, y, xg, xgot,
                      is_goal, is_penalty, situation, shot_type, goal_diff_at_shot, is_11v11
                    ) VALUES (?, ?, ?, 302, 'Mateo Pellegrino', ?, 92.0, ?, 0.30, 0.25, ?, FALSE, 'RegularPlay', 'RightFoot', 0, TRUE)
                    """,
                    [f"{mid}_o_{s_idx}", mid, opp_id, s_min, sy, s_idx == 0],
                )

            # Players for Milan (11 starters + 2 subs)
            roster = [
                (101, "Mike Maignan", "GK", "GK", 0, 11, 90, True, 0, 0, 7.2, 0, 0, 0.0, 0.0, 0.0, 0.35, 3),
                (102, "Fikayo Tomori", "DEF", "CB", 1, 34, 90, True, 0, 0, 7.1, 0, 0, 0.04, 0.02, 0.02, 0.0, 0),
                (103, "Malick Thiaw", "DEF", "CB", 1, 36, 90, True, 0, 0, 7.0, 0, 0, 0.05, 0.03, 0.01, 0.0, 0),
                (104, "Strahinja Pavlovic", "DEF", "CB", 1, 38, 90, True, 0, 0, 7.0, 0, 0, 0.05, 0.04, 0.02, 0.0, 0),
                (105, "Theo Hernandez", "DEF", "WB_FB", 1, 51, 90, True, 0, 0, 7.3, 0, 0, 0.12, 0.15, 0.18, 0.0, 0),
                (106, "Alexis Saelemaekers", "MID", "WB_FB", 3, 59, 90, True, 0, 0, 7.1, 0, 0, 0.10, 0.12, 0.16, 0.0, 0),
                (204, "Tijjani Reijnders", "MID", "CM_DM", 2, 74, 74, True, 0, 74, 7.5, 1, 0, 0.25, 0.32, 0.20, 0.0, 0),
                (108, "Ardon Jashari", "MID", "CM_DM", 2, 76, 90, True, 0, 0, 7.2, 0, 1, 0.12, 0.14, 0.18, 0.0, 0),
                (202, "Christian Pulisic", "FWD", "AM_W", 3, 84, 62, True, 0, 62, 7.6, 1, 0, 0.42, 0.50, 0.25, 0.0, 0),
                (110, "Rafael Leao", "FWD", "AM_W", 3, 86, 90, True, 0, 0, 7.4, 0, 1, 0.38, 0.40, 0.28, 0.0, 0),
                (111, "Santiago Gimenez", "FWD", "ST", 3, 115, 90, True, 0, 0, 7.1, 0, 0, 0.48, 0.45, 0.08, 0.0, 0),
                (201, "Samuel Chukwueze", "FWD", "AM_W", 3, 88, 28, False, 62, 0, 6.9, 0, 0, 0.15, 0.16, 0.10, 0.0, 0),
                (203, "Youssouf Fofana", "MID", "CM_DM", 2, 65, 16, False, 74, 0, 6.8, 0, 0, 0.04, 0.03, 0.05, 0.0, 0),
            ]
            for (pid, pnm, pline, trole, upos, mpos, mins, st, son, soff, rat, g, a, xg, xgot, xa, gp, sv) in roster:
                conn.execute(
                    """
                    INSERT INTO fact_player_match (
                      match_id, team_id, player_id, player_name, position_line, in_matchday_squad, is_starter,
                      minutes_played, sub_on_min, sub_off_min, rating, goals, assists, xg, xgot, xa,
                      shots_in_box, shots_out_box, big_chances_missed, chances_created,
                      passes_accurate, passes_total, passes_final3rd, line_breaking_passes, long_balls_acc, crosses_acc,
                      dribbles_succ, dribbles_att, fouls_drawn, possession_lost,
                      tackles_won, dribbled_past, interceptions, blocks,
                      duels_won, duels_total, aerials_won, aerials_total, errors_led_shot,
                      yellow_cards, red_cards, fouls_committed, saves, goals_prevented, high_claims, sweeper_actions,
                      distance_km, sprints, age, tactical_role, formation, pos_x, pos_y,
                      recoveries, touches, touches_opp_box, clearances, headed_clearances, defensive_actions_total,
                      duels_lost, diving_saves, xgot_faced, punches, injured_sub_out, usual_pos_id, match_pos_id
                    ) VALUES (
                      ?, 8564, ?, ?, ?, TRUE, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      2, 0, 0, 2,
                      40, 46, 5, 3, 2, 1,
                      2, 3, 1, 8,
                      2, 0, 1, 1,
                      6, 10, 2, 3, 0,
                      0, 0, 1, ?, ?, 0, 0,
                      NULL, 0, 26, ?, ?, 0.55, 0.45,
                      5, 55, 4, 1, 0, 4,
                      4, 1, 0.8, 0, FALSE, ?, ?
                    )
                    """,
                    [mid, pid, pnm, pline, st, mins, son, soff, rat, g, a, xg, xgot, xa, sv, gp, trole, our_form, upos, mpos],
                )

            # Opponent GK + Striker
            conn.execute(
                """
                INSERT INTO fact_player_match (
                  match_id, team_id, player_id, player_name, position_line, in_matchday_squad, is_starter,
                  minutes_played, sub_on_min, sub_off_min, rating, goals, assists, xg, xgot, xa,
                  shots_in_box, shots_out_box, big_chances_missed, chances_created,
                  passes_accurate, passes_total, passes_final3rd, line_breaking_passes, long_balls_acc, crosses_acc,
                  dribbles_succ, dribbles_att, fouls_drawn, possession_lost,
                  tackles_won, dribbled_past, interceptions, blocks,
                  duels_won, duels_total, aerials_won, aerials_total, errors_led_shot,
                  yellow_cards, red_cards, fouls_committed, saves, goals_prevented, high_claims, sweeper_actions,
                  distance_km, sprints, age, tactical_role, formation, pos_x, pos_y,
                  recoveries, touches, touches_opp_box, clearances, headed_clearances, defensive_actions_total,
                  duels_lost, diving_saves, xgot_faced, punches, injured_sub_out, usual_pos_id, match_pos_id
                ) VALUES
                (?, ?, 401, 'Zion Suzuki', 'GK', TRUE, TRUE, 90, 0, 0, 7.3, 0, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 22, 30, 1, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 4, 0.40, 1, 1, NULL, 0, 24, 'GK', ?, 0.1, 0.5, 2, 35, 0, 1, 0, 1, 0, 2, 1.5, 0, FALSE, 0, 11),
                (?, ?, 302, 'Mateo Pellegrino', 'FWD', TRUE, TRUE, 66, 0, 66, 6.8, 0, 0, 0.35, 0.30, 0.05, 2, 0, 0, 1, 12, 18, 1, 0, 0, 0, 1, 2, 1, 9, 0, 0, 0, 0, 4, 9, 3, 5, 0, 0, 0, 1, 0, 0.0, 0, 0, NULL, 0, 24, 'ST', ?, 0.78, 0.5, 2, 24, 3, 0, 0, 1, 5, 0, 0.0, 0, FALSE, 3, 115)
                """,
                [mid, opp_id, opp_form, mid, opp_id, opp_form],
            )

        # Upcoming Europa League match (2026-10-29 20:00 UTC) + Serie A sandwich 71h later
        next_el_ko = base_dt + timedelta(days=58, hours=2)
        next_sa_ko = next_el_ko + timedelta(hours=71)
        conn.execute(
            """
            INSERT INTO meta_upcoming_fixture (
              team_id, next_match_id, next_opponent_id, next_opponent_name, next_competition,
              next_kickoff_utc, next_is_home, opp_last_kickoff_utc, updated_utc
            ) VALUES (8564, 799901, 8472, 'Sunderland', 'Europa League', ?, TRUE, ?, CURRENT_TIMESTAMP)
            """,
            [next_el_ko, base_dt + timedelta(days=54)],
        )
        # Causal standings snapshots as of last finished match (base_dt + 49 days)
        snap_dt = base_dt + timedelta(days=49)
        conn.execute(
            """
            INSERT INTO fact_standings_snapshot (
              competition_id, team_id, team_name, competition_name, rank_idx, total_teams,
              played, wins, draws, losses, pts, goal_diff,
              pts_to_top1, pts_to_top4, pts_to_top8, pts_to_playoff_cut, pts_to_relegation, snapshot_as_of_utc
            ) VALUES
            (55, 8564, 'AC Milan', 'Serie A', 4, 20, 14, 10, 3, 1, 33, 12, -3, 0, 5, 0, 15, ?),
            (73, 8564, 'AC Milan', 'Europa League', 20, 36, 5, 2, 0, 3, 6, -1, -9, -6, -4, 1, 0, ?)
            """,
            [snap_dt, snap_dt],
        )
        conn.execute(
            """
            INSERT INTO fact_schedule_horizon (
              team_id, match_id, competition_id, competition_name, opponent_id, opponent_name,
              kickoff_utc, is_home, finished
            ) VALUES
            (8564, 799901, 73, 'Europa League', 8472, 'Sunderland', ?, TRUE, FALSE),
            (8564, 799902, 55, 'Serie A', 9875, 'Napoli', ?, FALSE, FALSE),
            (8564, 799903, 489, 'Club Friendlies', 9999, 'Friendly FC', ?, TRUE, FALSE)
            """,
            [next_el_ko, next_sa_ko, next_el_ko + timedelta(hours=40)],
        )


def test_snapshot_store_rejects_post_kickoff_leakage_and_accepts_pre_kickoff(tmp_path):
    """Audit Fix B1a: PreMatchSnapshotStore MUST reject post-kickoff saves and post-kickoff reads."""
    store = PreMatchSnapshotStore(snapshots_dir=tmp_path)
    ko = datetime(2026, 12, 6, 14, 0, 0)
    payload = {
        "available": True,
        "fixture": {
            "match_id": 5749770,
            "opponent_id": 10167,
            "opponent": "Parma",
            "kickoff_utc": ko.isoformat(),
        },
        "match_expected": {"headline": {"expected_npxg_for": 1.8, "expected_npxg_against": 0.9}},
    }

    # Attempt post-kickoff save -> MUST be rejected (returns None)
    leaked_path = store.save_snapshot("ac_milan", payload, match_id=5749770, as_of_utc=datetime(2026, 12, 9, 10, 0, 0))
    assert leaked_path is None

    # Manually plant a legacy leaked snapshot file on disk -> load_snapshot MUST refuse it
    bad_file = tmp_path / "ac_milan_match_5749770.json"
    bad_file.write_text(
        json.dumps({"saved_utc": "2026-12-09T10:00:00", "fixture": payload["fixture"], "match_expected": payload["match_expected"]}),
        encoding="utf-8",
    )
    assert store.load_snapshot("ac_milan", match_id=5749770, kickoff_utc=ko.isoformat()) is None

    # Valid pre-kickoff save -> accepted and loaded cleanly
    ok_path = store.save_snapshot("ac_milan", payload, match_id=5749770, as_of_utc=datetime(2026, 12, 5, 18, 0, 0))
    assert ok_path is not None and ok_path.exists()
    loaded = store.load_snapshot("ac_milan", match_id=5749770, kickoff_utc=ko.isoformat())
    assert loaded is not None and loaded["fixture"]["match_id"] == 5749770


def test_europa_league_canonical_id_causal_standings_and_fingerprint(tmp_path):
    """Audit Fix M1 + B1b/B1c: EL 943229->73 canonicalization, causal standings cutoff, friendly exclusion, and DB fingerprint."""
    assert _canonical_competition_id({"leagueId": 943229, "parentLeagueId": 73}) == 73
    assert _canonical_competition_id({"leagueId": 55, "parentLeagueId": None}) == 55

    db_path = tmp_path / "env_test.duckdb"
    _seed_v32_synthetic_db(db_path)
    with DuckDBClient(db_path) as db:
        store = StorageFacade(db.conn)
        fp_before = compute_db_fingerprint(db.conn)
        # Update Serie A standings to a future timestamp AFTER cutoff
        future_dt = datetime(2026, 12, 1, 0, 0, 0)
        db.conn.execute(
            """
            INSERT OR REPLACE INTO fact_standings_snapshot (
              competition_id, team_id, team_name, competition_name, rank_idx, total_teams,
              played, wins, draws, losses, pts, goal_diff,
              pts_to_top1, pts_to_top4, pts_to_top8, pts_to_playoff_cut, pts_to_relegation, snapshot_as_of_utc
            ) VALUES (55, 8564, 'AC Milan', 'Serie A', 1, 20, 18, 14, 3, 1, 45, 22, 0, 6, 12, 0, 25, ?)
            """,
            [future_dt],
        )
        fp_after = compute_db_fingerprint(db.conn)
        assert fp_before != fp_after, "DB fingerprint must change when fact_standings_snapshot updates"

        # Querying with an earlier cutoff MUST NOT return the post-cutoff Dec 1 Serie A snapshot
        early_cut = datetime(2026, 10, 25, 0, 0, 0)
        st_early = store.environment.get_team_standings(8564, cutoff_utc=early_cut)
        assert 55 not in set(st_early["competition_id"].astype(int).tolist())
        assert 73 in set(st_early["competition_id"].astype(int).tolist())

        # Lookahead horizon excludes target match (799901) AND Club Friendlies (489), keeping Napoli (799902)
        target_ko = datetime(2026, 10, 29, 20, 0, 0)
        horizon = store.environment.get_lookahead_fixtures(8564, target_ko, target_match_id=799901, horizon_days=7)
        assert list(horizon["match_id"].astype(int)) == [799902]

        # Test parse_and_store_team_environment uses MAX finished kickoff_utc (not wall-clock now)
        team_json = {
            "details": {"id": 8564, "name": "AC Milan"},
            "fixtures": {
                "allFixtures": {
                    "fixtures": [
                        {
                            "id": "880001",
                            "home": {"id": 8564, "name": "AC Milan"},
                            "away": {"id": 9875, "name": "Napoli"},
                            "tournament": {"leagueId": 55, "name": "Serie A"},
                            "status": {"finished": True, "utcTime": "2026-10-15T18:00:00Z"},
                        }
                    ]
                }
            },
            "table": [
                {
                    "data": {
                        "leagueId": 73,
                        "leagueName": "Europa League",
                        "table": {
                            "all": [
                                {"id": 8564, "idx": 20, "played": 5, "pts": 6, "goalConDiff": -1},
                                {"id": 1, "idx": 1, "played": 5, "pts": 15, "goalConDiff": 10},
                            ]
                        },
                    }
                }
            ],
        }
        parse_and_store_team_environment(db.conn, team_json, 8564)
        st_el = db.conn.execute(
            "SELECT MAX(snapshot_as_of_utc) FROM fact_standings_snapshot WHERE team_id = 8564 AND competition_id = 73"
        ).fetchone()[0]
        assert st_el <= datetime(2026, 10, 21, 0, 0, 0), f"Standings timestamp leaked wall-clock: {st_el}"


def test_active_head_coach_resilient_to_touchline_ban_caretaker(tmp_path):
    """Audit Fix M4: 1-game touchline-ban caretaker (Caridi) sandwiched inside Gilardino's tenure MUST NOT overwrite Gilardino."""
    db_path = tmp_path / "coach_test.duckdb"
    _seed_v32_synthetic_db(db_path)
    with DuckDBClient(db_path) as db:
        prof = build_coach_tactical_profile(db.conn, 10167, team_name="Parma")
        assert prof["available"] is True
        assert prof["coach_name"] == "Alberto Gilardino"
        assert prof["coach_id"] == 5001
        assert prof["tenure_info"]["caretaker_outliers_filtered"] == 1
        assert prof["primary_formation"] == "3-5-2"

        # Milan's special role deployment: Saelemaekers (usual FWD=3 deployed at WB_FB) detected cleanly
        milan_prof = build_coach_tactical_profile(db.conn, 8564, team_name="AC Milan")
        assert milan_prof["coach_name"] == "Massimiliano Allegri"
        adapt_map = {r["player_name"]: r["adaptation_code"] for r in milan_prof["role_deployments"]}
        assert adapt_map.get("Alexis Saelemaekers") == "WINGER_CONVERTED_WINGBACK"


def test_anti_double_counting_invariants_and_resilient_factor_fallback(tmp_path):
    """Verify Anti-Double-Counting Invariants #1/#2/#3 and resilient Chinese fallback for unknown future engine factors."""
    # Invariant #1: Unified single GK adjustment site in scoreline.py
    sc_base = compute_poisson_scoreline_matrix(
        expected_npxg_for=1.70,
        expected_npxg_against=1.00,
        our_gk_goals_prevented_p90=0.0,
        opp_gk_goals_prevented_p90=0.0,
    )
    sc_wall_opp_gk = compute_poisson_scoreline_matrix(
        expected_npxg_for=1.70,
        expected_npxg_against=1.00,
        our_gk_goals_prevented_p90=0.0,
        opp_gk_goals_prevented_p90=0.80,
    )
    assert sc_wall_opp_gk["lambda_goals_for"] < sc_base["lambda_goals_for"]
    assert sc_wall_opp_gk["gk_adjustment_audit"]["opp_gk_lambda_delta"] >= -0.25
    assert sc_wall_opp_gk["lambda_goals_against"] == sc_base["lambda_goals_against"]

    # Invariant #2: Engine 3 tactical/env modifiers in compute_match_expectation are strictly bounded
    baseline = {
        "smoothed_npxg_for": 1.60,
        "smoothed_npxg_against": 1.00,
        "open_play_share": 0.78,
        "raw_metrics": {
            "open_play_xg_for": 1.25,
            "set_play_xg_diff": 0.05,
            "finishing_edge": 0.02,
            "half_pitch_tilt": 0.55,
            "proxy_ppda": 9.5,
            "npxg_against": 1.00,
            "gk_goals_prevented": 0.10,
        },
    }
    fat = {
        "attack_multiplier": 1.0,
        "defense_concede_multiplier": 1.0,
        "ppda_multiplier": 1.0,
        "net_delta": 0.0,
        "ml_orthogonal_deltas": {},
    }
    exp_ext = compute_match_expectation(
        baseline,
        {"team_name": "Parma", "xg_for": 1.05, "xg_against": 1.45, "matches_played": 10},
        True,
        fat,
        _base_cfg(),
        tactical_deltas={"attack_mod": 2.50, "defense_mod": 0.20, "tilt_delta": 0.50, "ppda_mod": 2.0},
        env_deltas={"intensity_mod": 0.50},
    )
    assert exp_ext["tactical_adjustment"]["attack_mod"] == 1.15
    assert exp_ext["tactical_adjustment"]["defense_mod"] == 0.85
    assert exp_ext["environment_adjustment"]["intensity_mod"] == 0.90

    # Invariant #3: Zero-centered channel coupling mean == 1.0
    db_path = tmp_path / "cross_test.duckdb"
    _seed_v32_synthetic_db(db_path)
    cfg = _base_cfg()
    with DuckDBClient(db_path) as db:
        oc = build_coach_tactical_profile(db.conn, 8564, team_name="AC Milan")
        ac = build_coach_tactical_profile(db.conn, 10167, team_name="Parma")
        env_ctx, _ = build_environment_context(
            db.conn, cfg, db.conn, 10167, 73, "Europa League",
            datetime(2026, 10, 29, 20, 0, 0), target_match_id=799901,
        )
        assert env_ctx["our_environment"]["strategic_posture"] == "STRATEGIC_ROTATION_LIKELY"
        assert "VERIFY_SECONDARY_CUP_ROTATION_PRIORITY" in env_ctx["gate10_prompts"]

        tf, factors, what_ifs = build_cross_matchup_state(
            db.conn, cfg, oc, ac, env_ctx, opponent_conn=db.conn, opponent_id=10167
        )
        ch_vals = list(tf["channel_coupling"]["channel_leverage"].values())
        assert abs(sum(ch_vals) / len(ch_vals) - 1.0) < 0.02
        assert len(what_ifs) >= 1

    # Resilient Chinese fallback for future unknown engine factor_code (ZERO raw ALL_CAPS/snake_case leaked)
    future_fc = FactorContribution(
        engine_id="engine4_setpiece_future",
        factor_code="NEW_FUTURE_AERIAL_CORNER_OVERLOAD",
        domain=FactorDomain.TACTICAL,
        target_metric="expected_npxg_for",
        value=1.04,
        mode="multiplier",
        confidence=ConfidenceTier.MEDIUM,
        sample_n=12,
    ).to_dict()
    zh = fmt_factor_contribution_zh(future_fc)
    assert "NEW_FUTURE" not in zh["label_zh"]
    assert "_" not in zh["label_zh"]
    assert zh["impact_zh"] == "+4.0%"


def test_two_stage_delta_identity_and_post_match_drift_and_walk_forward(tmp_path):
    """Verify two-stage algebraic identity, post-match coach drift audit, and zero-leakage Engine 3 Walk-Forward backtest."""
    dec = decompose_player_two_stage_delta(0.45, 0.30, 0.62)
    assert abs((dec["environment_tactical_delta"] + dec["individual_execution_delta"]) - dec["total_delta_vs_season"]) < 1e-6

    db_path = tmp_path / "drift_bt_test.duckdb"
    _seed_v32_synthetic_db(db_path)
    cfg = _base_cfg()
    with DuckDBClient(db_path) as db:
        ko_last = datetime(2026, 10, 20, 18, 0, 0)
        oc_prior = build_coach_tactical_profile(db.conn, 8564, cutoff_utc=ko_last, team_name="AC Milan")
        ac_prior = build_coach_tactical_profile(db.conn, 9875, cutoff_utc=ko_last, team_name="Napoli")
        drift = build_post_match_tactical_drift(
            db.conn, match_id=700008, our_team_id=8564, opp_team_id=9875,
            our_coach_prior=oc_prior, opp_coach_prior=ac_prior,
            expected_channels=oc_prior.get("five_channels"),
        )
        assert drift["available"] is True
        assert drift["our_coach_execution"]["has_halftime_zone_data"] is True
        assert drift["our_coach_execution"]["first_tactical_sub_min"] == 62
        assert drift["channel_drift"]["available"] is True

        # Engine 3 Walk-Forward Backtest (zero-leakage rolling baseline)
        facade = QuantEngineFacade(db.conn, cfg, corpus_conn=db.conn, use_cache=False)
        bt = facade.run_tactical_backtest(min_prior_matches=3, max_eval_matches=20)
        assert bt["available"] is True
        assert bt["n_eval_matches"] >= 3
        assert bt["statistical_power_tier"] in (
            "SMALL_SAMPLE_NON_DEGRADATION_CHECK",
            "MODERATE_SAMPLE",
            "CORPUS_POWERED",
        )
        assert bt["base_metrics"]["npxg_mae"] >= 0.0
        assert bt["full_engine3_metrics"]["rps"] >= 0.0


def test_e2e_v32_preview_and_review_briefing_with_what_if_and_clean_prose(tmp_path):
    """End-to-end V3.2 Pre-Match (with --formation & --rest-players What-If) & Post-Match Review briefing test."""
    db_path = tmp_path / "e2e_v32.duckdb"
    _seed_v32_synthetic_db(db_path)
    out_dir = tmp_path / "outputs"
    snap_dir = tmp_path / "snapshots"
    cfg = _base_cfg()

    # 1. Pre-Match Preview with custom What-If overrides & pre-kickoff ref_utc
    prev = run_match_briefing(
        cfg,
        mode="preview",
        db_path=db_path,
        out_dir=out_dir,
        fmt="all",
        render_charts=True,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=snap_dir),
        ref_utc=datetime(2026, 10, 28, 12, 0, 0),
        formation_override="4-3-3",
        rest_players_override=["Rafael Leao"],
    )
    assert prev["available"] is True
    assert prev["protocol_version"] == "3.2.0"
    assert "tactical.coach_profile" in prev["capabilities"]
    assert "tactical.environment" in prev["capabilities"]
    assert "simulation.what_if" in prev["capabilities"]
    assert len(prev.get("what_if_scenarios") or []) >= 2
    assert prev["player_dossier"]["projected_formation"] == "4-3-3"
    xi_names = {p["player_name"] for p in prev["player_dossier"]["projected_xi"]}
    assert "Rafael Leao" not in xi_names
    assert prev["chart_files"].get("tempo_15m_png")

    # MAJOR-1 regression: skewed canonical CHANNEL_KEYS leverage must produce non-unit zero-centered player leverage
    ch_lev = (prev.get("engine3_tactical", {}).get("tactical_field", {}).get("channel_coupling") or {}).get("channel_leverage") or {}
    if ch_lev and max(ch_lev.values()) - min(ch_lev.values()) > 0.05:
        outfield_levs = [
            float(p["tactical_channel_leverage"])
            for p in prev["player_dossier"]["projected_xi"]
            if p.get("line") != "GK"
        ]
        assert any(abs(v - 1.0) > 1e-3 for v in outfield_levs), "Channel leverage must propagate to outfield XI"
        assert abs(sum(outfield_levs) / len(outfield_levs) - 1.0) <= 0.05, "XI channel leverage must stay zero-centered"

    # MAJOR-3 regression: ML_SQUAD_DEFENSE_READINESS on expected_npxg_against must have higher_is_better=False
    for fl in prev.get("factor_ledger") or []:
        if fl.get("factor_code") == "ML_SQUAD_DEFENSE_READINESS":
            assert fl.get("target_metric") == "expected_npxg_against"
            assert fl.get("higher_is_better") is False

    md_prev = (out_dir / "test_milan_match_preview.md").read_text(encoding="utf-8")
    html_prev = (out_dir / "test_milan_match_preview.html").read_text(encoding="utf-8")
    for text in (md_prev, html_prev):
        assert "Massimiliano Allegri" in text
        assert "What-If" in text
        assert "46'" in text and "60'" in text
        assert "STRATEGIC_ROTATION_LIKELY" not in text
        assert "POSSESSION_VS_COMPACT_LOW_BLOCK" not in text
        assert "VERIFY_SECONDARY_CUP_ROTATION_PRIORITY" not in text

    # MAJOR-4 regression: explicit --opponent override must never leak raw English 'Unknown' competition
    opp_dir = tmp_path / "opp_override_out"
    prev_ov = run_match_briefing(
        cfg,
        mode="preview",
        opponent="Parma",
        db_path=db_path,
        out_dir=opp_dir,
        fmt="all",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=snap_dir),
        formation_override="4-3-3",
    )
    assert prev_ov["available"] is True
    assert str(prev_ov["fixture"]["competition"]).lower() != "unknown"
    md_ov = (opp_dir / "test_milan_match_preview.md").read_text(encoding="utf-8")
    html_ov = (opp_dir / "test_milan_match_preview.html").read_text(encoding="utf-8")
    assert "Unknown" not in md_ov and "Unknown" not in html_ov

    # 2. Post-Match Review
    rev = run_match_briefing(
        cfg,
        mode="review",
        match_id=700008,
        db_path=db_path,
        out_dir=out_dir,
        fmt="all",
        render_charts=True,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=snap_dir),
    )
    assert rev["available"] is True
    assert rev.get("tactical_drift", {}).get("available") is True
    md_rev = (out_dir / "test_milan_match_review_700008.md").read_text(encoding="utf-8")
    html_rev = (out_dir / "test_milan_match_review_700008.html").read_text(encoding="utf-8")
    # MAJOR-2 regression: verify dominant H1->H2 corridor shift matches exact signed corridor delta
    oc_ex = rev["tactical_drift"]["our_coach_execution"]
    if oc_ex.get("has_halftime_zone_data"):
        dom_k = oc_ex["dominant_h2_shift_corridor"]
        expected_delta = float(oc_ex["h1_to_h2_shift_pct"][dom_k])
        assert f"{expected_delta:+.1f}%" in md_rev
        assert f"{expected_delta:+.1f}%" in html_rev
    for text in (md_rev, html_rev):
        assert "双方主帅临场指挥与战术偏离复盘" in text
        assert "SIGNIFICANT_HALFTIME_CORRIDOR_PIVOT" not in text
        assert "EXECUTED_AS_PLANNED" not in text
