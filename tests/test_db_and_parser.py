from src.db import get_conn
from src.fetcher_fotmob import (
    _parse_ratio,
    _parse_utc,
    _to_float,
    _to_int,
    extract_fixtures,
    parse_and_store_league_baselines,
    parse_and_store_match,
)


def test_parse_helpers():
    assert _to_float("1.45") == 1.45
    assert _to_float("62%") == 62.0
    assert _to_float(None, 3.0) == 3.0
    assert _to_int("12.6") == 13
    assert _parse_ratio("28/34 (82%)") == (28, 34)
    assert _parse_ratio(None) == (0, 0)
    dt = _parse_utc("2026-11-01T18:00:00Z")
    assert dt is not None and dt.year == 2026 and dt.hour == 18


def test_league_baselines_and_idempotency(tmp_path, ac_milan_cfg):
    conn = get_conn(tmp_path / "t.duckdb")
    league_raw = {
        "table": [{
            "data": {
                "table": {
                    "xg": [
                        {"id": 101, "name": "Inter", "played": 10, "xg": 20.0, "xgConceded": 10.0},
                        {"id": 102, "name": "Roma", "played": 10, "scoresStr": "15-12"},
                    ]
                }
            }
        }]
    }
    n1 = parse_and_store_league_baselines(conn, league_raw, ac_milan_cfg)
    n2 = parse_and_store_league_baselines(conn, league_raw, ac_milan_cfg)
    assert n1 == 2 and n2 == 2
    rows = conn.execute("SELECT team_id, smoothed_xg_for_pm, smoothed_xg_against_pm FROM dim_opponent_baselines ORDER BY team_id").fetchall()
    assert len(rows) == 2
    # Inter: (20 + 5*1.32) / 15 = 26.6 / 15 = 1.773
    assert abs(rows[0][1] - round((20.0 + 5 * 1.32) / 15.0, 3)) < 1e-6
    assert abs(rows[0][2] - round((10.0 + 5 * 1.32) / 15.0, 3)) < 1e-6


def test_parse_and_store_match_roundtrip_and_idempotency(tmp_path):
    conn = get_conn(tmp_path / "m.duckdb")
    match_json = {
        "general": {
            "matchId": 777001,
            "leagueName": "Serie A",
            "matchTimeUTCDate": "2026-11-20T19:45:00Z",
            "homeTeam": {"id": 8564, "name": "AC Milan"},
            "awayTeam": {"id": 102, "name": "Roma"},
        },
        "header": {
            "teams": [{"score": 2}, {"score": 1}],
            "status": {"utcTime": "2026-11-20T19:45:00Z", "reason": {"short": "FT"}},
        },
        "content": {
            "matchFacts": {
                "events": {
                    "events": [
                        {"type": "Goal", "time": 20, "isHome": True},
                        {"type": "Goal", "time": 60, "isHome": True},
                        {"type": "Card", "card": "Red", "time": 75, "isHome": True},
                        {"type": "Goal", "time": 82, "isHome": False},
                        {"type": "Substitution", "time": 65, "isHome": True, "swap": [{"id": 202}, {"id": 201}]},
                    ]
                }
            },
            "stats": {
                "Periods": {
                    "All": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "expected_goals", "title": "Expected goals (xG)", "stats": ["1.80", "1.10"]},
                                    {"key": "expected_goals_non_penalty", "title": "xG non-penalty", "stats": ["1.80", "1.10"]},
                                    {"key": "expected_goals_open_play", "title": "xG open play", "stats": ["1.40", "0.80"]},
                                    {"key": "expected_goals_set_play", "title": "xG set play", "stats": ["0.40", "0.30"]},
                                    {"key": "expected_goals_on_target", "title": "xG on target (xGOT)", "stats": ["2.10", "1.20"]},
                                    {"key": "BallPoss", "title": "Ball possession", "stats": [54, 46]},
                                    {"key": "own_half_passes", "title": "Own half", "stats": [190, 180]},
                                    {"key": "opposition_half_passes", "title": "Opposition half", "stats": [240, 160]},
                                    {"key": "tackles", "title": "Tackles", "stats": [14, 12]},
                                    {"key": "interceptions", "title": "Interceptions", "stats": [8, 7]},
                                    {"key": "fouls", "title": "Fouls committed", "stats": [10, 11]},
                                    {"key": "duel_won", "title": "Duels won", "stats": [52, 48]},
                                ]
                            }
                        ]
                    }
                }
            },
            "shotmap": {
                "shots": [
                    {"id": 1, "teamId": 8564, "playerId": 201, "playerName": "Leao", "min": 20, "x": 94.0, "y": 24.0, "expectedGoals": 0.45, "expectedGoalsOnTarget": 0.72, "eventType": "Goal", "situation": "RegularPlay", "shotType": "RightFoot"},
                    {"id": 2, "teamId": 102, "playerId": 901, "playerName": "Dybala", "min": 82, "x": 91.0, "y": 40.0, "expectedGoals": 0.35, "expectedGoalsOnTarget": 0.65, "eventType": "Goal", "situation": "RegularPlay", "shotType": "LeftFoot"},
                ]
            },
            "lineup": {
                "homeTeam": {
                    "starters": [{"id": 201, "name": "Leao", "positionId": 85}],
                    "subs": [{"id": 202, "name": "Okafor", "positionId": 85}, {"id": 203, "name": "Torriani", "positionId": 11}],
                }
            },
            "playerStats": {
                "201": {
                    "teamId": 8564, "name": "Leao", "positionId": 85, "isGoalkeeper": False, "isStarter": True,
                    "stats": [{"stats": {
                        "Minutes played": {"stat": {"value": 65}},
                        "FotMob rating": {"stat": {"value": 7.9}},
                        "Accurate passes": {"stat": {"value": "24/30 (80%)"}},
                        "Possession lost": {"stat": {"value": 9}},
                        "Dribbled past": {"stat": {"value": 1}},
                    }}],
                },
                "202": {
                    "teamId": 8564, "name": "Okafor", "positionId": 85, "isGoalkeeper": False, "isStarter": False,
                    "stats": [{"stats": {
                        "Minutes played": {"stat": {"value": 25}},
                        "FotMob rating": {"stat": {"value": 6.8}},
                        "Accurate passes": {"stat": {"value": "9/11 (82%)"}},
                    }}],
                },
            },
        },
    }

    assert parse_and_store_match(conn, match_json, 8564) is True
    assert parse_and_store_match(conn, match_json, 8564) is True  # Idempotent re-run

    assert conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps").fetchone()[0] == 1
    m_row = conn.execute("SELECT red_card_mins_for, imputed_flag, def_actions_for FROM fact_matches_all_comps").fetchone()
    assert m_row == (15, 0, 32)

    # Shot at min 82 occurs AFTER min 75 red card -> is_11v11 must be False
    s_flags = conn.execute("SELECT minute, is_11v11 FROM fact_shot_events ORDER BY minute").fetchall()
    assert s_flags == [(20, True), (82, False)]

    # Bench sub 203 must be recorded with minutes_played=0 and in_matchday_squad=True
    p_rows = conn.execute("SELECT player_id, minutes_played, in_matchday_squad, sub_on_min, sub_off_min FROM fact_player_match ORDER BY player_id").fetchall()
    assert p_rows == [
        (201, 65, True, 0, 65),
        (202, 25, True, 65, 90),
        (203, 0, True, 0, 0),
    ]


def test_extract_fixtures():
    raw = {
        "fixtures": {
            "allFixtures": {
                "fixtures": [
                    {"id": 1, "status": {"finished": True}},
                    {"id": 2, "status": {"finished": False, "cancelled": True}},
                    {"id": 3, "status": {"finished": False, "cancelled": False}},
                ]
            }
        }
    }
    fin, nxt = extract_fixtures(raw)
    assert len(fin) == 1 and fin[0]["id"] == 1
    assert nxt is not None and nxt["id"] == 3


def test_fotmob_2026_field_mappings_regression(tmp_path):
    """Lock FotMob 2026 dict ratio {value, total}, xGOT title, usualPosition, Card event fallback, and [None, None] header skip."""
    assert _parse_ratio({"value": 70, "total": 79, "type": "fractionWithPercentage"}) == (70, 79)
    conn = get_conn(tmp_path / "fm2026.duckdb")
    match_json = {
        "general": {
            "matchId": 888001, "leagueName": "Serie A", "matchTimeUTCDate": "2026-12-06T19:45:00Z",
            "homeTeam": {"id": 8564, "name": "AC Milan"}, "awayTeam": {"id": 102, "name": "Parma"},
        },
        "header": {"teams": [{"score": 1}, {"score": 0}], "status": {"utcTime": "2026-12-06T19:45:00Z", "reason": {"short": "FT"}}},
        "content": {
            "matchFacts": {
                "events": {
                    "events": [
                        {"type": "Card", "time": 55, "isHome": True, "card": "Yellow", "playerId": 301},
                    ]
                }
            },
            "stats": {
                "Periods": {
                    "All": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "expected_goals", "title": "Expected goals (xG)", "stats": ["1.50", "0.70"]},
                                    {"key": "expected_goals", "title": "Expected goals (xG)", "stats": [None, None]},
                                ]
                            }
                        ]
                    }
                }
            },
            "shotmap": {"shots": []},
            "lineup": {
                "homeTeam": {
                    "starters": [{"id": 301, "name": "Adrien Rabiot", "positionId": 84, "usualPlayingPositionId": 2}],
                    "subs": [{"id": 302, "name": "Strahinja Pavlovic", "usualPlayingPositionId": 1}],
                }
            },
            "playerStats": {
                "301": {
                    "teamId": 8564, "name": "Adrien Rabiot", "positionId": 84, "usualPosition": 2, "isGoalkeeper": False,
                    "stats": [{"stats": {
                        "Minutes played": {"stat": {"value": 90}},
                        "FotMob rating": {"stat": {"value": 7.5}},
                        "Accurate passes": {"stat": {"value": 70, "total": 79, "type": "fractionWithPercentage"}},
                        "Expected goals (xG)": {"stat": {"value": 0.25}},
                        "Expected goals on target (xGOT)": {"stat": {"value": 0.42}},
                        "Errors led to shot": {"stat": {"value": 1}},
                    }}],
                }
            },
        },
    }
    assert parse_and_store_match(conn, match_json, 8564) is True
    # [None, None] header must NOT clobber 1.50 xG!
    assert conn.execute("SELECT xg_for, imputed_flag FROM fact_matches_all_comps WHERE match_id = 888001").fetchone() == (1.5, 0)
    # Rabiot: usualPosition=2 -> MID (not FWD despite positionId=84), passes 70/79, xgot 0.42, error 1, yellow card 1
    row = conn.execute(
        "SELECT position_line, passes_accurate, passes_total, xgot, errors_led_shot, yellow_cards FROM fact_player_match WHERE player_id = 301"
    ).fetchone()
    assert row == ("MID", 70, 79, 0.42, 1, 1)
    # Unused bench sub Pavlovic -> usualPlayingPositionId=1 -> DEF
    sub_line = conn.execute("SELECT position_line FROM fact_player_match WHERE player_id = 302").fetchone()[0]
    assert sub_line == "DEF"

