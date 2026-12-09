import builtins
import importlib
import sys

from src.ingestion.fotmob_parser import parse_and_store_match
from src.ingestion.sync_service import rebuild_corpus_db_from_raw, rebuild_team_db_from_raw
from src.ingestion.tm_parser import parse_tm_injuries_html
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade


def _sample_match(mid: int, home_id: int, away_id: int, home_name: str, away_name: str, utc: str) -> dict:
    return {
        "general": {
            "matchId": mid,
            "leagueName": "Serie A",
            "matchTimeUTCDate": utc,
            "homeTeam": {"id": home_id, "name": home_name},
            "awayTeam": {"id": away_id, "name": away_name},
        },
        "header": {
            "teams": [{"score": 2}, {"score": 1}],
            "status": {"utcTime": utc, "reason": {"short": "FT"}},
        },
        "content": {
            "matchFacts": {"events": {"events": []}},
            "stats": {
                "Periods": {
                    "All": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "expected_goals", "title": "Expected goals (xG)", "stats": ["1.70", "0.90"]},
                                    {"key": "expected_goals_non_penalty", "title": "xG non-penalty", "stats": ["1.70", "0.90"]},
                                    {"key": "expected_goals_open_play", "title": "xG open play", "stats": ["1.30", "0.70"]},
                                    {"key": "expected_goals_set_play", "title": "xG set play", "stats": ["0.40", "0.20"]},
                                    {"key": "expected_goals_on_target", "title": "xG on target (xGOT)", "stats": ["1.95", "1.00"]},
                                    {"key": "BallPoss", "title": "Ball possession", "stats": [56, 44]},
                                    {"key": "own_half_passes", "title": "Own half", "stats": [190, 180]},
                                    {"key": "opposition_half_passes", "title": "Opposition half", "stats": [250, 150]},
                                    {"key": "tackles", "title": "Tackles", "stats": [15, 12]},
                                    {"key": "interceptions", "title": "Interceptions", "stats": [9, 6]},
                                    {"key": "fouls", "title": "Fouls committed", "stats": [11, 13]},
                                    {"key": "duel_won", "title": "Duels won", "stats": [54, 46]},
                                ]
                            }
                        ]
                    }
                }
            },
            "shotmap": {
                "shots": [
                    {
                        "id": 1, "teamId": home_id, "playerId": home_id * 10 + 1, "playerName": f"{home_name} Fwd",
                        "min": 32, "x": 93.0, "y": 30.0, "expectedGoals": 0.40, "expectedGoalsOnTarget": 0.60,
                        "eventType": "Goal", "situation": "RegularPlay", "shotType": "RightFoot",
                    }
                ]
            },
            "lineup": {
                "homeTeam": {
                    "formation": "4-3-3",
                    "starters": [{"id": home_id * 10 + 1, "name": f"{home_name} Fwd", "positionId": 105, "usualPlayingPositionId": 3, "age": 25}],
                    "subs": [],
                    "unavailable": [],
                },
                "awayTeam": {
                    "formation": "4-4-2",
                    "starters": [{"id": away_id * 10 + 1, "name": f"{away_name} Mid", "positionId": 72, "usualPlayingPositionId": 2, "age": 27}],
                    "subs": [],
                    "unavailable": [],
                },
            },
            "playerStats": {
                str(home_id * 10 + 1): {
                    "teamId": home_id, "name": f"{home_name} Fwd", "positionId": 105, "usualPosition": 3, "isGoalkeeper": False,
                    "stats": [{"stats": {
                        "Minutes played": {"stat": {"value": 90}},
                        "FotMob rating": {"stat": {"value": 7.6}},
                        "Accurate passes": {"stat": {"value": 28, "total": 34}},
                        "Possession lost": {"stat": {"value": 6}},
                        "Dribbled past": {"stat": {"value": 1}},
                    }}],
                },
                str(away_id * 10 + 1): {
                    "teamId": away_id, "name": f"{away_name} Mid", "positionId": 72, "usualPosition": 2, "isGoalkeeper": False,
                    "stats": [{"stats": {
                        "Minutes played": {"stat": {"value": 90}},
                        "FotMob rating": {"stat": {"value": 6.9}},
                        "Accurate passes": {"stat": {"value": 40, "total": 46}},
                        "Possession lost": {"stat": {"value": 5}},
                        "Dribbled past": {"stat": {"value": 2}},
                    }}],
                },
            },
        },
    }


def test_offline_parsers_require_zero_playwright_or_httpx(monkeypatch):
    """Importing and running fotmob_parser & tm_parser must succeed even when playwright and httpx are blocked."""
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name.startswith("playwright") or name.startswith("httpx"):
            raise ImportError(f"Blocked in offline test: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    sys.modules.pop("src.ingestion.fotmob_parser", None)
    sys.modules.pop("src.ingestion.tm_parser", None)

    fp_mod = importlib.import_module("src.ingestion.fotmob_parser")
    tp_mod = importlib.import_module("src.ingestion.tm_parser")
    assert callable(fp_mod.parse_and_store_match)
    assert callable(tp_mod.parse_tm_injuries_html)

    html = """
    <table class="items"><tbody>
      <tr><td class="hauptlink"><a href="#">Fikayo Tomori</a></td><td>DEF</td><td>28</td><td>Hamstring strain</td><td>2026-12-20</td></tr>
      <tr><td class="hauptlink"><a href="#">Ismael Bennacer</a></td><td>MID</td><td>28</td><td>Ankle sprain</td><td>2026-12-25</td></tr>
    </tbody></table>
    """
    rows = parse_tm_injuries_html(html, club_id=5)
    assert len(rows) == 2
    assert rows[0]["player_name_norm"] == "fikayotomori" and rows[0]["muscle_injury_flag"] == 1
    assert rows[1]["player_name_norm"] == "ismaelbennacer" and rows[1]["impact_injury_flag"] == 1


def test_pure_offline_rebuild_team_and_corpus_from_raw_store(tmp_path, ac_milan_cfg):
    """rebuild_team_db_from_raw & rebuild_corpus_db_from_raw must rebuild DuckDB identically from categorized RawStore."""
    raw_root = tmp_path / "database" / "raw"
    rs = RawStore(raw_root=raw_root, legacy_raw_dir=tmp_path / "no_legacy")

    # Seed categorized L1 archive: league table, team fixtures, 2 matches (1 Milan, 1 Inter vs Roma), TM injuries
    rs.save_league(55, {
        "table": [{
            "data": {
                "table": {
                    "xg": [
                        {"id": 8564, "name": "AC Milan", "played": 10, "xg": 18.0, "xgConceded": 9.0},
                        {"id": 102, "name": "Roma", "played": 10, "xg": 14.0, "xgConceded": 12.0},
                        {"id": 101, "name": "Inter", "played": 10, "xg": 21.0, "xgConceded": 8.0},
                    ]
                }
            }
        }]
    })
    rs.save_team(8564, {
        "fixtures": {
            "allFixtures": {
                "fixtures": [
                    {"id": 600001, "status": {"finished": True, "utcTime": "2026-11-15T19:45:00Z"}},
                    {
                        "id": 600099,
                        "home": {"id": 8564, "name": "AC Milan"},
                        "away": {"id": 101, "name": "Inter"},
                        "tournament": {"name": "Serie A"},
                        "status": {"finished": False, "cancelled": False, "utcTime": "2026-11-22T19:45:00Z"},
                    },
                ]
            }
        }
    })
    rs.save_team(101, {
        "fixtures": {
            "allFixtures": {
                "fixtures": [
                    {"id": 600002, "status": {"finished": True, "utcTime": "2026-11-16T19:45:00Z"}},
                ]
            }
        }
    })
    m_milan = _sample_match(600001, 8564, 102, "AC Milan", "Roma", "2026-11-15T19:45:00Z")
    m_other = _sample_match(600002, 101, 102, "Inter", "Roma", "2026-11-16T19:45:00Z")
    rs.save_match(600001, m_milan)
    rs.save_match(600002, m_other)
    rs.save_tm_injuries(5, [{
        "player_name_norm": "fikayotomori", "club_id": 5,
        "muscle_injury_flag": 1, "impact_injury_flag": 0,
        "current_injury": "Hamstring", "updated_utc": "2026-11-16T10:00:00",
    }])

    team_db = tmp_path / "database" / "duckdb" / "teams" / "ac_milan.duckdb"
    t_res = rebuild_team_db_from_raw(ac_milan_cfg, db_path=team_db, raw_store=rs)
    assert t_res["matches_stored"] == 1  # only Milan match
    assert t_res["baselines_stored"] == 3
    assert t_res["upcoming_restored"] is True
    assert t_res["tm_injuries_restored"] == 1

    # Compare rebuilt DB row against direct parse_and_store_match
    direct_db = tmp_path / "direct.duckdb"
    with DuckDBClient(direct_db) as ddb:
        parse_and_store_match(ddb.conn, m_milan, 8564)
        expected_row = StorageFacade(ddb.conn).matches.get_team_matches(8564).to_dict(orient="records")[0]
    with DuckDBClient(team_db) as tdb:
        rebuilt_row = StorageFacade(tdb.conn).matches.get_team_matches(8564).to_dict(orient="records")[0]
        assert rebuilt_row == expected_row
        up_df = StorageFacade(tdb.conn).matches.get_upcoming_fixture(8564)
        assert len(up_df) == 1 and str(up_df.iloc[0]["next_opponent_name"]) == "Inter"

    # Corpus rebuild must ingest BOTH sides of BOTH matches (2 unique matches -> 4 team contexts)
    corpus_db = tmp_path / "database" / "duckdb" / "corpus" / "serie_a.duckdb"
    c_res = rebuild_corpus_db_from_raw(ac_milan_cfg, corpus_db_path=corpus_db, raw_store=rs)
    assert c_res["unique_matches_stored"] == 2
    assert c_res["team_match_contexts"] == 4
    assert c_res["player_appearances"] == 4
