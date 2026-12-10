from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

from src.app.services.acceptance_service import evaluate_report_quality_pillar
from src.app.services.optimization_service import run_declarative_intent
from src.contracts.engine_protocol import TacticalOverrides
from src.contracts.intent_protocol import (
    AvailabilityStatus,
    DataRequirement,
    ExecutionMode,
)
from src.contracts.param_protocol import DatasetScopeSpec, OptimizationRequest
from src.engine.calibration.feature_registry import (
    FEATURE_GROUPS,
    MARKET_BENCHMARK_COLUMNS,
    get_feature_columns_for_tiers,
)
from src.engine.facade import QuantEngineFacade
from src.ingestion.acquisition_planner import (
    resolve_and_fulfill_requirements,
    resolve_league_from_team_raw,
    resolve_league_identifier,
)
from src.ingestion.fotmob_parser import (
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_for_lake,
    parse_and_store_team_environment,
)
from src.storage.cache_store import FeatureCacheStore, TrainingSetCacheStore
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade


def _build_3421_match_json(
    mid: int,
    ko_iso: str,
    our_tid: int,
    opp_tid: int,
    is_home: bool,
    starters_spec: list[tuple[int, str, int, int, float, float, float]],
    subs_spec: list[tuple[int, str, int, int, float]],
    injured_sub_pid: int | None = None,
    our_xg: float = 1.65,
    opp_xg: float = 0.95,
) -> dict:
    hid, aid = (our_tid, opp_tid) if is_home else (opp_tid, our_tid)
    h_xg, a_xg = (our_xg, opp_xg) if is_home else (opp_xg, our_xg)

    our_starters = []
    for pid, name, pos_id, u_pos, px, py, _ in starters_spec:
        sub_ev = []
        if injured_sub_pid is not None and pid == injured_sub_pid:
            sub_ev = [{"time": 54, "type": "subOut", "reason": "injury"}]
        our_starters.append(
            {
                "id": pid,
                "name": name,
                "age": 26,
                "positionId": pos_id,
                "usualPlayingPositionId": u_pos,
                "horizontalLayout": {"x": px, "y": py},
                "performance": {"substitutionEvents": sub_ev},
            }
        )
    our_subs = [
        {
            "id": pid,
            "name": name,
            "age": 23,
            "positionId": pos_id,
            "usualPlayingPositionId": u_pos,
            "performance": {"substitutionEvents": [{"time": 68, "type": "subIn", "reason": "tactical"}]},
        }
        for pid, name, pos_id, u_pos, _ in subs_spec
    ]

    opp_starters = []
    opp_roles = [
        (11, 0, "GK", 0.05, 0.50),
        (32, 1, "CB", 0.25, 0.30),
        (34, 1, "CB", 0.25, 0.70),
        (38, 1, "LB", 0.33, 0.14),
        (36, 1, "RB", 0.33, 0.86),
        (64, 2, "DM", 0.48, 0.38),
        (66, 2, "CM", 0.52, 0.62),
        (84, 2, "AM", 0.68, 0.50),
        (88, 3, "LW", 0.76, 0.18),
        (82, 3, "RW", 0.76, 0.82),
        (115, 3, "ST", 0.88, 0.50),
    ]
    for i, (pos_id, u_pos, tag, px, py) in enumerate(opp_roles):
        opp_starters.append(
            {
                "id": opp_tid * 100 + i,
                "name": f"Opp_{opp_tid}_{tag}_{i}",
                "age": 25,
                "positionId": pos_id,
                "usualPlayingPositionId": u_pos,
                "horizontalLayout": {"x": px, "y": py},
                "performance": {"substitutionEvents": []},
            }
        )

    our_side = {
        "id": our_tid,
        "formation": "3-4-2-1",
        "averageStarterAge": 26.2,
        "coach": {"id": 9001, "name": "Coach Alpha"},
        "starters": our_starters,
        "subs": our_subs,
        "unavailable": [],
    }
    opp_side = {
        "id": opp_tid,
        "formation": "4-2-3-1",
        "averageStarterAge": 25.8,
        "coach": {"id": 9000 + opp_tid, "name": f"Coach_{opp_tid}"},
        "starters": opp_starters,
        "subs": [],
        "unavailable": [],
    }

    pstats = {}
    for pid, name, pos_id, u_pos, _, _, r_val in starters_spec:
        is_gk = u_pos == 0
        mins = 54 if (injured_sub_pid is not None and pid == injured_sub_pid) else 90
        pstats[str(pid)] = {
            "teamId": our_tid,
            "name": name,
            "isStarter": True,
            "stats": [
                {
                    "stats": {
                        "Minutes played": {"stat": {"value": mins}},
                        "FotMob rating": {"stat": {"value": r_val}},
                        "Goals": {"stat": {"value": 1 if pos_id == 115 else 0}},
                        "Expected goals (xG)": {"stat": {"value": 0.45 if pos_id == 115 else 0.08}},
                        "Expected assists (xA)": {"stat": {"value": 0.16 if u_pos in (2, 3) else 0.03}},
                        "Chances created": {"stat": {"value": 2 if u_pos in (2, 3) else 0}},
                        "Accurate passes": {"stat": {"value": 42, "total": 48}},
                        "Recoveries": {"stat": {"value": 6}},
                        "Touches": {"stat": {"value": 58}},
                        "Duels won": {"stat": {"value": 6}},
                        "Duels lost": {"stat": {"value": 3}},
                        "Tackles won": {"stat": {"value": 2}},
                        "Interceptions": {"stat": {"value": 2}},
                        "Saves": {"stat": {"value": 3 if is_gk else 0}},
                        "Goals prevented": {"stat": {"value": 0.20 if is_gk else 0.0}},
                    }
                }
            ],
        }
    for pid, name, pos_id, u_pos, r_val in subs_spec:
        pstats[str(pid)] = {
            "teamId": our_tid,
            "name": name,
            "isStarter": False,
            "stats": [
                {
                    "stats": {
                        "Minutes played": {"stat": {"value": 22}},
                        "FotMob rating": {"stat": {"value": r_val}},
                        "Goals": {"stat": {"value": 0}},
                        "Expected goals (xG)": {"stat": {"value": 0.05}},
                        "Accurate passes": {"stat": {"value": 14, "total": 17}},
                        "Recoveries": {"stat": {"value": 2}},
                        "Touches": {"stat": {"value": 20}},
                        "Duels won": {"stat": {"value": 2}},
                        "Duels lost": {"stat": {"value": 2}},
                    }
                }
            ],
        }
    for sp in opp_starters:
        pid = sp["id"]
        is_gk = sp["usualPlayingPositionId"] == 0
        pstats[str(pid)] = {
            "teamId": opp_tid,
            "name": sp["name"],
            "isStarter": True,
            "stats": [
                {
                    "stats": {
                        "Minutes played": {"stat": {"value": 90}},
                        "FotMob rating": {"stat": {"value": 6.6}},
                        "Accurate passes": {"stat": {"value": 34, "total": 42}},
                        "Recoveries": {"stat": {"value": 5}},
                        "Touches": {"stat": {"value": 48}},
                        "Duels won": {"stat": {"value": 4}},
                        "Duels lost": {"stat": {"value": 5}},
                        "Saves": {"stat": {"value": 3 if is_gk else 0}},
                        "Goals prevented": {"stat": {"value": 0.05 if is_gk else 0.0}},
                    }
                }
            ],
        }

    h_side, a_side = (our_side, opp_side) if is_home else (opp_side, our_side)
    return {
        "general": {
            "matchId": mid,
            "matchTimeUTCDate": ko_iso,
            "leagueId": 55,
            "parentLeagueId": 55,
            "leagueName": "Serie A",
            "homeTeam": {"id": hid, "name": "AC Milan" if hid == our_tid else f"Opp_{opp_tid}"},
            "awayTeam": {"id": aid, "name": "AC Milan" if aid == our_tid else f"Opp_{opp_tid}"},
            "started": True,
            "finished": True,
        },
        "header": {
            "teams": [
                {"id": hid, "score": 2 if hid == our_tid else 1},
                {"id": aid, "score": 1 if aid != our_tid else 2},
            ],
            "status": {"utcTime": ko_iso, "finished": True, "started": True},
        },
        "content": {
            "matchFacts": {
                "infoBox": {
                    "Referee": {"text": "Daniele Chiffi"},
                    "Stadium": {"name": "San Siro", "lat": 45.478, "long": 9.124, "capacity": 75817},
                    "Attendance": 71000,
                },
                "events": {
                    "events": (
                        [
                            {
                                "type": "Substitution",
                                "time": 54,
                                "isHome": is_home,
                                "injuredPlayerOut": True,
                                "swap": [
                                    {"id": subs_spec[0][0], "name": subs_spec[0][1]},
                                    {"id": injured_sub_pid, "name": "Injured Starter"},
                                ],
                            }
                        ]
                        if injured_sub_pid is not None and subs_spec
                        else []
                    )
                },
            },
            "momentum": {
                "main": {
                    "data": [{"minute": m, "value": 28 if m < 45 else 42} for m in range(1, 91, 3)]
                }
            },
            "stats": {
                "Periods": {
                    "All": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "BallPossesion", "stats": [57, 43]},
                                    {"key": "expected_goals", "stats": [str(h_xg), str(a_xg)]},
                                    {"key": "expected_goals_open_play", "stats": [str(round(h_xg * 0.85, 2)), str(round(a_xg * 0.85, 2))]},
                                    {"key": "expected_goals_on_target", "stats": [str(round(h_xg * 1.02, 2)), str(round(a_xg * 0.96, 2))]},
                                    {"key": "total_shots", "stats": [15, 9]},
                                    {"key": "ShotsOnTarget", "stats": [6, 3]},
                                    {"key": "big_chance", "stats": [3, 1]},
                                    {"key": "big_chance_missed_title", "stats": [1, 0]},
                                    {"key": "shots_inside_box", "stats": [11, 5]},
                                    {"key": "corners", "stats": [6, 3]},
                                    {"key": "passes", "stats": [510, 380]},
                                    {"key": "accurate_passes", "stats": ["445 (87%)", "310 (82%)"]},
                                    {"key": "touches_opp_box", "stats": [28, 14]},
                                    {"key": "tackles_succeeded", "stats": ["14 (65%)", "11 (55%)"]},
                                    {"key": "interceptions", "stats": [10, 8]},
                                    {"key": "clearances", "stats": [14, 19]},
                                    {"key": "fouls", "stats": [11, 13]},
                                ]
                            }
                        ]
                    },
                    "FirstHalf": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "BallPossesion", "stats": [54, 46]},
                                    {"key": "expected_goals", "stats": [str(round(h_xg * 0.44, 2)), str(round(a_xg * 0.55, 2))]},
                                    {"key": "total_shots", "stats": [7, 5]},
                                ]
                            }
                        ]
                    },
                    "SecondHalf": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "BallPossesion", "stats": [60, 40]},
                                    {"key": "expected_goals", "stats": [str(round(h_xg * 0.56, 2)), str(round(a_xg * 0.45, 2))]},
                                    {"key": "total_shots", "stats": [8, 4]},
                                ]
                            }
                        ]
                    },
                }
            },
            "lineup": {
                "homeTeam": h_side,
                "awayTeam": a_side,
            },
            "playerStats": pstats,
            "shotmap": {
                "shots": [
                    {"id": 1, "teamId": hid, "playerId": h_side["starters"][-1]["id"], "playerName": h_side["starters"][-1]["name"], "min": 28, "x": 91.0, "y": 34.0, "expectedGoals": round(h_xg * 0.6, 2), "expectedGoalsOnTarget": round(h_xg * 0.65, 2), "eventType": "Goal", "situation": "RegularPlay", "shotType": "RightFoot"},
                    {"id": 2, "teamId": aid, "playerId": a_side["starters"][-1]["id"], "playerName": a_side["starters"][-1]["name"], "min": 65, "x": 89.0, "y": 36.0, "expectedGoals": round(a_xg, 2), "expectedGoalsOnTarget": round(a_xg * 0.9, 2), "eventType": "Goal", "situation": "RegularPlay", "shotType": "LeftFoot"},
                ]
            },
        },
    }


def _seed_v5_team_db(db_path: Path, upcoming_opp_id: int = 8472, upcoming_opp_name: str = "Sunderland"):
    our_tid = 8564
    starters_3421 = [
        (1001, "Mike Maignan", 11, 0, 0.06, 0.50, 7.2),
        (1002, "Strahinja Pavlovic", 32, 1, 0.24, 0.22, 7.1),
        (1003, "Matteo Gabbia", 34, 1, 0.24, 0.50, 7.3),      # Will be marked INJURED in squad!
        (1004, "Fikayo Tomori", 36, 1, 0.24, 0.78, 7.0),
        (1005, "Pervis Estupinan", 38, 1, 0.45, 0.12, 7.0),
        (1006, "Adrien Rabiot", 64, 2, 0.46, 0.38, 7.6),      # Will be INJURED in squad + injured_sub_out!
        (1007, "Youssouf Fofana", 66, 2, 0.46, 0.62, 7.2),
        (1008, "Alexis Saelemaekers", 37, 1, 0.45, 0.88, 7.1),
        (1009, "Christian Pulisic", 88, 3, 0.68, 0.30, 7.5),
        (1010, "Rafael Leao", 82, 3, 0.68, 0.70, 7.4),
        (1011, "Santiago Gimenez", 115, 3, 0.86, 0.50, 7.2),
    ]
    subs_pool = [
        (1012, "Koni De Winter", 34, 1, 6.9),
        (1013, "Samuele Ricci", 64, 2, 7.0),
        (1014, "Luka Modric", 66, 2, 7.1),
        (1015, "Christopher Nkunku", 88, 3, 6.8),
    ]

    team_raw = {
        "details": {"id": our_tid, "name": "AC Milan", "primaryLeagueId": 55, "primaryLeagueName": "Serie A"},
        "overview": {
            "venue": {
                "widget": {"name": "San Siro", "city": "Milano", "location": [45.478, 9.124]},
                "statPairs": [["Surface", "Grass"], ["Capacity", "75817"]],
            },
            "lastLineupStats": {
                "unavailable": [
                    {
                        "id": 1006,
                        "name": "Adrien Rabiot",
                        "unavailability": {"type": "injury", "expectedReturn": "Mid December 2026"},
                    }
                ]
            },
            "nextMatch": {
                "id": 990001,
                "home": {"id": our_tid, "name": "AC Milan"},
                "away": {"id": upcoming_opp_id, "name": upcoming_opp_name},
                "status": {"utcTime": "2026-12-10T20:00:00Z"},
                "odds": {
                    "odds": {
                        "matchfactMarkets": [
                            {
                                "headerTranslationKey": "who_will_win",
                                "selections": [
                                    {"name": "1", "oddsDecimal": "1.80"},
                                    {"name": "X", "oddsDecimal": "3.70"},
                                    {"name": "2", "oddsDecimal": "4.33"},
                                ],
                            }
                        ]
                    }
                },
            },
            "coachHistory": [
                {"id": 9001, "name": "Coach Alpha", "season": "2026/2027", "leagueId": 55, "win": 10, "draw": 3, "loss": 1, "pointsPerGame": 2.36}
            ],
        },
        "squad": {
            "squad": [
                {
                    "title": "defenders",
                    "members": [
                        {"id": 1002, "name": "Strahinja Pavlovic", "positionIdsDesc": "CB,LCB", "height": 194, "transferValue": 25000000, "injured": False},
                        {"id": 1003, "name": "Matteo Gabbia", "positionIdsDesc": "CB", "height": 185, "transferValue": 18000000, "injured": True, "injury": {"id": 1, "expectedReturn": "Late December 2026"}},
                        {"id": 1004, "name": "Fikayo Tomori", "positionIdsDesc": "CB,RCB", "height": 185, "transferValue": 28000000, "injured": False},
                        {"id": 1012, "name": "Koni De Winter", "positionIdsDesc": "CB,RB", "height": 191, "transferValue": 20000000, "injured": False},
                    ],
                },
                {
                    "title": "midfielders",
                    "members": [
                        {"id": 1006, "name": "Adrien Rabiot", "positionIdsDesc": "CM,LM", "height": 188, "transferValue": 30000000, "injured": True, "injury": {"id": 2, "expectedReturn": "Mid December 2026"}},
                        {"id": 1007, "name": "Youssouf Fofana", "positionIdsDesc": "CM,CDM", "height": 185, "transferValue": 30000000, "injured": False},
                        {"id": 1013, "name": "Samuele Ricci", "positionIdsDesc": "CDM,CM", "height": 181, "transferValue": 26000000, "injured": False},
                        {"id": 1014, "name": "Luka Modric", "positionIdsDesc": "CM,CAM", "height": 172, "transferValue": 6000000, "injured": False},
                    ],
                },
            ]
        },
    }

    t0 = datetime(2026, 11, 1, 19, 45)
    with DuckDBClient(db_path) as db:
        with db.transaction() as tx:
            parse_and_store_team_environment(tx, team_raw, team_id_override=our_tid)
            for idx in range(6):
                ko = (t0 + timedelta(days=7 * idx)).isoformat() + "Z"
                inj_pid = 1006 if idx == 5 else None
                mj = _build_3421_match_json(
                    mid=7000 + idx,
                    ko_iso=ko,
                    our_tid=our_tid,
                    opp_tid=8600 + idx,
                    is_home=(idx % 2 == 0),
                    starters_spec=starters_3421,
                    subs_spec=subs_pool,
                    injured_sub_pid=inj_pid,
                )
                parse_and_store_match(tx, mj, our_tid, write_primary_table=True, write_shots=True)
            StorageFacade(tx).matches.upsert_upcoming_fixture(
                {
                    "team_id": our_tid,
                    "next_match_id": 990001,
                    "next_opponent_id": upcoming_opp_id,
                    "next_opponent_name": upcoming_opp_name,
                    "next_competition": "Europa League",
                    "next_kickoff_utc": datetime(2026, 12, 10, 20, 0),
                    "next_is_home": True,
                    "opp_last_kickoff_utc": datetime(2026, 12, 6, 15, 0),
                    "updated_utc": datetime(2026, 12, 9, 12, 0),
                }
            )


def test_v5_availability_truth_decouples_injured_players_from_ml_and_lineup(tmp_path):
    """
    V5.0 Core Guarantee:
      1) FotMob squad injuries + lastLineupStats + injured_sub_out populate `fact_squad_availability`.
      2) Engine 2.5 marks injured players UNAVAILABLE_OUT (readiness=0.0, NEVER GREEN_READY / 正常90m).
      3) Engine 3.5 Hungarian 2D slot projector excludes ALL injured players, picks 11 unique healthy starters (1 GK),
         lists missing first-choice starters, and computes counterfactual personnel replacement impact.
      4) Historical causal query (`before_utc` set, `include_live_squad=False`) does NOT leak future live injuries!
    """
    from src.common.config import load_team_config

    db_path = tmp_path / "ac_milan_v5.duckdb"
    _seed_v5_team_db(db_path)

    cfg = load_team_config("ac_milan")

    with DuckDBClient(db_path) as db:
        store = StorageFacade(db.conn)
        # 1) Live availability truth captures both Rabiot (multi-source) and Gabbia (squad injury)
        avail_live = store.players.get_effective_availability(
            8564, include_live_squad=True, ref_utc=datetime(2026, 12, 10, 12, 0)
        )
        assert 1006 in avail_live and avail_live[1006]["is_hard_excluded"] is True
        assert 1003 in avail_live and avail_live[1003]["is_hard_excluded"] is True
        assert "fotmob_squad" in avail_live[1006]["sources"]
        assert "match_injured_sub_out" in avail_live[1006]["sources"]

        # 2) Strict historical causal replay BEFORE match 7005 does NOT leak live December injuries!
        avail_hist = store.players.get_effective_availability(
            8564, before_utc=datetime(2026, 11, 20, 0, 0), include_live_squad=False
        )
        assert 1006 not in avail_hist and 1003 not in avail_hist

        # 3) Run Preview Snapshot through QuantEngineFacade
        facade = QuantEngineFacade(db.conn, cfg, use_cache=False)
        snap = facade.run_preview_snapshot(
            opponent_id=8472,
            opponent_name="Sunderland",
            is_home=True,
            competition_name="Europa League",
            target_kickoff_utc=datetime(2026, 12, 10, 20, 0),
        )

        # Verify Engine 2.5 decoupled Rabiot & Gabbia cleanly
        ml_players = {int(p["player_id"]): p for p in (snap.engine2_ml.get("players") or [])}
        for inj_pid in (1003, 1006):
            assert inj_pid in ml_players
            assert ml_players[inj_pid]["risk_tier"] == "UNAVAILABLE_OUT"
            assert ml_players[inj_pid]["readiness_score"] == 0.0
            assert ml_players[inj_pid]["is_available_for_selection"] is False
            assert ml_players[inj_pid]["recommended_minutes_cap"] != "正常90m"

        # Verify Engine 3.5 Hungarian 2D Slot Lineup Projector
        proj = snap.engine3_tactical.get("projected_lineup") or {}
        assert proj.get("available") is True
        xi = proj.get("projected_xi") or []
        assert len(xi) == 11
        xi_pids = [int(x["player_id"]) for x in xi]
        assert len(set(xi_pids)) == 11
        assert 1006 not in xi_pids  # Adrien Rabiot EXCLUDED!
        assert 1003 not in xi_pids  # Matteo Gabbia EXCLUDED!
        assert sum(1 for x in xi if x["expected_role"] == "GK") == 1
        assert str(proj.get("slot_learning_source") or "").startswith("empirical_2d_coords")

        missing_names = {m["missing_player_name"] for m in (proj.get("missing_first_choice_starters") or [])}
        assert "Adrien Rabiot" in missing_names
        assert "Matteo Gabbia" in missing_names
        pi = proj.get("personnel_impact") or {}
        assert int(pi.get("missing_starter_count", 0)) >= 2
        assert float(pi.get("attack_delta", 0.0)) <= 0.0
        assert float(pi.get("defense_delta", 0.0)) >= 0.0

        # 4) Custom What-If resting Christian Pulisic swaps him out of XI
        snap_wi = facade.run_preview_snapshot(
            opponent_id=8472,
            opponent_name="Sunderland",
            is_home=True,
            competition_name="Europa League",
            target_kickoff_utc=datetime(2026, 12, 10, 20, 0),
            tactical_overrides=TacticalOverrides(rest_players=("Christian Pulisic",)),
        )
        wi_xi_pids = {int(x["player_id"]) for x in (snap_wi.engine3_tactical["projected_lineup"]["projected_xi"])}
        assert 1009 not in wi_xi_pids


def test_v5_live_strict_acceptance_blocks_missing_opponent_zero_false_greens(tmp_path, monkeypatch):
    """
    V5.0 Zero-False-Green Guarantee:
      When upcoming opponent (Sunderland 8472) has 0 local matches and network is disabled:
        - ExecutionMode.LIVE_STRICT MUST hard-FAIL Pillar 2 (`passed is False`)!
        - ExecutionMode.OFFLINE_DETERMINISTIC passes while STILL enforcing NO_INJURED_IN_PROJECTED_XI!
    """
    from src.common.config import load_team_config

    iso_data = tmp_path / "isolated_db"
    iso_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FOOTBALL_QUANT_DATA_DIR", str(iso_data))

    db_path = iso_data / "duckdb" / "teams" / "ac_milan.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _seed_v5_team_db(db_path, upcoming_opp_id=8472, upcoming_opp_name="Sunderland")

    cfg = load_team_config("ac_milan")

    # 1. LIVE_STRICT with missing Sunderland & allow_network=False MUST FAIL (NO FALSE GREEN!)
    res_strict, _ = evaluate_report_quality_pillar(
        cfg=cfg,
        db_path=db_path,
        execution_mode=ExecutionMode.LIVE_STRICT,
        allow_network=False,
    )
    assert res_strict.passed is False
    joined = " | ".join(res_strict.failures)
    assert "LIVE_STRICT data prerequisites unsatisfied" in joined
    assert "BIDIRECTIONAL_OPPONENT_DATA_COMPLETE" in joined
    # Even while opponent failed, injured-player gates STILL passed (0 injured in XI)!
    aud = res_strict.metrics.get("integrity_audit") or {}
    assert list(aud.get("injured_in_projected_xi") or []) == []
    assert list(aud.get("injured_marked_green") or []) == []

    # 2. OFFLINE_DETERMINISTIC succeeds cleanly while verifying 0 injured in XI & 11-slot integrity
    res_offline, _ = evaluate_report_quality_pillar(
        cfg=cfg,
        db_path=db_path,
        execution_mode=ExecutionMode.OFFLINE_DETERMINISTIC,
        allow_network=False,
    )
    assert res_offline.passed is True, f"Offline acceptance unexpected failure: {res_offline.failures}"
    assert list(res_offline.metrics["integrity_audit"]["injured_in_projected_xi"] or []) == []
    assert res_offline.metrics["integrity_audit"]["projected_xi_count"] == 11


def test_v5_zero_lockin_dynamic_entity_resolution_and_declarative_intent(tmp_path):
    """Dynamic league discovery works for ANY club/league without hardcoded team/league tables."""
    sunderland_raw = {
        "details": {"id": 8472, "name": "Sunderland", "primaryLeagueId": 47, "primaryLeagueName": "Premier League"}
    }
    lid, lname, lslug = resolve_league_from_team_raw(sunderland_raw)
    assert (lid, lname, lslug) == (47, "Premier League", "premier-league")

    # Arbitrary numeric league ID resolves dynamically without any catalog lookup
    assert resolve_league_identifier("10216", lake_db_path=tmp_path / "nonexistent.duckdb") == (10216, "league-10216")
    assert resolve_league_identifier(99999, lake_db_path=tmp_path / "nonexistent.duckdb") == (99999, "league-99999")

    # Lakehouse master dimension dynamic resolution for a custom unheard-of league
    lake_p = tmp_path / "lake_custom.duckdb"
    with DuckDBClient(lake_p) as ldb:
        ldb.conn.execute(
            "INSERT INTO dim_competitions_master (competition_id, competition_name) VALUES (777, 'J1 League')"
        )
    assert resolve_league_identifier("j1-league", lake_db_path=lake_p) == (777, "j1-league")


def test_v5_engine4_nested_cv_ablation_strategy_and_odds_non_leakage(tmp_path):
    """
    Verify Engine 4 V5.0 ML Rigor:
      - Evaluation protocol is strictly `strict_nested_purged_walk_forward`.
      - Market odds benchmark columns are NEVER included in any training feature tier.
      - Feature tier ablation & 3-way model strategy comparison execute cleanly out-of-sample.
    """
    from src.common.config import load_team_config
    from src.ingestion.sync_service import sync_league_season_to_lake
    from tests.test_engine4_calibration_and_lake import _seed_synthetic_serie_a_raw_archive

    # Strict non-leakage assertion on feature registry
    all_train_cols = set(get_feature_columns_for_tiers((1, 2, 3)))
    assert all_train_cols.isdisjoint(MARKET_BENCHMARK_COLUMNS)
    assert len(FEATURE_GROUPS) >= 10

    cfg = load_team_config("ac_milan")
    rs, _ = _seed_synthetic_serie_a_raw_archive(tmp_path / "raw", n_rounds=8)
    lake_path = tmp_path / "master" / "historical_lake.duckdb"
    sync_league_season_to_lake(
        cfg=cfg,
        league_id=55,
        league_slug="serie-a",
        competition_only=True,
        season_only=True,
        allow_network=False,
        lake_db_path=lake_path,
        corpus_db_path=tmp_path / "corpus" / "serie_a.duckdb",
        team_db_path=tmp_path / "teams" / "ac_milan.duckdb",
        raw_store=rs,
    )

    req = OptimizationRequest(
        request_id="v5_nested_cv_test",
        dataset_scope=DatasetScopeSpec(
            league_id=55,
            league_slug="serie-a",
            competition_only=True,
            season_only=True,
            min_valid_matches=10,
        ),
        target_engines=("engine1_prior", "engine3_tactical", "engine_simulation"),
        param_scope="league:serie_a",
        n_trials_per_stage=4,
        n_outer_folds=3,
        embargo_days=2,
        random_seed=42,
        bootstrap_samples=80,
    )
    with DuckDBClient(lake_path) as ldb:
        facade = QuantEngineFacade(
            ldb.conn,
            cfg,
            corpus_conn=ldb.conn,
            feature_cache=FeatureCacheStore(features_dir=tmp_path / "features"),
            params_dir=tmp_path / "params",
        )
        cal = facade.run_parameter_optimization(
            request=req,
            lake_conn=ldb.conn,
            training_cache=TrainingSetCacheStore(training_sets_dir=tmp_path / "tsets"),
        )
    assert cal["available"] is True
    ev = cal["evaluation"]
    assert ev["evaluation_protocol"] == "strict_nested_purged_walk_forward"
    assert ev["feature_ablation"]["available"] is True
    assert ev["strategy_comparison"]["available"] is True
    assert set(ev["strategy_comparison"]["strategies"].keys()) == {
        "S0_v32_static_venue",
        "S1_v5_dynamic_splits_rich_residual",
        "S2_v5_ewma_recency_weighted",
    }
    assert "full_fit_diagnostic" in ev["match_domain"]
    assert "nested_fold_diagnostics" in ev["match_domain"]


def test_v5_transfermarkt_injury_fusion_and_club_isolation(tmp_path):
    """Verify Transfermarkt fact_injuries_meta fuses active injuries by club_id without cross-club leakage."""
    db_path = tmp_path / "tm_iso.duckdb"
    _seed_v5_team_db(db_path)

    with DuckDBClient(db_path) as db:
        with db.transaction() as tx:
            tx.execute(
                """
                INSERT INTO fact_injuries_meta
                  (club_id, player_name_norm, muscle_injury_flag, impact_injury_flag, current_injury, updated_utc)
                VALUES
                  (5, 'christian pulisic', 1, 0, 'Hamstring injury', TIMESTAMP '2026-12-09 10:00:00'),
                  (999, 'rafael leao', 0, 1, 'Ankle sprain', TIMESTAMP '2026-12-09 10:00:00')
                """
            )
        st = StorageFacade(db.conn)
        avail = st.players.get_effective_availability(
            8564,
            include_live_squad=True,
            ref_utc=datetime(2026, 12, 10, 12, 0),
            tm_club_id=5,
        )
        # Pulisic (club_id=5) MUST be fused from Transfermarkt
        assert 1009 in avail and avail[1009]["is_hard_excluded"] is True
        assert "transfermarkt" in avail[1009]["sources"]
        # Leao row belongs to club_id=999 -> MUST NOT leak into Milan (tm_club_id=5)!
        assert 1010 not in avail


def test_v5_arbitrary_club_config_and_league_fail_fast(tmp_path, monkeypatch):
    """Verify arbitrary clubs resolve cleanly without config/<team>.json and unknown leagues fail fast."""
    from src.app.services.optimization_service import resolve_league_spec
    from src.common.config import load_team_config, resolve_or_build_team_config

    iso_data = tmp_path / "iso_clubs"
    iso_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FOOTBALL_QUANT_DATA_DIR", str(iso_data))

    # Seed Sunderland in master lakehouse dim_teams_master without any static config/sunderland.json
    lake_p = iso_data / "duckdb" / "master" / "historical_lake.duckdb"
    lake_p.parent.mkdir(parents=True, exist_ok=True)
    with DuckDBClient(lake_p) as ldb:
        with ldb.transaction() as tx:
            StorageFacade(tx).lake.upsert_teams(
                [
                    {
                        "team_id": 8472,
                        "team_name": "Sunderland",
                        "short_name": "Sunderland",
                        "slug": "sunderland",
                        "primary_league_id": 47,
                        "primary_league_slug": "premier-league",
                        "updated_utc": datetime(2026, 12, 9, 10, 0),
                        "stadium_name": "Stadium of Light",
                        "stadium_lat": 54.9144,
                        "stadium_lon": -1.3882,
                        "stadium_surface": "grass",
                        "stadium_capacity": 49000,
                        "country_code": "ENG",
                    }
                ]
            )

    sun_cfg = resolve_or_build_team_config(team_id=8472)
    assert sun_cfg["fotmob_team_id"] == 8472
    assert sun_cfg["team_key"] == "sunderland"
    assert sun_cfg["fotmob_league_id"] == 47
    assert sun_cfg["team_key"] != "ac_milan"

    # Unknown league slug must raise ValueError instead of silently falling back to Serie A
    ac_cfg = load_team_config("ac_milan")
    try:
        resolve_league_spec("totally-nonexistent-league-xyz", ac_cfg, lake_db_path=lake_p)
        assert False, "Expected ValueError for unknown league slug"
    except ValueError as exc:
        assert "Unknown league identifier" in str(exc)


def test_v5_post_match_review_no_causal_missing_starter_leak(tmp_path):
    """Verify reviewing a match where a player started and was injured during the match NEVER marks him missing pre-match."""
    from src.app.services.analysis_service import run_match_briefing
    from src.common.config import load_team_config

    db_path = tmp_path / "causal_rev.duckdb"
    _seed_v5_team_db(db_path)
    cfg = load_team_config("ac_milan")

    # Match 7005: Rabiot (1006) STARTED and was injured at 54'; later marked injured in live squad
    rev = run_match_briefing(
        cfg,
        mode="review",
        match_id=7005,
        db_path=db_path,
        out_dir=tmp_path / "out_rev",
        fmt="json",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
    )
    assert rev["available"] is True
    e3 = rev.get("engine3_tactical") or {}
    missing = ((e3.get("projected_lineup") or {}).get("missing_first_choice_starters") or [])
    missing_ids = {int(m.get("missing_player_id") or 0) for m in missing}
    # Rabiot started match 7005 -> MUST NOT leak from live Dec 10 squad into pre-match causal missing starters!
    assert 1006 not in missing_ids
    assert 1003 not in missing_ids


def test_v5_sub_swap_preserves_natural_striker_role(tmp_path):
    """Verify parser does NOT overwrite a striker sub's tactical_role when replacing a wingback."""
    db_path = tmp_path / "sub_swap.duckdb"
    starters_3421 = [
        (1001, "GK", 11, 0, 0.06, 0.50, 7.0),
        (1002, "CB1", 32, 1, 0.24, 0.22, 7.0),
        (1003, "CB2", 34, 1, 0.24, 0.50, 7.0),
        (1004, "CB3", 36, 1, 0.24, 0.78, 7.0),
        (1005, "LWB_Out", 38, 1, 0.45, 0.12, 7.0),
        (1006, "CM1", 64, 2, 0.46, 0.38, 7.0),
        (1007, "CM2", 66, 2, 0.46, 0.62, 7.0),
        (1008, "RWB", 37, 1, 0.45, 0.88, 7.0),
        (1009, "AM1", 88, 3, 0.68, 0.30, 7.0),
        (1010, "AM2", 82, 3, 0.68, 0.70, 7.0),
        (1011, "ST1", 115, 3, 0.86, 0.50, 7.0),
    ]
    # Striker sub (pos_id=115, usual_pos=3) comes on for LWB_Out (1005, pos_id=38, WB_FB)!
    subs_pool = [(1099, "Young Striker", 115, 3, 6.8)]
    mj = _build_3421_match_json(
        mid=8801,
        ko_iso="2026-11-20T19:45:00Z",
        our_tid=8564,
        opp_tid=8601,
        is_home=True,
        starters_spec=starters_3421,
        subs_spec=subs_pool,
        injured_sub_pid=1005,
    )
    with DuckDBClient(db_path) as db:
        with db.transaction() as tx:
            parse_and_store_match(tx, mj, 8564, write_primary_table=True, write_shots=False)
        df_p = StorageFacade(db.conn).players.get_match_players(8801, team_id=8564, only_played=True)
        row_sub = df_p[df_p["player_id"] == 1099].iloc[0]
        assert str(row_sub["tactical_role"]) == "ST"
        assert str(row_sub["position_line"]) == "FWD"


def test_v5_mundlak_ridge_recovers_negative_fatigue_slope_under_survivorship_bias():
    """Verify Mundlak within-player workload centering stops starter survivorship confounding from pinning w_atl to 0."""
    import numpy as np
    import pandas as pd
    from src.engine.ml_readiness.constants import (
        OUTFIELD_FEATURES,
        OUTFIELD_MONOTONE_CST,
        OUTFIELD_PRIOR_W,
    )
    from src.engine.ml_readiness.models import SignConstrainedHierarchicalRidge

    rng = np.random.default_rng(7)
    n_players = 24
    n_per = 12
    records = []
    atl_idx = OUTFIELD_FEATURES.index("atl_eq_scaled")

    for pid in range(1, n_players + 1):
        # Elite players play MORE (positive between-player confounding), yet suffer true within-player fatigue!
        player_skill = float(rng.normal(0.0, 0.8))
        base_atl = 0.6 + 0.55 * player_skill
        for _ in range(n_per):
            rec = {f: 0.0 for f in OUTFIELD_FEATURES}
            atl_val = max(0.0, float(base_atl + rng.normal(0.0, 0.45)))
            kal_val = float(0.2 * player_skill + rng.normal(0.0, 0.2))
            rec["atl_eq_scaled"] = atl_val
            rec["kalman_level"] = kal_val
            rec["player_id"] = pid
            rec["minutes_played"] = 90
            rec["y_ath"] = float(
                player_skill - 0.45 * (atl_val - base_atl) + 0.25 * kal_val + rng.normal(0.0, 0.12)
            )
            records.append(rec)

    df_fit = pd.DataFrame(records)
    model = SignConstrainedHierarchicalRidge(
        OUTFIELD_FEATURES,
        OUTFIELD_MONOTONE_CST,
        OUTFIELD_PRIOR_W,
        alpha=4.0,
    ).fit(df_fit, target_col="y_ath")
    w_atl = float(model.coef_[atl_idx])
    assert w_atl <= -0.15, f"Expected Mundlak Ridge to recover genuine negative fatigue slope, got {w_atl}"


def test_v5_compatibility_gate_catches_stage_modifier_bundle_and_bounds_l2():
    """Verify V5.0 Compatibility Gate flags removed bundle keys, stage changes, dropped modifiers, and narrowed param bounds as L2."""
    import copy
    from src.app.services.compatibility_service import (
        capture_current_contract_snapshot,
        run_compatibility_check,
    )
    from src.contracts.param_protocol import BreakingChangeLevel

    base = capture_current_contract_snapshot()
    cand = copy.deepcopy(base)
    cand["report_bundle_keys"] = [k for k in cand["report_bundle_keys"] if k != "engine1"]
    cand["engines"]["engine3_tactical"]["stage"] = "post_simulation"
    cand["engines"]["engine3_tactical"]["exported_modifiers"] = []
    first_eng = next(iter(cand["param_spaces"]))
    first_param = next(iter(cand["param_spaces"][first_eng]["params"]))
    cand["param_spaces"][first_eng]["params"][first_param]["low"] = (
        float(cand["param_spaces"][first_eng]["params"][first_param]["low"]) + 0.05
    )

    rep = run_compatibility_check(baseline_snapshot=base, candidate_snapshot=cand)
    assert rep.max_level == BreakingChangeLevel.L2_BREAKING
    assert rep.requires_user_confirmation is True
    codes = {i.code for i in rep.issues if i.level == BreakingChangeLevel.L2_BREAKING}
    assert "REPORT_BUNDLE_KEY_REMOVED" in codes
    assert "ENGINE_STAGE_CHANGED" in codes
    assert "ENGINE_MODIFIER_REMOVED" in codes
    assert "PARAM_BOUNDS_NARROWED" in codes

