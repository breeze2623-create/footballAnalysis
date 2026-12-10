from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from src.app.services.optimization_service import run_autonomous_optimization_workflow
from src.contracts.param_protocol import (
    DatasetScopeSpec,
    OptimizationRequest,
    ParamPack,
)
from src.engine.facade import QuantEngineFacade, get_param_registry, get_param_store
from src.ingestion.fotmob_parser import parse_and_store_match_for_lake
from src.ingestion.sync_service import rebuild_lake_from_raw, sync_league_season_to_lake
from src.storage.cache_store import FeatureCacheStore, TrainingSetCacheStore
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade


def _make_synthetic_lake_match(
    mid: int,
    hid: int,
    aid: int,
    hname: str,
    aname: str,
    ko_iso: str,
    h_xg: float,
    a_xg: float,
    h_goals: int,
    a_goals: int,
    h_coach_id: int,
    a_coach_id: int,
    h_form: str = "4-2-3-1",
    a_form: str = "3-5-2",
) -> dict:
    """Create rich FotMob-shaped match JSON for Master Historical Lake & Engine 4 testing."""
    def _team_side(tid: int, cid: int, cname: str, form: str, base_pid: int):
        starters = []
        roles = [
            (11, 0, "GK", 0.05, 0.50),
            (32, 1, "CB", 0.25, 0.30),
            (34, 1, "CB", 0.25, 0.70),
            (38, 1, "FB", 0.35, 0.12),
            (36, 1, "FB", 0.35, 0.88),
            (64, 2, "DM", 0.50, 0.40),
            (66, 2, "CM", 0.55, 0.65),
            (84, 2, "AM", 0.68, 0.50),
            (88, 3, "LW", 0.78, 0.18),
            (82, 3, "RW", 0.78, 0.82),
            (115, 3, "ST", 0.88, 0.50),
        ]
        for idx, (pos_id, u_pos, tag, px, py) in enumerate(roles):
            starters.append(
                {
                    "id": base_pid + idx,
                    "name": f"P_{tid}_{tag}_{idx}",
                    "age": 22 + (idx % 12),
                    "positionId": pos_id,
                    "usualPlayingPositionId": u_pos,
                    "horizontalLayout": {"x": px, "y": py},
                    "performance": {"substitutionEvents": []},
                }
            )
        return {
            "id": tid,
            "formation": form,
            "averageStarterAge": 26.5,
            "coach": {"id": cid, "name": cname},
            "starters": starters,
            "subs": [],
            "unavailable": [],
        }

    h_side = _team_side(hid, h_coach_id, f"Coach_{h_coach_id}", h_form, hid * 100)
    a_side = _team_side(aid, a_coach_id, f"Coach_{a_coach_id}", a_form, aid * 100)

    pstats = {}
    for side_tid, side_obj, goals_s in ((hid, h_side, h_goals), (aid, a_side, a_goals)):
        for idx, sp in enumerate(side_obj["starters"]):
            pid = sp["id"]
            is_gk = idx == 0
            pstats[str(pid)] = {
                "teamId": side_tid,
                "name": sp["name"],
                "isStarter": True,
                "stats": [
                    {
                        "stats": {
                            "Minutes played": {"stat": {"value": 90}},
                            "FotMob rating": {"stat": {"value": round(6.5 + 0.15 * (idx % 5) + 0.1 * goals_s, 2)}},
                            "Goals": {"stat": {"value": goals_s if idx == 10 else 0}},
                            "Expected goals (xG)": {"stat": {"value": round((h_xg if side_tid == hid else a_xg) * (0.4 if idx == 10 else 0.06), 2)}},
                            "Accurate passes": {"stat": {"value": 35 + idx * 2, "total": 42 + idx * 2}},
                            "Recoveries": {"stat": {"value": 5 + (idx % 4)}},
                            "Touches": {"stat": {"value": 50 + idx * 3}},
                            "Touches in opposition box": {"stat": {"value": 4 if idx >= 8 else 1}},
                            "Duels won": {"stat": {"value": 5 + (idx % 3)}},
                            "Duels lost": {"stat": {"value": 3 + (idx % 2)}},
                            "Dribbled past": {"stat": {"value": 1}},
                            "Dispossessed": {"stat": {"value": 1}},
                            "Fouls committed": {"stat": {"value": 1}},
                            "Saves": {"stat": {"value": 3 if is_gk else 0}},
                            "Goals prevented": {"stat": {"value": 0.18 if is_gk else 0.0}},
                        }
                    }
                ],
            }

    shots = [
        {"id": 1, "teamId": hid, "playerId": hid * 100 + 10, "playerName": f"P_{hid}_ST_10", "min": 22, "x": 92.0, "y": 34.0, "expectedGoals": round(h_xg * 0.55, 2), "expectedGoalsOnTarget": round(h_xg * 0.60, 2), "eventType": "Goal" if h_goals >= 1 else "Miss", "situation": "RegularPlay", "shotType": "RightFoot"},
        {"id": 2, "teamId": hid, "playerId": hid * 100 + 8, "playerName": f"P_{hid}_LW_8", "min": 63, "x": 88.0, "y": 20.0, "expectedGoals": round(h_xg * 0.45, 2), "expectedGoalsOnTarget": round(h_xg * 0.42, 2), "eventType": "Goal" if h_goals >= 2 else "AttemptSaved", "situation": "RegularPlay", "shotType": "RightFoot"},
        {"id": 3, "teamId": aid, "playerId": aid * 100 + 10, "playerName": f"P_{aid}_ST_10", "min": 41, "x": 91.0, "y": 40.0, "expectedGoals": round(a_xg, 2), "expectedGoalsOnTarget": round(a_xg * 0.95, 2), "eventType": "Goal" if a_goals >= 1 else "Miss", "situation": "RegularPlay", "shotType": "LeftFoot"},
    ]

    return {
        "general": {
            "matchId": mid,
            "leagueId": 55,
            "parentLeagueId": 55,
            "leagueName": "Serie A",
            "parentLeagueName": "Serie A",
            "parentLeagueSeason": "2025/2026",
            "matchTimeUTCDate": ko_iso,
            "homeTeam": {"id": hid, "name": hname},
            "awayTeam": {"id": aid, "name": aname},
        },
        "header": {
            "status": {"utcTime": ko_iso, "finished": True},
            "teams": [
                {"id": hid, "name": hname, "score": h_goals},
                {"id": aid, "name": aname, "score": a_goals},
            ],
        },
        "content": {
            "stats": {
                "Periods": {
                    "All": {
                        "stats": [
                            {
                                "stats": [
                                    {"key": "expected_goals", "stats": [h_xg, a_xg]},
                                    {"key": "expected_goals_non_penalty", "stats": [h_xg, a_xg]},
                                    {"key": "expected_goals_open_play", "stats": [round(h_xg * 0.8, 2), round(a_xg * 0.8, 2)]},
                                    {"key": "expected_goals_set_play", "stats": [round(h_xg * 0.2, 2), round(a_xg * 0.2, 2)]},
                                    {"key": "expected_goals_on_target", "stats": [round(h_xg * 1.05, 2), round(a_xg * 0.95, 2)]},
                                    {"key": "BallPoss", "stats": [54, 46]},
                                    {"key": "own_half_passes", "stats": [190, 175]},
                                    {"key": "opposition_half_passes", "stats": [240, 180]},
                                    {"key": "touches_opp_box", "stats": [24, 16]},
                                    {"key": "possession_won_final_3rd", "stats": [6, 4]},
                                    {"key": "tackles", "stats": [15, 14]},
                                    {"key": "interceptions", "stats": [9, 8]},
                                    {"key": "fouls", "stats": [11, 12]},
                                    {"key": "duel_won", "stats": [48, 45]},
                                ]
                            }
                        ]
                    }
                }
            },
            "shotmap": {"shots": shots},
            "lineup": {"homeTeam": h_side, "awayTeam": a_side},
            "playerStats": pstats,
            "attackingZones": {
                "home": {"total": {"left": 38, "center": 29, "right": 33}},
                "away": {"total": {"left": 31, "center": 32, "right": 37}},
            },
            "matchFacts": {"events": {"events": []}},
            "weather": {"temperature": 17.0, "relativeHumidity": 58.0, "precipitation": 0.0, "windSpeed": 8.0, "description": "Clear"},
        },
    }


def _seed_synthetic_serie_a_raw_archive(raw_root: Path, n_rounds: int = 8) -> tuple[RawStore, list[dict]]:
    """Seed a deterministic 6-team mini Serie A season in L1 RawStore (strong home advantage for clear signal)."""
    rs = RawStore(raw_root=raw_root, legacy_raw_dir=raw_root / "_none")
    teams = [
        (8564, "AC Milan", 9001, "4-2-3-1", 1.75),
        (8636, "Inter", 9002, "3-5-2", 1.85),
        (9885, "Juventus", 9003, "4-3-3", 1.55),
        (9875, "Napoli", 9004, "4-3-3", 1.65),
        (8686, "Roma", 9005, "3-4-2-1", 1.35),
        (10167, "Parma", 9006, "4-4-2", 1.05),
    ]
    rng = np.random.default_rng(42)
    fixtures_list = []
    mid = 880000
    base_dt = datetime(2025, 8, 24, 18, 45, 0)

    # Round-robin pairings across n_rounds
    pairings = []
    for r in range(n_rounds):
        rot = teams[1:]
        k = r % len(rot)
        order = [teams[0]] + rot[k:] + rot[:k]
        for idx in range(len(teams) // 2):
            t1, t2 = order[idx], order[-(idx + 1)]
            if r % 2 == 1:
                t1, t2 = t2, t1
            pairings.append((r, t1, t2))

    for r_idx, ht, at in pairings:
        mid += 1
        ko = base_dt + timedelta(days=r_idx * 7 + (mid % 2))
        ko_iso = ko.strftime("%Y-%m-%dT%H:%M:%SZ")
        h_xg = round(float(max(0.35, ht[4] + 0.28 + rng.normal(0, 0.25))), 2)
        a_xg = round(float(max(0.25, at[4] - 0.22 + rng.normal(0, 0.22))), 2)
        h_g = int(rng.poisson(max(0.2, h_xg)))
        a_g = int(rng.poisson(max(0.2, a_xg)))
        m_json = _make_synthetic_lake_match(
            mid=mid,
            hid=ht[0],
            aid=at[0],
            hname=ht[1],
            aname=at[1],
            ko_iso=ko_iso,
            h_xg=h_xg,
            a_xg=a_xg,
            h_goals=h_g,
            a_goals=a_g,
            h_coach_id=ht[2],
            a_coach_id=at[2],
            h_form=ht[3],
            a_form=at[3],
        )
        rs.save_match(mid, m_json)
        fixtures_list.append(
            {
                "id": mid,
                "home": {"id": ht[0], "name": ht[1]},
                "away": {"id": at[0], "name": at[1]},
                "tournament": {"id": 55, "parentLeagueId": 55, "name": "Serie A"},
                "status": {"finished": True, "cancelled": False, "utcTime": ko_iso},
            }
        )

    # Add upcoming Milan fixture for preview acceptance tests
    next_fx = {
        "id": 889999,
        "home": {"id": 8564, "name": "AC Milan"},
        "away": {"id": 10167, "name": "Parma"},
        "tournament": {"id": 55, "parentLeagueId": 55, "name": "Serie A"},
        "status": {"finished": False, "cancelled": False, "utcTime": (base_dt + timedelta(days=n_rounds * 7 + 5)).strftime("%Y-%m-%dT%H:%M:%SZ")},
    }
    rs.save_team(
        8564,
        {
            "details": {"id": 8564, "name": "AC Milan"},
            "fixtures": {"allFixtures": {"fixtures": [f for f in fixtures_list if 8564 in (f["home"]["id"], f["away"]["id"])] + [next_fx]}},
        },
    )
    rs.save_league(
        55,
        {
            "table": [
                {
                    "data": {
                        "leagueId": 55,
                        "leagueName": "Serie A",
                        "table": {
                            "all": [
                                {"id": t[0], "name": t[1], "shortName": t[1], "idx": i + 1, "played": n_rounds, "wins": 5 - i // 2, "draws": 2, "losses": 1 + i // 2, "pts": 20 - i * 2, "goalConDiff": 8 - i * 2, "xg": round(t[4] * n_rounds, 1), "xgConceded": round(1.2 * n_rounds, 1)}
                                for i, t in enumerate(teams)
                            ],
                            "xg": [
                                {"id": t[0], "name": t[1], "played": n_rounds, "xg": round(t[4] * n_rounds, 1), "xgConceded": round(1.2 * n_rounds, 1)}
                                for t in teams
                            ],
                        },
                    }
                }
            ],
            "matches": {"allMatches": fixtures_list},
        },
    )
    return rs, fixtures_list


def test_master_lake_reusable_entities_and_offline_rebuild(tmp_path, ac_milan_cfg):
    """Master Historical Lakehouse must persist players/coaches/tenures/standings_history and reuse without re-fetching."""
    rs, _ = _seed_synthetic_serie_a_raw_archive(tmp_path / "raw", n_rounds=6)
    lake_path = tmp_path / "master" / "historical_lake.duckdb"
    corpus_path = tmp_path / "corpus" / "serie_a.duckdb"
    team_path = tmp_path / "teams" / "ac_milan.duckdb"

    # First sync: hydrates from L1 raw with zero network
    s1 = sync_league_season_to_lake(
        ac_milan_cfg,
        league_id=55,
        league_slug="serie-a",
        competition_only=True,
        season_only=True,
        allow_network=False,
        lake_db_path=lake_path,
        corpus_db_path=corpus_path,
        team_db_path=team_path,
        raw_store=rs,
    )
    assert s1["hydrated_from_raw"] == 18
    assert s1["reused_from_lake"] == 0
    assert s1["lake_summary"]["unique_matches"] == 18
    assert s1["lake_summary"]["players_master"] >= 60
    assert s1["lake_summary"]["coaches_master"] == 6
    assert s1["lake_summary"]["coach_tenures"] == 6
    assert s1["lake_summary"]["standings_history_rows"] >= 6

    # Second sync: 100% Read-Through reuse directly from historical_lake.duckdb!
    s2 = sync_league_season_to_lake(
        ac_milan_cfg,
        league_id=55,
        league_slug="serie-a",
        competition_only=True,
        season_only=True,
        allow_network=False,
        lake_db_path=lake_path,
        corpus_db_path=corpus_path,
        team_db_path=team_path,
        raw_store=rs,
    )
    assert s2["reused_from_lake"] == 18
    assert s2["hydrated_from_raw"] == 0
    assert s2["fetched_new_network"] == 0

    # Rebuild offline into a fresh lake file
    rebuilt = rebuild_lake_from_raw(cfg=ac_milan_cfg, lake_db_path=tmp_path / "master" / "rebuilt.duckdb", raw_store=rs)
    assert rebuilt["unique_matches_stored"] == 18
    assert rebuilt["summary"]["coaches_master"] == 6


def test_four_tier_param_store_inheritance_and_rollback(tmp_path):
    """ParamStore must enforce Code Default -> Global -> League -> Team inheritance and clean rollback."""
    pdir = tmp_path / "params"
    store = get_param_store(params_dir=pdir)
    reg = get_param_registry()

    # Global pack
    sp_sim = reg.get("engine_simulation")
    g_pack = ParamPack(
        engine_id="engine_simulation",
        scope="global",
        version="1.0.0",
        schema_version=sp_sim.schema_version,
        values={**sp_sim.defaults(), "dixon_coles_rho": -0.09},
        created_utc="2026-12-09T00:00:00Z",
    )
    store.save_and_activate_pack(g_pack, activate=True)

    # League pack overrides global for serie_a ONLY
    l_pack = ParamPack(
        engine_id="engine_simulation",
        scope="league:serie_a",
        version="1.0.0",
        schema_version=sp_sim.schema_version,
        values={**sp_sim.defaults(), "dixon_coles_rho": -0.12, "venue_att_shift": 0.14},
        created_utc="2026-12-09T00:00:00Z",
    )
    store.save_and_activate_pack(l_pack, activate=True)

    sa_bundle = store.resolve(league_slug="serie-a")
    pl_bundle = store.resolve(league_slug="premier-league")
    assert sa_bundle.for_engine("engine_simulation")["dixon_coles_rho"] == -0.12
    assert sa_bundle.for_engine("engine_simulation")["venue_att_shift"] == 0.14
    assert pl_bundle.for_engine("engine_simulation")["dixon_coles_rho"] == -0.09
    assert pl_bundle.for_engine("engine_simulation")["venue_att_shift"] == 0.08

    # Rollback league pack -> smoothly falls back to global
    store.rollback(scope="league:serie_a", engine_id="engine_simulation")
    sa_after = store.resolve(league_slug="serie-a")
    assert sa_after.for_engine("engine_simulation")["dixon_coles_rho"] == -0.09


def test_engine4_optuna_determinism_resumability_and_no_pr_diagnosis(tmp_path, ac_milan_cfg):
    """
    Engine 4 Optuna calibration must be:
      1) Deterministic across identical seeds
      2) Resumable via persistent SQLite RDBStorage (0 new trials when study already reached n_trials)
      3) Reusing L3 Gold Parquet training sets
      4) Respecting Decision #2 (when non-significant, NO PR created, diagnostic Markdown/JSON emitted)
    """
    rs, _ = _seed_synthetic_serie_a_raw_archive(tmp_path / "raw", n_rounds=8)
    lake_path = tmp_path / "master" / "historical_lake.duckdb"
    corpus_path = tmp_path / "corpus" / "serie_a.duckdb"
    team_path = tmp_path / "teams" / "ac_milan.duckdb"
    sync_league_season_to_lake(
        ac_milan_cfg,
        league_id=55,
        league_slug="serie-a",
        competition_only=True,
        season_only=True,
        allow_network=False,
        lake_db_path=lake_path,
        corpus_db_path=corpus_path,
        team_db_path=team_path,
        raw_store=rs,
    )

    optuna_db = tmp_path / "optuna_studies.db"
    t_cache = TrainingSetCacheStore(training_sets_dir=tmp_path / "training_sets")
    f_cache = FeatureCacheStore(features_dir=tmp_path / "features")
    pdir = tmp_path / "params"

    req = OptimizationRequest(
        request_id="test_det_1",
        dataset_scope=DatasetScopeSpec(league_id=55, league_slug="serie-a", competition_only=True, season_only=True, min_valid_matches=10),
        target_engines=("engine1_prior", "engine2_schedule_mod", "engine2_ml_readiness", "engine3_tactical", "engine_simulation"),
        param_scope="league:serie_a",
        n_trials_per_stage=8,
        n_outer_folds=3,
        embargo_days=2,
        random_seed=42,
        bootstrap_samples=100,
        study_storage_url=f"sqlite:///{optuna_db}",
    )

    with DuckDBClient(lake_path) as ldb:
        facade = QuantEngineFacade(ldb.conn, ac_milan_cfg, corpus_conn=ldb.conn, feature_cache=f_cache, params_dir=pdir)
        r1 = facade.run_parameter_optimization(req, lake_conn=ldb.conn, training_cache=t_cache)
        assert r1["available"] is True
        assert r1["dataset_meta"]["match_panel"]["cache_hit"] is False
        assert r1["evaluation"]["player_domain"]["physiological_monotone_ok"] is True

        # Second run with SAME storage & seed -> hits L3 TrainingSetCache AND resumes existing Optuna trials (0 newly executed!)
        r2 = facade.run_parameter_optimization(req, lake_conn=ldb.conn, training_cache=t_cache)
        assert r2["dataset_meta"]["match_panel"]["cache_hit"] is True
        assert r2["candidate_params"] == r1["candidate_params"]
        for st_meta in r2["stage_reports"].values():
            assert st_meta["newly_executed_trials"] == 0

    # End-to-end workflow with high improvement bar -> triggers Decision #2 (NO PR, diagnostic report saved)
    wf = run_autonomous_optimization_workflow(
        cfg=ac_milan_cfg,
        league="serie-a",
        competition_only=True,
        season_only=True,
        target_engines=["all"],
        n_trials=6,
        n_outer_folds=3,
        allow_network=False,
        create_pr=True,
        dry_run=True,
        lake_db_path=lake_path,
        team_db_path=team_path,
        corpus_db_path=corpus_path,
        params_dir=pdir,
        out_dir=tmp_path / "outputs",
        persistent_optuna=False,
        min_rps_improvement=0.50,  # impossible bar -> forces NO_PR path
        min_ml_mae_improvement=0.50,
        raw_store=rs,
    )
    assert wf["decision"] == "NO_PR_NO_SIGNIFICANT_IMPROVEMENT"
    assert wf["pr_delivery"]["pr_created"] is False
    assert wf["acceptance"]["overall_passed"] is True
    assert Path(wf["report_md_path"]).exists()
    assert Path(wf["report_json_path"]).exists()
