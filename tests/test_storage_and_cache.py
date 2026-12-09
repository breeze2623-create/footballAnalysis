from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import load_team_config, merge_team_config
from src.common.paths import (
    get_corpus_db_path,
    get_database_root,
    get_features_dir,
    get_models_dir,
    get_reference_dir,
    get_team_db_path,
)
from src.storage.cache_store import CacheManager, FeatureCacheStore, ModelCacheStore
from src.storage.duckdb_client import DuckDBClient, compute_db_fingerprint, upsert_row
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade


def test_categorized_database_root_and_external_mount(tmp_path, monkeypatch):
    """FOOTBALL_QUANT_DATA_DIR must cleanly redirect L1-L4 storage while retaining L0 reference fallback."""
    ext_db = tmp_path / "nas_database"
    monkeypatch.setenv("FOOTBALL_QUANT_DATA_DIR", str(ext_db))

    assert get_database_root() == ext_db.resolve()
    assert get_team_db_path("ac_milan", for_write=True) == ext_db.resolve() / "duckdb" / "teams" / "ac_milan.duckdb"
    assert get_team_db_path("inter", for_write=True) == ext_db.resolve() / "duckdb" / "teams" / "inter.duckdb"
    assert get_corpus_db_path("serie-a", for_write=True) == ext_db.resolve() / "duckdb" / "corpus" / "serie_a.duckdb"
    assert get_features_dir() == ext_db.resolve() / "features" / "causal_panels"
    assert get_models_dir() == ext_db.resolve() / "models" / "engine2_ml"

    # L0 reference falls back cleanly to repo database/reference when external disk has no reference/
    ref_dir = get_reference_dir()
    assert (ref_dir / "stadiums.json").exists()
    assert (ref_dir / "league_priors.json").exists()


def test_reference_config_merging_and_multi_team_zero_duplication():
    """Lightweight team configs inherit shared stadiums & league priors without copy-pasting 25 stadiums."""
    milan_cfg = load_team_config("ac_milan")
    assert "Roma" in milan_cfg["stadium_coords"]
    assert "Napoli" in milan_cfg["stadium_coords"]
    assert milan_cfg["bayesian_k"] == 5

    # Second team config needs zero stadium_coords or priors boilerplate
    minimal_inter = {
        "team_key": "inter",
        "team_name": "Inter",
        "fotmob_team_id": 8636,
        "fotmob_team_slug": "inter",
        "fotmob_league_id": 55,
        "fotmob_league_slug": "serie-a",
        "home_stadium": {"name": "San Siro", "lat": 45.4781, "lon": 9.1240},
        "stadium_coords": {"Custom Rival": [44.0, 11.0]},
    }
    merged = merge_team_config(minimal_inter)
    assert merged["league_prior_npxg"] == 1.32
    assert merged["stadium_coords"]["Juventus"] == [45.1096, 7.6413]
    assert merged["stadium_coords"]["Custom Rival"] == [44.0, 11.0]


def test_duckdb_transaction_rollback_and_multi_team_match_pk(tmp_path):
    """DuckDBClient must roll back failed transactions cleanly and allow two teams to store the same match_id."""
    db_path = tmp_path / "shared.duckdb"
    base_dt = datetime(2026, 11, 10, 19, 45, 0)

    with DuckDBClient(db_path) as db:
        with db.transaction() as conn:
            for tid, opp_id, opp_name, is_home in ((8564, 8636, "Inter", True), (8636, 8564, "AC Milan", False)):
                upsert_row(conn, "fact_matches_all_comps", {
                    "match_id": 555001, "team_id": tid, "opponent_id": opp_id, "opponent_name": opp_name,
                    "competition": "Serie A", "kickoff_utc": base_dt, "is_home": is_home,
                    "goals_for": 2 if is_home else 1, "goals_against": 1 if is_home else 2,
                    "xg_for": 1.6, "xg_against": 1.1, "npxg_for": 1.6, "npxg_against": 1.1,
                    "open_play_xg_for": 1.2, "open_play_xg_against": 0.9,
                    "set_play_xg_for": 0.4, "set_play_xg_against": 0.2,
                    "xgot_for": 1.8, "xgot_against": 1.0, "possession_pct": 52.0,
                    "own_half_passes_for": 180, "opp_half_passes_for": 210,
                    "own_half_passes_against": 170, "opp_half_passes_against": 190,
                    "box_touches_for": 24, "box_touches_against": 18,
                    "poss_won_final3rd_for": 6, "def_actions_for": 22, "def_actions_against": 20,
                    "total_duels_density": 150, "is_extra_time": False,
                    "red_card_mins_for": 0, "red_card_mins_against": 0,
                    "close_game_mins": 90, "total_mins": 90, "imputed_flag": 0,
                })

        # Verify multi-team derby does NOT clobber the other side
        store = StorageFacade(db.conn)
        assert len(store.matches.get_team_matches(8564)) == 1
        assert len(store.matches.get_team_matches(8636)) == 1

        # Verify rollback on mid-transaction error
        with pytest.raises(RuntimeError):
            with db.transaction() as conn:
                upsert_row(conn, "dim_opponent_baselines", {
                    "team_id": 999, "team_name": "Ghost", "league_id": 55, "matches_played": 1,
                    "season_xg_for": 1.0, "season_xg_against": 1.0,
                    "smoothed_xg_for_pm": 1.0, "smoothed_xg_against_pm": 1.0,
                    "updated_utc": base_dt,
                })
                raise RuntimeError("force rollback")
        assert store.baselines.count() == 0


def test_raw_store_categorization_and_legacy_fallback(tmp_path):
    """RawStore must save into categorized fotmob/transfermarkt folders and fall back to legacy data/raw/."""
    new_raw = tmp_path / "database" / "raw"
    legacy_raw = tmp_path / "data" / "raw"
    legacy_raw.mkdir(parents=True)

    # Put a legacy match only in old data/raw/
    (legacy_raw / "match_111.json").write_text(json.dumps({"general": {"matchId": 111}}), encoding="utf-8")

    rs = RawStore(raw_root=new_raw, legacy_raw_dir=legacy_raw)
    rs.save_match(222, {"general": {"matchId": 222}})
    rs.save_league(55, {"table": []})
    rs.save_team(8564, {"fixtures": {}})
    rs.save_tm_injuries(5, [{"player_name_norm": "testplayer", "current_injury": "Calf"}])

    assert (new_raw / "fotmob" / "matches" / "match_222.json").exists()
    assert (new_raw / "fotmob" / "leagues" / "league_55.json").exists()
    assert (new_raw / "fotmob" / "teams" / "team_8564.json").exists()
    assert (new_raw / "transfermarkt" / "injuries" / "club_5_latest.json").exists()

    # Fallback read from legacy + deduplicated listing
    assert rs.load_match(111)["general"]["matchId"] == 111
    assert rs.load_match(222)["general"]["matchId"] == 222
    assert len(rs.list_match_files()) == 2
    assert rs.load_latest_tm_injuries(5)[0]["player_name_norm"] == "testplayer"


def test_parquet_feature_cache_fingerprint_invalidation_and_safe_clear(tmp_path, seeded_db):
    """Parquet FeatureCache & ModelCache must round-trip accurately, invalidate on stat edits, and protect DB on clear."""
    features_dir = tmp_path / "database" / "features" / "causal_panels"
    models_dir = tmp_path / "database" / "models" / "engine2_ml"
    f_cache = FeatureCacheStore(features_dir=features_dir)
    m_cache = ModelCacheStore(models_dir=models_dir)

    with DuckDBClient(seeded_db) as db:
        fp1 = compute_db_fingerprint(db.conn)
        cut_early = datetime(2026, 11, 15, 0, 0, 0)
        fp_early_1 = compute_db_fingerprint(db.conn, cutoff_utc=cut_early)

        # Mutate a match strictly AFTER cut_early (match 9005 is Nov 19)
        db.conn.execute("UPDATE fact_player_match SET duels_won = 0 WHERE match_id = 9005 AND player_id = 4")
        fp2 = compute_db_fingerprint(db.conn)
        fp_early_2 = compute_db_fingerprint(db.conn, cutoff_utc=cut_early)

        # Full fingerprint MUST change on in-place stat mutation, while causal pre-cutoff fingerprint MUST NOT!
        assert fp1 != fp2
        assert fp_early_1 == fp_early_2

    # Round-trip Parquet + Kalman state serialization
    ko = datetime(2026, 11, 10, 19, 45, 0)
    panel = pd.DataFrame([
        {"match_id": 1, "player_id": 10, "kickoff_utc": ko, "rest_hours": None, "y_ath": 0.42},
        {"match_id": 2, "player_id": 10, "kickoff_utc": ko + timedelta(days=4), "rest_hours": 96.0, "y_ath": -0.15},
    ])
    pstate = {
        10: {
            "player_id": 10,
            "last_ko": ko + timedelta(days=4),
            "k_x": np.array([0.12, -0.04], dtype=float),
            "k_P": np.array([[0.35, 0.01], [0.01, 0.04]], dtype=float),
            "load_hist": [{"ko_dt": ko, "eq_load": 92.5, "raw_mins": 90, "is_home": True, "opp_name": "Roma", "is_starter": True}],
        }
    }
    f_cache.save_causal_panel("team_8564", fp1, panel, pstate, df_unavail=pd.DataFrame())
    loaded = f_cache.load_causal_panel("team_8564", fp1)
    assert loaded is not None
    df_out, st_out, _ = loaded
    assert len(df_out) == 2
    assert abs(float(df_out.iloc[1]["y_ath"]) - (-0.15)) < 1e-12
    assert np.allclose(st_out[10]["k_x"], pstate[10]["k_x"], atol=1e-12)
    assert np.allclose(st_out[10]["k_P"], pstate[10]["k_P"], atol=1e-12)
    assert st_out[10]["last_ko"] == pstate[10]["last_ko"]
    # Different fingerprint must MISS cache
    assert f_cache.load_causal_panel("team_8564", fp2) is None

    # Model cache round-trip + CacheManager clear leaves DB untouched
    m_cache.save_backtest("team_8564", fp1, {"available": True, "champion": "M1_Hierarchical_Ridge", "conformal_q80_sigma": 0.65})
    assert m_cache.load_backtest("team_8564", fp1)["champion"] == "M1_Hierarchical_Ridge"

    cm = CacheManager(features_dir=features_dir, models_dir=models_dir)
    st_before = cm.status()
    assert st_before["feature_cache_files"] >= 2
    assert st_before["model_cache_files"] == 1
    cleared = cm.clear()
    assert cleared["features_removed"] >= 2 and cleared["models_removed"] == 1
    assert cm.status()["feature_cache_files"] == 0
    assert Path(seeded_db).exists()
