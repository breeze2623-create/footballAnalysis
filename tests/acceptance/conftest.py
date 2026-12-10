from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from src.common.config import load_team_config
from src.ingestion.sync_service import sync_league_season_to_lake
from tests.test_engine4_calibration_and_lake import _seed_synthetic_serie_a_raw_archive


@pytest.fixture(scope="module")
def acceptance_env(tmp_path_factory) -> Dict[str, Any]:
    """
    Deterministic, self-contained Serie A Master Historical Lake + Team DB fixture shared across
    independent four-pillar acceptance tests (zero network dependency for fast CI gating).
    """
    root: Path = tmp_path_factory.mktemp("v4_acceptance")
    cfg = load_team_config("ac_milan")
    rs, fixtures = _seed_synthetic_serie_a_raw_archive(root / "raw", n_rounds=8)
    lake_path = root / "master" / "historical_lake.duckdb"
    corpus_path = root / "corpus" / "serie_a.duckdb"
    team_path = root / "teams" / "ac_milan.duckdb"
    sync_summary = sync_league_season_to_lake(
        cfg=cfg,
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
    candidate_overrides = {
        "engine_simulation": {
            "dixon_coles_rho": -0.08,
            "venue_att_shift": 0.11,
            "venue_def_shift": 0.09,
        },
        "engine3_tactical": {
            "eb_k_shrink": 10.0,
        },
    }
    return {
        "root": root,
        "cfg": cfg,
        "lake_path": lake_path,
        "corpus_path": corpus_path,
        "team_path": team_path,
        "raw_store": rs,
        "fixtures": fixtures,
        "sync_summary": sync_summary,
        "candidate_overrides": candidate_overrides,
    }
