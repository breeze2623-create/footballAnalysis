from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional


def _slug_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(name or "").strip().lower()).strip("_")
    return cleaned or "default"


def get_project_root() -> Path:
    """Resolve repository root reliably regardless of caller working directory or IDE."""
    env_root = os.environ.get("FOOTBALL_QUANT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # src/common/paths.py -> parents[2] is repository root
    return Path(__file__).resolve().parents[2]


def get_config_dir() -> Path:
    return get_project_root() / "config"


def get_config_path(team_key: str) -> Path:
    return get_config_dir() / f"{team_key}.json"


# ---------------------------------------------------------------------------
# Reusable Categorized Database Directory (L0 Reference / L1 Raw / L2 DuckDB / L3 Features / L4 Models)
# ---------------------------------------------------------------------------

def get_database_root() -> Path:
    """Resolve independent reusable database folder (default: <root>/database; override: FOOTBALL_QUANT_DATA_DIR)."""
    env_data = os.environ.get("FOOTBALL_QUANT_DATA_DIR")
    if env_data:
        root = Path(env_data).expanduser().resolve()
    else:
        root = get_project_root() / "database"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_legacy_data_dir() -> Path:
    return get_project_root() / "data"


def get_data_dir() -> Path:
    """Backwards-compatible alias pointing to the unified database root."""
    return get_database_root()


def get_reference_dir() -> Path:
    """L0 static reference master data (stadiums, league priors). Falls back to repo database/reference when external DATA_DIR lacks it."""
    db_ref = get_database_root() / "reference"
    if db_ref.exists() and any(db_ref.glob("*.json")):
        return db_ref
    repo_ref = get_project_root() / "database" / "reference"
    if repo_ref.exists():
        return repo_ref
    db_ref.mkdir(parents=True, exist_ok=True)
    return db_ref


def get_raw_root() -> Path:
    """L1 Bronze immutable raw scrape archive root."""
    raw = get_database_root() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    return raw


def get_raw_dir() -> Path:
    """Backwards-compatible alias for raw archive root."""
    return get_raw_root()


def get_fotmob_raw_dir(entity: Optional[str] = None) -> Path:
    base = get_raw_root() / "fotmob"
    target = base / entity if entity else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_tm_raw_dir() -> Path:
    target = get_raw_root() / "transfermarkt" / "injuries"
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_duckdb_dir() -> Path:
    d = get_database_root() / "duckdb"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_teams_db_dir() -> Path:
    d = get_duckdb_dir() / "teams"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_corpus_db_dir() -> Path:
    d = get_duckdb_dir() / "corpus"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_opponents_db_dir() -> Path:
    """Dedicated reusable DuckDB store for opponent recent matches (supports cross-league opponents)."""
    d = get_duckdb_dir() / "opponents"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_opponent_db_path(opponent_id: int) -> Path:
    return get_opponents_db_dir() / f"opp_{int(opponent_id)}.duckdb"


def get_team_db_path(team_key: str = "ac_milan", *, for_write: bool = False) -> Path:
    """
    Resolve per-team DuckDB under database/duckdb/teams/<team_key>.duckdb.
    When reading (for_write=False) and FOOTBALL_QUANT_DATA_DIR is not explicitly overridden,
    gracefully falls back to legacy data/quant.duckdb if the new DB does not exist yet.
    """
    primary = get_teams_db_dir() / f"{_slug_filename(team_key)}.duckdb"
    if for_write or primary.exists():
        return primary
    if not os.environ.get("FOOTBALL_QUANT_DATA_DIR"):
        legacy = get_legacy_data_dir() / "quant.duckdb"
        if legacy.exists() and legacy.stat().st_size > 0:
            return legacy
    return primary


def get_db_path(team_key: Optional[str] = None, *, for_write: bool = False) -> Path:
    """Backwards-compatible DB path resolver (defaults to team DB when team_key given, else ac_milan/quant fallback)."""
    if team_key:
        return get_team_db_path(team_key, for_write=for_write)
    primary = get_teams_db_dir() / "quant.duckdb"
    if for_write or primary.exists():
        return primary
    if not os.environ.get("FOOTBALL_QUANT_DATA_DIR"):
        legacy = get_legacy_data_dir() / "quant.duckdb"
        if legacy.exists() and legacy.stat().st_size > 0:
            return legacy
    return primary


def get_corpus_db_path(league_slug: Optional[str] = None, *, for_write: bool = False) -> Path:
    """
    Resolve league-scoped multi-team corpus DuckDB under database/duckdb/corpus/<league>.duckdb.
    Gracefully falls back to legacy data/corpus.duckdb on reads when un-migrated.
    """
    fname = f"{_slug_filename(league_slug or 'default')}.duckdb"
    primary = get_corpus_db_dir() / fname
    if for_write or primary.exists():
        return primary
    if not os.environ.get("FOOTBALL_QUANT_DATA_DIR"):
        legacy = get_legacy_data_dir() / "corpus.duckdb"
        if legacy.exists() and legacy.stat().st_size > 0:
            return legacy
    return primary


def get_features_dir() -> Path:
    """L3 Gold reusable feature panel store (DuckDB native Parquet)."""
    d = get_database_root() / "features" / "causal_panels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_training_sets_dir() -> Path:
    """L3 Gold reusable ML training dataset store (Parquet panels shared across optimization runs)."""
    d = get_database_root() / "features" / "training_sets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_models_dir() -> Path:
    """L4 Reusable calibrated ML model & backtest cache store."""
    d = get_database_root() / "models" / "engine2_ml"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_experiments_dir() -> Path:
    """L4 Persistent ML optimization experiment & Optuna RDB study store (protected from routine cache clear)."""
    d = get_database_root() / "models" / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_optuna_storage_path() -> Path:
    """SQLite database path backing Optuna RDBStorage for resumable hyperparameter/parameter studies."""
    return get_experiments_dir() / "optuna_studies.db"


def get_master_db_dir() -> Path:
    """L2 Silver long-term reusable master historical lakehouse directory."""
    d = get_duckdb_dir() / "master"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_master_lake_db_path() -> Path:
    """Resolve persistent cross-league, cross-season reusable historical lakehouse DuckDB."""
    return get_master_db_dir() / "historical_lake.duckdb"


def get_params_dir() -> Path:
    """
    L0 Git-tracked versioned parameter pack store (database/reference/params/).
    Falls back to repo reference params when external FOOTBALL_QUANT_DATA_DIR has none yet.
    """
    db_params = get_database_root() / "reference" / "params"
    if db_params.exists() and (db_params / "active_manifest.json").exists():
        return db_params
    repo_params = get_project_root() / "database" / "reference" / "params"
    if repo_params.exists() and (repo_params / "active_manifest.json").exists():
        return repo_params
    db_params.mkdir(parents=True, exist_ok=True)
    return db_params


def get_params_write_dir() -> Path:
    """Resolve writable L0 parameter pack root (respecting FOOTBALL_QUANT_DATA_DIR when set)."""
    if os.environ.get("FOOTBALL_QUANT_DATA_DIR"):
        d = get_database_root() / "reference" / "params"
    else:
        d = get_project_root() / "database" / "reference" / "params"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_snapshots_dir() -> Path:
    """Persistent frozen pre-match forecast snapshots (separate from recomputable L3/L4 caches)."""
    d = get_database_root() / "snapshots" / "pre_match"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Decoupled Logging Directory (Physically separated from code, database, outputs)
# ---------------------------------------------------------------------------

def get_log_root() -> Path:
    """Resolve independent log root (default: <root>/logs; override: FOOTBALL_QUANT_LOG_DIR)."""
    env_log = os.environ.get("FOOTBALL_QUANT_LOG_DIR")
    if env_log:
        root = Path(env_log).expanduser().resolve()
    else:
        root = get_project_root() / "logs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_log_dir(category: str) -> Path:
    """Return categorized log directory: app | engine | ingestion | storage | runs."""
    d = get_log_root() / category
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Application Output Deliverables
# ---------------------------------------------------------------------------

def get_output_dir() -> Path:
    env_out = os.environ.get("FOOTBALL_QUANT_OUTPUT_DIR")
    out = Path(env_out).expanduser().resolve() if env_out else (get_project_root() / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_optimization_output_dir(out_dir: Optional[Path] = None) -> Path:
    base = Path(out_dir) if out_dir is not None else get_output_dir()
    d = base / "optimization"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_charts_dir(out_dir: Optional[Path] = None) -> Path:
    base = Path(out_dir) if out_dir is not None else get_output_dir()
    charts = base / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    return charts
