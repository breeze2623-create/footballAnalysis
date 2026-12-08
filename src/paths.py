import os
from pathlib import Path


def get_project_root() -> Path:
    """Resolve repository root reliably regardless of caller working directory or IDE."""
    env_root = os.environ.get("FOOTBALL_QUANT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def get_config_path(team_key: str) -> Path:
    return get_project_root() / "config" / f"{team_key}.json"


def get_data_dir() -> Path:
    return get_project_root() / "data"


def get_raw_dir() -> Path:
    raw = get_data_dir() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    return raw


def get_db_path() -> Path:
    return get_data_dir() / "quant.duckdb"


def get_corpus_db_path() -> Path:
    return get_data_dir() / "corpus.duckdb"


def get_output_dir() -> Path:
    out = get_project_root() / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_charts_dir() -> Path:
    charts = get_output_dir() / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    return charts
