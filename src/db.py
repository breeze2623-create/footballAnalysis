"""Backwards-compatible shim re-exporting DuckDB helpers from `src.storage`."""
from src.common.paths import get_db_path
from src.storage.duckdb_client import (  # noqa: F401
    DuckDBClient,
    compute_db_fingerprint,
    get_conn,
    upsert_many,
    upsert_row,
)
from src.storage.schema import DB_SCHEMA_VERSION, init_schema  # noqa: F401

DB_PATH = get_db_path()
