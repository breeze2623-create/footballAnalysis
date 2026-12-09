"""Backwards-compatible shim re-exporting Transfermarkt client & parser from `src.ingestion`."""
from src.ingestion.tm_client import fetch_tm_injuries_html, sync_tm_injuries  # noqa: F401
from src.ingestion.tm_parser import (  # noqa: F401
    MUSCLE_KEYWORDS,
    normalize_name,
    parse_tm_injuries_html,
    store_tm_injuries,
)
