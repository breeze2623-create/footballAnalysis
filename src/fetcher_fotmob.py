"""Backwards-compatible shim re-exporting FotMob client & pure offline parser from `src.ingestion`."""
from src.common.paths import get_raw_dir
from src.ingestion.fotmob_client import FotMobFetcher  # noqa: F401
from src.ingestion.fotmob_parser import (  # noqa: F401
    _extract_squad_and_subs,
    _flatten_team_stats,
    _map_pos_line,
    _map_tactical_role,
    _parse_ratio,
    _parse_utc,
    _pick,
    _to_float,
    _to_int,
    extract_fixtures,
    extract_league_teams,
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_both_teams,
)

RAW_DIR = get_raw_dir()
