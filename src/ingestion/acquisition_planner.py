from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.common.logging_setup import get_logger
from src.common.paths import (
    get_corpus_db_path,
    get_master_lake_db_path,
    get_opponent_db_path,
    get_team_db_path,
)
from src.contracts.intent_protocol import (
    AcquisitionSpec,
    DataGapReport,
    DataRequirement,
    ExecutionMode,
)
from src.ingestion.fotmob_client import FotMobFetcher
from src.ingestion.fotmob_parser import (
    PARSER_VERSION,
    _canonical_competition_id,
    _parse_utc,
    _to_int,
    extract_fixtures,
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_for_lake,
    parse_and_store_team_environment,
    parse_and_store_team_squad_and_profile,
)
from src.ingestion.sync_service import _store_upcoming_from_fixture, sync_league_season_to_lake
from src.ingestion.tm_client import sync_tm_injuries
from src.ingestion.tm_parser import store_tm_injuries
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade

logger = get_logger("ingestion.acquisition_planner")

# Optional non-binding convenience hints for well-known slugs; any numeric ID or dynamic DB/raw entity works without this table.
_LEAGUE_SLUG_HINTS: Dict[str, Tuple[int, str]] = {
    "serie-a": (55, "serie-a"),
    "serie_a": (55, "serie-a"),
    "premier-league": (47, "premier-league"),
    "premier_league": (47, "premier-league"),
    "laliga": (87, "laliga"),
    "la-liga": (87, "laliga"),
    "bundesliga": (54, "bundesliga"),
    "ligue-1": (53, "ligue-1"),
    "champions-league": (42, "champions-league"),
    "europa-league": (73, "europa-league"),
    "conference-league": (10216, "conference-league"),
    "eredivisie": (57, "eredivisie"),
    "liga-portugal": (61, "liga-portugal"),
    "championship": (48, "championship"),
}


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-") or "entity"


def resolve_league_from_team_raw(team_raw: Optional[Dict[str, Any]]) -> Tuple[int, str, str]:
    """Dynamically extract a club's primary domestic (league_id, league_name, slug) from its FotMob team JSON."""
    if not isinstance(team_raw, dict):
        return 0, "", ""
    details = team_raw.get("details") or {}
    lid = _to_int(details.get("primaryLeagueId"), 0)
    lname = str(details.get("primaryLeagueName") or "")
    if lid > 0:
        return lid, lname, _slugify(lname or f"league-{lid}")
    # Fallback: inspect overview.table first non-UEFA block
    for item in ((team_raw.get("overview") or {}).get("table") or []):
        if not isinstance(item, dict):
            continue
        data = item.get("data") if isinstance(item.get("data"), dict) else item
        cid = _canonical_competition_id(data)
        cname = str(data.get("leagueName") or "")
        if cid > 0 and cid not in (42, 73, 10216):
            return cid, cname, _slugify(cname or f"league-{cid}")
    return 0, "", ""


def resolve_league_identifier(
    league_ref: Any,
    lake_db_path: Optional[Path] = None,
) -> Tuple[int, str]:
    """Resolve an arbitrary league ID or slug dynamically via lakehouse master table first, then hints."""
    if isinstance(league_ref, int) and league_ref > 0:
        return league_ref, f"league-{league_ref}"
    s = str(league_ref or "").strip()
    if s.isdigit():
        return int(s), f"league-{s}"
    low = s.lower().replace("_", "-")
    # 1. Dynamic lookup from dim_competitions_master in Master Lakehouse
    lake_p = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    if lake_p.exists():
        try:
            with DuckDBClient(lake_p) as db:
                df = db.conn.execute(
                    "SELECT competition_id, competition_name FROM dim_competitions_master"
                ).df()
                for _, r in df.iterrows():
                    cname = str(r.get("competition_name") or "")
                    if low == _slugify(cname) or low in cname.lower():
                        return int(r["competition_id"]), _slugify(cname)
        except Exception:
            pass
    # 2. Fallback convenience hint
    if low in _LEAGUE_SLUG_HINTS:
        return _LEAGUE_SLUG_HINTS[low]
    return 0, low


def _network_allowed(mode: ExecutionMode, allow_network_flag: bool = True) -> bool:
    if mode != ExecutionMode.LIVE_STRICT:
        return False
    if not allow_network_flag:
        return False
    if os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False
    return True


def sync_primary_team_all_comps_and_availability(
    cfg: Dict[str, Any],
    allow_network: bool = True,
    include_tm_injuries: bool = True,
    team_db_path: Optional[Path] = None,
    lake_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
    max_new_fetches: int = 30,
    headed: bool = False,
) -> Dict[str, Any]:
    """
    Ensure the primary team's DuckDB AND Master Lakehouse contain:
      1) Fresh team overview -> live `fact_squad_availability`, `dim_players_master`, `dim_teams_master`,
         `fact_schedule_horizon`, `fact_standings_snapshot`, `fact_match_pre_odds`, `meta_upcoming_fixture`.
      2) ALL finished official matches across ALL competitions (e.g. domestic league + Europa League + Cup),
         hydrating from L1 RawStore / Master Lake first and fetching only genuinely missing matches.
      3) Transfermarkt injury snapshot (`fact_injuries_meta`).
    """
    tid = int(cfg["fotmob_team_id"])
    t_slug = str(cfg.get("fotmob_team_slug") or _slugify(cfg.get("team_name", "team")))
    t_db_p = Path(team_db_path) if team_db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)
    lake_p = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    rstore = raw_store if raw_store is not None else RawStore()
    offline_env = os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    net_ok = bool(allow_network) and not offline_env

    fetched_net = 0
    hydrated_raw = 0
    tm_stored = 0

    # Load or fetch primary team overview & primary league table
    team_raw = rstore.load_team(tid, ttl_seconds=21600 if net_ok else None)
    lg_id = int(cfg.get("fotmob_league_id") or 0)
    lg_slug = str(cfg.get("fotmob_league_slug") or "")
    lg_raw = rstore.load_league(lg_id, ttl_seconds=21600 if net_ok else None) if lg_id > 0 else None

    fetcher_ctx = None
    try:
        if team_raw is None and net_ok:
            fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
            fetcher_ctx.__enter__()
            team_raw = fetcher_ctx.fetch_team_overview(tid, t_slug)
        if team_raw is not None and lg_id <= 0:
            lg_id, _, lg_slug = resolve_league_from_team_raw(team_raw)
        if lg_raw is None and lg_id > 0 and net_ok:
            if fetcher_ctx is None:
                fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                fetcher_ctx.__enter__()
            lg_raw = fetcher_ctx.fetch_league_table(lg_id, lg_slug or f"league-{lg_id}")

        # Determine ALL finished official fixtures from team_raw
        all_official_fin: List[Dict[str, Any]] = []
        nxt_fx: Optional[Dict[str, Any]] = None
        if team_raw is not None:
            fin_list, nxt_fx = extract_fixtures(team_raw)
            all_official_fin = [
                fx for fx in fin_list
                if _canonical_competition_id(fx.get("tournament") or {}) != 489
                and "friendl" not in str((fx.get("tournament") or {}).get("name") or "").lower()
            ]

        # Inspect which finished official match IDs are missing from team DB or Master Lake
        with DuckDBClient(t_db_p) as t_db:
            st_t = StorageFacade(t_db.conn)
            cur_team_mids = set(
                int(x) for x in st_t.matches.get_team_matches(tid)["match_id"].dropna().unique()
            ) if st_t.matches.count_team_matches(tid) > 0 else set()
            half_df = st_t.matches.get_team_half_stats(tid)
            cur_half_mids = set(int(x) for x in half_df["match_id"].dropna().unique()) if not half_df.empty else set()
            cur_tl_mids = st_t.matches.get_timeline_match_ids()

        missing_fx = [
            fx for fx in all_official_fin
            if _to_int(fx.get("id"), 0) > 0
            and (
                _to_int(fx.get("id"), 0) not in cur_team_mids
                or _to_int(fx.get("id"), 0) not in cur_half_mids
                or _to_int(fx.get("id"), 0) not in cur_tl_mids
            )
        ]

        # Resolve missing matches (L1 raw first -> network fetch if needed)
        match_jsons_to_ingest: List[Dict[str, Any]] = []
        for fx in missing_fx:
            mid = _to_int(fx.get("id"), 0)
            raw_m = rstore.load_match(mid)
            if raw_m is not None:
                match_jsons_to_ingest.append(raw_m)
                hydrated_raw += 1
            elif net_ok and fetched_net < max_new_fetches:
                if fetcher_ctx is None:
                    fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                    fetcher_ctx.__enter__()
                raw_m = fetcher_ctx.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                if raw_m is not None:
                    match_jsons_to_ingest.append(raw_m)
                    fetched_net += 1

        # Determine opponent last kickoff for upcoming fixture if available
        opp_last_ko: Optional[datetime] = None
        if nxt_fx is not None:
            h_id = _to_int((nxt_fx.get("home") or {}).get("id"), 0)
            a_id = _to_int((nxt_fx.get("away") or {}).get("id"), 0)
            opp_id = a_id if h_id == tid else h_id
            if opp_id > 0:
                opp_raw = rstore.load_team(opp_id)
                if opp_raw is not None:
                    opp_fin, _ = extract_fixtures(opp_raw)
                    if opp_fin:
                        opp_last_ko = _parse_utc((opp_fin[-1].get("status") or {}).get("utcTime"))

        # Persist to Team DB
        with DuckDBClient(t_db_p) as t_db:
            with t_db.transaction() as tx:
                if lg_raw is not None:
                    parse_and_store_league_baselines(tx, lg_raw, cfg)
                if team_raw is not None or lg_raw is not None:
                    parse_and_store_team_environment(tx, team_raw, league_raw=lg_raw, team_id_override=tid)
                if nxt_fx is not None:
                    _store_upcoming_from_fixture(tx, tid, nxt_fx, opp_last_ko)
                for m_raw in match_jsons_to_ingest:
                    parse_and_store_match(tx, m_raw, tid, write_primary_table=True, write_shots=True)
            if include_tm_injuries and cfg.get("transfermarkt_club_id"):
                if net_ok and cfg.get("transfermarkt_slug"):
                    try:
                        tm_stored = sync_tm_injuries(
                            t_db.conn, cfg["transfermarkt_club_id"], cfg["transfermarkt_slug"], raw_store=rstore
                        )
                    except Exception as e:
                        logger.warning("Transfermarkt live sync failed gracefully: %s", e)
                if tm_stored == 0:
                    tm_rows = rstore.load_latest_tm_injuries(cfg["transfermarkt_club_id"])
                    if tm_rows:
                        tm_stored = store_tm_injuries(t_db.conn, tm_rows)
            t_db.touch_data_version(f"team_{cfg['team_key']}")

        # Mirror to Master Lakehouse so all engines share all-comps + availability truth
        with DuckDBClient(lake_p) as l_db:
            with l_db.transaction() as tx:
                if lg_raw is not None:
                    parse_and_store_league_baselines(tx, lg_raw, cfg)
                if team_raw is not None or lg_raw is not None:
                    parse_and_store_team_environment(tx, team_raw, league_raw=lg_raw, team_id_override=tid)
                for m_raw in match_jsons_to_ingest:
                    parse_and_store_match_for_lake(tx, m_raw)
                tm_rows = rstore.load_latest_tm_injuries(cfg["transfermarkt_club_id"]) if cfg.get("transfermarkt_club_id") else None
                if tm_rows:
                    store_tm_injuries(tx, tm_rows)
                StorageFacade(tx).lake.refresh_master_dimensions_from_facts()
            l_db.touch_data_version("master_historical_lake")
    finally:
        if fetcher_ctx is not None:
            fetcher_ctx.__exit__(None, None, None)

    with DuckDBClient(t_db_p) as t_db:
        st = StorageFacade(t_db.conn)
        final_matches = st.matches.count_team_matches(tid)
        avail_map = st.players.get_effective_availability(tid, include_live_squad=True)

    return {
        "team_id": tid,
        "official_finished_expected": len(all_official_fin),
        "matches_in_team_db": final_matches,
        "hydrated_from_raw": hydrated_raw,
        "fetched_from_network": fetched_net,
        "tm_injuries_stored": tm_stored,
        "effective_unavailable_count": sum(1 for v in avail_map.values() if v.get("is_hard_excluded")),
    }


def sync_opponent_complete_package(
    opponent_id: int,
    opponent_name: str,
    cfg: Dict[str, Any],
    limit: int = 8,
    min_matches: int = 5,
    before_utc: Optional[datetime] = None,
    allow_network: bool = True,
    include_domestic_league_table: bool = True,
    opponent_db_path: Optional[Path] = None,
    primary_team_db_path: Optional[Path] = None,
    lake_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
    headed: bool = False,
) -> Dict[str, Any]:
    """
    V5.0 Cross-League Complete Opponent Acquisition:
      1) Hydrates/fetches opponent `team_<opp_id>.json` (live squad availability, coach history, venue, schedule).
      2) Dynamically discovers opponent's own domestic league (`details.primaryLeagueId`, e.g. Sunderland -> PL 47)
         and ingests its league baselines + home/away/form splits into opponent DB, primary team DB, AND Master Lake!
      3) Hydrates/fetches opponent's recent official matches (`limit`) into opponent DB AND Master Lakehouse.
    """
    opp_id = int(opponent_id)
    if opp_id <= 0:
        return {"status": "invalid_opponent_id", "opponent_id": opp_id, "matches_available": 0}

    opp_db_p = Path(opponent_db_path) if opponent_db_path is not None else get_opponent_db_path(opp_id)
    lake_p = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    rstore = raw_store if raw_store is not None else RawStore()
    offline_env = os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    net_ok = bool(allow_network) and not offline_env
    cut = before_utc.replace(tzinfo=None) if before_utc is not None else None
    opp_slug = _slugify(opponent_name or f"team-{opp_id}")

    fetcher_ctx = None
    fetched_new = 0
    hydrated_raw = 0
    opp_league_id = 0
    opp_league_name = ""

    try:
        # Step 1: Load or fetch opponent team overview
        t_raw = rstore.load_team(opp_id, ttl_seconds=21600 if net_ok else None)
        if t_raw is None and net_ok:
            fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
            fetcher_ctx.__enter__()
            t_raw = fetcher_ctx.fetch_team_overview(opp_id, opp_slug)

        # Step 2: Dynamically discover and load/fetch opponent's domestic league table
        opp_lg_raw: Optional[Dict[str, Any]] = None
        if t_raw is not None and include_domestic_league_table:
            opp_league_id, opp_league_name, opp_league_slug = resolve_league_from_team_raw(t_raw)
            if opp_league_id > 0:
                opp_lg_raw = rstore.load_league(opp_league_id, ttl_seconds=21600 if net_ok else None)
                if opp_lg_raw is None and net_ok:
                    if fetcher_ctx is None:
                        fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                        fetcher_ctx.__enter__()
                    try:
                        opp_lg_raw = fetcher_ctx.fetch_league_table(opp_league_id, opp_league_slug)
                    except Exception as e:
                        logger.warning("Failed to fetch opponent domestic league %d (%s): %s", opp_league_id, opp_league_name, e)

        # Step 3: Select recent official matches for opponent
        target_fx: List[Dict[str, Any]] = []
        if t_raw is not None:
            fin, _ = extract_fixtures(t_raw)
            comp_fin = [
                fx for fx in fin
                if _canonical_competition_id(fx.get("tournament") or {}) != 489
                and "friendl" not in str((fx.get("tournament") or {}).get("name") or "").lower()
            ]
            if cut is not None:
                filtered = [
                    fx for fx in comp_fin
                    if (_parse_utc((fx.get("status") or {}).get("utcTime")) or datetime.max) < cut
                ]
                comp_fin = filtered
            target_fx = comp_fin[-max(int(limit), int(min_matches)):]

        # Inspect existing opponent DB
        with DuckDBClient(opp_db_p) as o_db:
            st_o = StorageFacade(o_db.conn)
            cur_ctx = st_o.matches.get_team_recent_contexts(opp_id, limit=max(limit, min_matches), before_utc=cut)
            cur_mids = set(int(x) for x in cur_ctx["match_id"].dropna().unique()) if not cur_ctx.empty else set()
            opp_half_df = st_o.matches.get_team_half_stats(opp_id)
            cur_half_mids = set(int(x) for x in opp_half_df["match_id"].dropna().unique()) if not opp_half_df.empty else set()

        match_jsons: List[Dict[str, Any]] = []
        seen_mids: set[int] = set()
        for fx in target_fx:
            mid = _to_int(fx.get("id"), 0)
            if mid <= 0 or mid in seen_mids:
                continue
            seen_mids.add(mid)
            if mid in cur_mids and mid in cur_half_mids:
                continue
            raw_m = rstore.load_match(mid)
            if raw_m is not None:
                match_jsons.append(raw_m)
                hydrated_raw += 1
            elif net_ok:
                if fetcher_ctx is None:
                    fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                    fetcher_ctx.__enter__()
                raw_m = fetcher_ctx.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                if raw_m is not None:
                    match_jsons.append(raw_m)
                    fetched_new += 1

        # Offline scan fallback if no team_raw was available
        if not target_fx and len(cur_mids) < min_matches:
            for mf in rstore.list_match_files():
                try:
                    m_json = json.loads(mf.read_text(encoding="utf-8"))
                    gen = m_json.get("general") or {}
                    hid = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
                    aid = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
                    mid = _to_int(gen.get("matchId"), 0)
                    if opp_id in (hid, aid) and mid not in seen_mids:
                        seen_mids.add(mid)
                        match_jsons.append(m_json)
                        hydrated_raw += 1
                except Exception:
                    continue

        # Write to Opponent DB
        eff_cfg = dict(cfg)
        if opp_league_id > 0:
            eff_cfg["fotmob_league_id"] = opp_league_id

        with DuckDBClient(opp_db_p) as o_db:
            with o_db.transaction() as tx:
                if opp_lg_raw is not None:
                    parse_and_store_league_baselines(tx, opp_lg_raw, eff_cfg)
                if t_raw is not None or opp_lg_raw is not None:
                    parse_and_store_team_environment(tx, t_raw, league_raw=opp_lg_raw, team_id_override=opp_id)
                for m_raw in match_jsons:
                    parse_and_store_match(tx, m_raw, opp_id, write_primary_table=True, write_shots=True)
            o_db.touch_data_version(f"opp_{opp_id}")
            st_o = StorageFacade(o_db.conn)
            final_ctx = st_o.matches.get_team_recent_contexts(opp_id, limit=max(limit, min_matches), before_utc=cut)
            final_n = int(len(final_ctx))
            final_tact = st_o.tactical.count_team_tactical_meta(opp_id)
            final_splits = int(len(st_o.environment.get_team_league_splits(opp_id)))

        # Write opponent domestic baselines + league splits into Primary Team DB (so Engine 1/3 sees cross-league xG!)
        if opp_lg_raw is not None and primary_team_db_path is not None and Path(primary_team_db_path).exists():
            with DuckDBClient(Path(primary_team_db_path)) as p_db:
                with p_db.transaction() as tx:
                    parse_and_store_league_baselines(tx, opp_lg_raw, eff_cfg)
                    parse_and_store_team_environment(tx, None, league_raw=opp_lg_raw)

        # Mirror into Master Lakehouse so cross-league opponents persist for future reuse
        with DuckDBClient(lake_p) as l_db:
            with l_db.transaction() as tx:
                if opp_lg_raw is not None:
                    parse_and_store_league_baselines(tx, opp_lg_raw, eff_cfg)
                if t_raw is not None or opp_lg_raw is not None:
                    parse_and_store_team_environment(tx, t_raw, league_raw=opp_lg_raw, team_id_override=opp_id)
                for m_raw in match_jsons:
                    parse_and_store_match_for_lake(tx, m_raw)
                StorageFacade(tx).lake.refresh_master_dimensions_from_facts()
            l_db.touch_data_version("master_historical_lake")
    finally:
        if fetcher_ctx is not None:
            fetcher_ctx.__exit__(None, None, None)

    return {
        "status": "ready" if final_n >= min_matches and final_tact > 0 else "incomplete",
        "opponent_id": opp_id,
        "opponent_name": opponent_name,
        "opponent_league_id": opp_league_id,
        "opponent_league_name": opp_league_name,
        "db_path": str(opp_db_p),
        "matches_available": final_n,
        "tactical_meta_rows": final_tact,
        "league_splits_rows": final_splits,
        "hydrated_from_raw": hydrated_raw,
        "fetched_new": fetched_new,
    }


def resolve_and_fulfill_requirements(
    requirements: Sequence[DataRequirement],
    mode: ExecutionMode,
    cfg: Dict[str, Any],
    primary_team_db_path: Optional[Path] = None,
    lake_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
    allow_network: bool = True,
) -> DataGapReport:
    """
    Unified Data-Gap Resolver:
      Inspects every declared `DataRequirement`, attempts automatic acquisition in `LIVE_STRICT`
      (or offline hydration in `OFFLINE_DETERMINISTIC`/`CAUSAL_REPLAY`), and returns a machine-readable
      `DataGapReport` that strictly distinguishes satisfied vs blocked prerequisites.
    """
    net_ok = _network_allowed(mode, allow_network_flag=allow_network)
    rstore = raw_store if raw_store is not None else RawStore()
    p_db = Path(primary_team_db_path) if primary_team_db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)
    l_db = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()

    checked: List[Dict[str, Any]] = []
    acquired: List[Dict[str, Any]] = []
    blockers: List[str] = []
    warnings: List[str] = []

    for req in requirements:
        if req.entity_type == "team_all_comps":
            tid = int(req.entity_id or cfg["fotmob_team_id"])
            res = sync_primary_team_all_comps_and_availability(
                cfg=cfg,
                allow_network=net_ok,
                include_tm_injuries=req.include_availability,
                team_db_path=p_db,
                lake_db_path=l_db,
                raw_store=rstore,
            )
            expected = int(res["official_finished_expected"])
            actual = int(res["matches_in_team_db"])
            ok = actual >= req.min_matches and (expected == 0 or actual >= max(expected - 1, req.min_matches))
            checked.append({"requirement": req.to_dict(), "result": res, "satisfied": ok})
            if res["fetched_from_network"] > 0 or res["hydrated_from_raw"] > 0:
                acquired.append({"requirement_id": req.requirement_id, **res})
            if not ok:
                msg = f"[{req.requirement_id}] primary team all-comps incomplete ({actual}/{expected} matches, min={req.min_matches})"
                if req.mandatory and mode == ExecutionMode.LIVE_STRICT:
                    blockers.append(msg)
                else:
                    warnings.append(msg)

        elif req.entity_type == "opponent":
            opp_id = int(req.entity_id or 0)
            if opp_id <= 0:
                msg = f"[{req.requirement_id}] opponent_id unresolved ({req.entity_name})"
                if req.mandatory and mode == ExecutionMode.LIVE_STRICT:
                    blockers.append(msg)
                else:
                    warnings.append(msg)
                checked.append({"requirement": req.to_dict(), "result": {"status": "missing_id"}, "satisfied": False})
                continue
            res = sync_opponent_complete_package(
                opponent_id=opp_id,
                opponent_name=req.entity_name or f"opp_{opp_id}",
                cfg=cfg,
                limit=max(8, req.min_matches),
                min_matches=req.min_matches,
                allow_network=net_ok,
                include_domestic_league_table=req.include_league_table,
                primary_team_db_path=p_db,
                lake_db_path=l_db,
                raw_store=rstore,
            )
            ok = int(res.get("matches_available", 0)) >= req.min_matches and int(res.get("tactical_meta_rows", 0)) > 0
            checked.append({"requirement": req.to_dict(), "result": res, "satisfied": ok})
            if res.get("fetched_new", 0) > 0 or res.get("hydrated_from_raw", 0) > 0:
                acquired.append({"requirement_id": req.requirement_id, **res})
            if not ok:
                msg = (
                    f"[{req.requirement_id}] opponent {req.entity_name}(id={opp_id}) incomplete "
                    f"(matches={res.get('matches_available', 0)}/{req.min_matches}, tactical={res.get('tactical_meta_rows', 0)})"
                )
                if req.mandatory and mode == ExecutionMode.LIVE_STRICT:
                    blockers.append(msg)
                else:
                    warnings.append(msg)

        elif req.entity_type == "league":
            lid, lslug = resolve_league_identifier(req.entity_id or req.slug, lake_db_path=l_db)
            if lid <= 0:
                msg = f"[{req.requirement_id}] unable to resolve league ({req.slug or req.entity_id})"
                if req.mandatory and mode == ExecutionMode.LIVE_STRICT:
                    blockers.append(msg)
                else:
                    warnings.append(msg)
                checked.append({"requirement": req.to_dict(), "result": {"status": "unresolved_league"}, "satisfied": False})
                continue
            res = sync_league_season_to_lake(
                cfg=cfg,
                league_id=lid,
                league_slug=lslug,
                allow_network=net_ok,
                lake_db_path=l_db,
                raw_store=rstore,
            )
            ok = int(res.get("lake_summary", {}).get("unique_matches", 0)) >= req.min_matches
            checked.append({"requirement": req.to_dict(), "result": res, "satisfied": ok})
            if res.get("fetched_new_network", 0) > 0 or res.get("hydrated_from_raw", 0) > 0:
                acquired.append({"requirement_id": req.requirement_id, **res})
            if not ok:
                msg = f"[{req.requirement_id}] league {lslug}({lid}) below min_matches={req.min_matches}"
                if req.mandatory and mode == ExecutionMode.LIVE_STRICT:
                    blockers.append(msg)
                else:
                    warnings.append(msg)

        elif req.entity_type == "availability":
            tid = int(req.entity_id or cfg["fotmob_team_id"])
            res = sync_primary_team_all_comps_and_availability(
                cfg=cfg,
                allow_network=net_ok,
                include_tm_injuries=True,
                team_db_path=p_db,
                lake_db_path=l_db,
                raw_store=rstore,
                max_new_fetches=0,
            )
            checked.append({"requirement": req.to_dict(), "result": res, "satisfied": True})

    return DataGapReport(
        satisfied=(len(blockers) == 0),
        execution_mode=mode,
        requirements_checked=tuple(checked),
        auto_acquired=tuple(acquired),
        unresolved_blockers=tuple(blockers),
        warnings=tuple(warnings),
    )


def execute_acquisition_spec(
    spec: AcquisitionSpec,
    cfg: Dict[str, Any],
    lake_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """
    Execute a flexible downstream Agent `AcquisitionSpec` across arbitrary leagues, teams,
    match IDs, all-comps schedules, opponent domestic league tables, and availability feeds.
    """
    l_db = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    rstore = raw_store if raw_store is not None else RawStore()
    offline_env = os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    net_ok = bool(spec.allow_network) and not offline_env

    results: Dict[str, Any] = {
        "spec_id": spec.spec_id,
        "seasons_requested": list(spec.seasons),
        "include_availability": bool(spec.include_availability),
        "leagues_synced": [],
        "teams_synced": [],
        "matches_synced": 0,
        "primary_all_comps": None,
    }

    # 1. Sync requested leagues (by ID or slug)
    league_targets: List[Tuple[int, str]] = []
    for lid in spec.league_ids:
        if int(lid) > 0:
            league_targets.append((int(lid), f"league-{lid}"))
    for lslug in spec.league_slugs:
        lid, norm_slug = resolve_league_identifier(lslug, lake_db_path=l_db)
        if lid > 0 and all(x[0] != lid for x in league_targets):
            league_targets.append((lid, norm_slug))

    # Multi-season directives relax current-season-only filter when multiple or historical seasons are requested
    eff_season_only = bool(spec.season_only) and len(spec.seasons) <= 1

    for lid, lslug in league_targets:
        res = sync_league_season_to_lake(
            cfg=cfg,
            league_id=lid,
            league_slug=lslug,
            teams_limit=spec.teams_limit,
            matches_per_team=spec.matches_per_team,
            competition_only=spec.competition_only,
            season_only=eff_season_only,
            allow_network=net_ok,
            lake_db_path=l_db,
            raw_store=rstore,
        )
        results["leagues_synced"].append(res)

    # 2. Sync primary team all-comps & availability if requested
    if (spec.include_primary_all_comps or spec.include_availability) and cfg.get("fotmob_team_id"):
        results["primary_all_comps"] = sync_primary_team_all_comps_and_availability(
            cfg=cfg,
            allow_network=net_ok,
            include_tm_injuries=bool(spec.include_tm_injuries and spec.include_availability),
            lake_db_path=l_db,
            raw_store=rstore,
            max_new_fetches=spec.max_new_fetches if spec.include_primary_all_comps else 0,
        )

    # 3. Sync explicitly requested additional teams (both team_ids AND team_slugs resolved dynamically)
    target_teams: List[Tuple[int, str]] = []
    seen_tids: set[int] = set()
    for tid in spec.team_ids:
        if int(tid) > 0 and int(tid) not in seen_tids:
            seen_tids.add(int(tid))
            target_teams.append((int(tid), f"team_{tid}"))
    if spec.team_slugs:
        from src.common.config import resolve_or_build_team_config

        for tslug in spec.team_slugs:
            t_cfg = resolve_or_build_team_config(team_key=str(tslug), lake_db_path=l_db)
            r_tid = int(t_cfg.get("fotmob_team_id") or 0)
            if r_tid > 0 and r_tid not in seen_tids:
                seen_tids.add(r_tid)
                target_teams.append((r_tid, str(t_cfg.get("team_name") or tslug)))

    for tid, tname in target_teams:
        res = sync_opponent_complete_package(
            opponent_id=int(tid),
            opponent_name=tname,
            cfg=cfg,
            limit=spec.matches_per_team or 10,
            min_matches=min(5, spec.matches_per_team or 5),
            allow_network=net_ok,
            include_domestic_league_table=spec.include_opponent_league_tables,
            primary_team_db_path=get_team_db_path(cfg["team_key"], for_write=True) if cfg.get("team_key") else None,
            lake_db_path=l_db,
            raw_store=rstore,
        )
        results["teams_synced"].append(res)

    # 4. Sync explicit match IDs into Master Lakehouse
    if spec.match_ids:
        fetcher_ctx = None
        synced_m = 0
        try:
            with DuckDBClient(l_db) as db:
                for mid in spec.match_ids:
                    raw_m = rstore.load_match(int(mid))
                    if raw_m is None and net_ok:
                        if fetcher_ctx is None:
                            fetcher_ctx = FotMobFetcher(headless=True, raw_store=rstore)
                            fetcher_ctx.__enter__()
                        raw_m = fetcher_ctx.fetch_match_details(int(mid))
                    if raw_m is not None:
                        with db.transaction() as tx:
                            if parse_and_store_match_for_lake(tx, raw_m) > 0:
                                synced_m += 1
                with db.transaction() as tx:
                    StorageFacade(tx).lake.refresh_master_dimensions_from_facts()
            results["matches_synced"] = synced_m
        finally:
            if fetcher_ctx is not None:
                fetcher_ctx.__exit__(None, None, None)

    return results
