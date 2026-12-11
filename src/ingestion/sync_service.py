from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Optional

from src.common.logging_setup import get_logger
from src.common.paths import (
    get_corpus_db_path,
    get_database_root,
    get_master_lake_db_path,
    get_opponent_db_path,
    get_team_db_path,
)
from src.ingestion.fotmob_client import FotMobFetcher
from src.ingestion.fotmob_parser import (
    PARSER_VERSION,
    _canonical_competition_id,
    _parse_utc,
    _to_int,
    extract_fixtures,
    extract_league_finished_matches,
    extract_league_teams,
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_both_teams,
    parse_and_store_match_for_lake,
    parse_and_store_team_environment,
)
from src.ingestion.tm_client import sync_tm_injuries
from src.ingestion.tm_parser import store_tm_injuries
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade

logger = get_logger("ingestion.sync_service")


def _store_upcoming_from_fixture(
    conn,
    tid: int,
    nxt: Dict[str, Any],
    opp_last_ko: Optional[datetime],
) -> None:
    h_id = _to_int(nxt.get("home", {}).get("id"), 0)
    a_id = _to_int(nxt.get("away", {}).get("id"), 0)
    is_h = (h_id == tid)
    opp_id = a_id if is_h else h_id
    opp_name = str(nxt.get("away" if is_h else "home", {}).get("name", ""))
    StorageFacade(conn).matches.upsert_upcoming_fixture({
        "team_id": tid,
        "next_match_id": _to_int(nxt.get("id"), 0),
        "next_opponent_id": opp_id,
        "next_opponent_name": opp_name,
        "next_competition": str(nxt.get("tournament", {}).get("name", "")),
        "next_kickoff_utc": _parse_utc(nxt.get("status", {}).get("utcTime")),
        "next_is_home": is_h,
        "opp_last_kickoff_utc": opp_last_ko,
        "updated_utc": datetime.now(timezone.utc).replace(tzinfo=None),
    })


def sync_team_data(
    cfg: Dict[str, Any],
    limit: int = 15,
    headed: bool = False,
    db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """Incremental network sync for a single team -> database/duckdb/teams/<team_key>.duckdb."""
    target_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)
    rstore = raw_store if raw_store is not None else RawStore()
    tid = int(cfg["fotmob_team_id"])

    with DuckDBClient(target_db) as db:
        with FotMobFetcher(headless=not headed, raw_store=rstore) as fetcher:
            logger.info("[1/4] Fetching fixtures for %s (team_id=%s)...", cfg["team_name"], tid)
            team_raw = fetcher.fetch_team_overview(tid, cfg["fotmob_team_slug"])
            finished, nxt = extract_fixtures(team_raw)
            target_fx = finished[-limit:]

            if nxt:
                h_id = _to_int(nxt.get("home", {}).get("id"), 0)
                a_id = _to_int(nxt.get("away", {}).get("id"), 0)
                opp_id = a_id if h_id == tid else h_id
                opp_last_ko = None
                if opp_id > 0:
                    try:
                        opp_raw = fetcher.fetch_team_overview(opp_id, "opp")
                        opp_fin, _ = extract_fixtures(opp_raw)
                        if opp_fin:
                            opp_last_ko = _parse_utc(opp_fin[-1].get("status", {}).get("utcTime"))
                    except Exception as e:
                        logger.warning("Unable to fetch opponent last kickoff (opp_id=%s): %s", opp_id, e)
                _store_upcoming_from_fixture(db.conn, tid, nxt, opp_last_ko)

            logger.info("[2/4] Fetching league baselines (league_id=%s)...", cfg["fotmob_league_id"])
            lg_raw = fetcher.fetch_league_table(cfg["fotmob_league_id"], cfg["fotmob_league_slug"])
            b_cnt = parse_and_store_league_baselines(db.conn, lg_raw, cfg)
            env_cnt = parse_and_store_team_environment(db.conn, team_raw, league_raw=lg_raw, team_id_override=tid)
            logger.info("Stored %d opponent baselines, env=%s", b_cnt, env_cnt)

            logger.info("[3/4] Fetching %d finished match details...", len(target_fx))
            ok = 0
            with db.transaction() as tx_conn:
                for fx in target_fx:
                    mid = _to_int(fx.get("id"), 0)
                    raw = fetcher.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                    if raw and parse_and_store_match(tx_conn, raw, tid):
                        ok += 1
            logger.info("Stored %d/%d finished FotMob matches", ok, len(target_fx))

        logger.info("[4/4] Syncing Transfermarkt injuries...")
        tm_n = sync_tm_injuries(db.conn, cfg["transfermarkt_club_id"], cfg["transfermarkt_slug"], raw_store=rstore)
        StorageFacade(db.conn).players.canonicalize_player_names()
        fp = db.touch_data_version(f"team_{cfg['team_key']}")

    return {
        "db_path": str(target_db),
        "baselines_stored": b_cnt,
        "matches_stored": ok,
        "matches_requested": len(target_fx),
        "tm_injuries_stored": tm_n,
        "environment_stored": env_cnt,
        "fingerprint": fp,
    }


def sync_league_corpus(
    cfg: Dict[str, Any],
    teams_limit: int = 20,
    matches_per_team: int = 30,
    headed: bool = False,
    corpus_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """Sync deduplicated multi-team all-comps league corpus -> database/duckdb/corpus/<league>.duckdb."""
    target_db = (
        Path(corpus_db_path)
        if corpus_db_path is not None
        else get_corpus_db_path(cfg.get("fotmob_league_slug"), for_write=True)
    )
    rstore = raw_store if raw_store is not None else RawStore()
    tid_primary = int(cfg["fotmob_team_id"])

    with DuckDBClient(target_db) as db:
        with FotMobFetcher(headless=not headed, raw_store=rstore) as fetcher:
            lg_raw = rstore.load_league(cfg["fotmob_league_id"], ttl_seconds=21600)
            if lg_raw is None:
                lg_raw = fetcher.fetch_league_table(cfg["fotmob_league_id"], cfg["fotmob_league_slug"])

            b_cnt = parse_and_store_league_baselines(db.conn, lg_raw, cfg)
            parse_and_store_team_environment(db.conn, None, league_raw=lg_raw)
            league_teams = extract_league_teams(lg_raw)
            league_teams.sort(key=lambda t: (0 if t["team_id"] == tid_primary else 1, t["team_id"]))
            selected_teams = league_teams[:max(int(teams_limit), 1)]
            logger.info("[1/3] Corpus target: %d teams (baselines=%d)", len(selected_teams), b_cnt)

            unique_fixtures: Dict[int, Dict[str, Any]] = {}
            for idx, tinfo in enumerate(selected_teams, 1):
                t_id = int(tinfo["team_id"])
                try:
                    t_raw = rstore.load_team(t_id, ttl_seconds=21600)
                    if t_raw is None:
                        t_raw = fetcher.fetch_team_overview(t_id, tinfo["slug"])
                    parse_and_store_team_environment(db.conn, t_raw, league_raw=None, team_id_override=t_id)
                    fin, _ = extract_fixtures(t_raw)
                    comp_fin = [
                        fx for fx in fin
                        if "friendl" not in str((fx.get("tournament") or {}).get("name") or "").lower()
                    ]
                    for fx in comp_fin[-matches_per_team:]:
                        mid = _to_int(fx.get("id"), 0)
                        if mid > 0 and mid not in unique_fixtures:
                            unique_fixtures[mid] = fx
                    logger.info("[%d/%d] %s (%s): %d official matches -> unique=%d", idx, len(selected_teams), tinfo["name"], t_id, len(comp_fin), len(unique_fixtures))
                except Exception as e:
                    logger.warning("Skipping team %s (%s): %s", tinfo["name"], t_id, e)

            ordered_fx = sorted(
                unique_fixtures.values(),
                key=lambda x: str((x.get("status") or {}).get("utcTime") or ""),
            )
            logger.info("[2/3] Incrementally fetching & parsing %d unique matches...", len(ordered_fx))
            ok_matches, ok_team_rows = 0, 0
            with db.transaction() as tx_conn:
                for idx, fx in enumerate(ordered_fx, 1):
                    mid = _to_int(fx.get("id"), 0)
                    try:
                        raw = fetcher.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                        if raw:
                            n_sides = parse_and_store_match_both_teams(tx_conn, raw)
                            if n_sides > 0:
                                ok_matches += 1
                                ok_team_rows += n_sides
                    except Exception as e:
                        logger.warning("Skipped match_id=%s during corpus sync: %s", mid, e)
                    if idx % 20 == 0 or idx == len(ordered_fx):
                        logger.info("Corpus progress %d/%d (matches=%d, team_rows=%d)", idx, len(ordered_fx), ok_matches, ok_team_rows)

        store = StorageFacade(db.conn)
        store.players.canonicalize_player_names()
        fp = db.touch_data_version(f"corpus_{cfg.get('fotmob_league_slug', 'default')}")
        summary = {
            "corpus_db": str(target_db),
            "teams_selected": len(selected_teams),
            "unique_matches_stored": ok_matches,
            "team_match_contexts": ok_team_rows,
            "player_appearances": store.players.count_played_rows(),
            "injured_sub_outs": store.players.count_injured_sub_outs(),
            "injury_unavail_records": store.players.count_injury_unavailable(),
            "fingerprint": fp,
        }
    logger.info("[3/3] Corpus sync completed: %s", summary)
    return summary


def rebuild_team_db_from_raw(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """
    Pure offline DuckDB rebuild from L1 RawStore (zero Playwright / zero network).
    Ideal after patching a field mapping in `fotmob_parser.py`.
    """
    target_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)
    rstore = raw_store if raw_store is not None else RawStore()
    tid = int(cfg["fotmob_team_id"])

    with DuckDBClient(target_db) as db:
        with db.transaction() as tx_conn:
            b_cnt = 0
            lg_raw = rstore.load_league(cfg["fotmob_league_id"])
            if lg_raw is not None:
                b_cnt = parse_and_store_league_baselines(tx_conn, lg_raw, cfg)

            upcoming_restored = False
            env_cnt = {"standings_rows": 0, "schedule_horizon_rows": 0}
            team_raw = rstore.load_team(tid)
            if team_raw is not None or lg_raw is not None:
                env_cnt = parse_and_store_team_environment(tx_conn, team_raw, league_raw=lg_raw, team_id_override=tid)
            if team_raw is not None:
                _, nxt = extract_fixtures(team_raw)
                if nxt:
                    h_id = _to_int(nxt.get("home", {}).get("id"), 0)
                    a_id = _to_int(nxt.get("away", {}).get("id"), 0)
                    opp_id = a_id if h_id == tid else h_id
                    opp_last_ko = None
                    if opp_id > 0:
                        opp_raw = rstore.load_team(opp_id)
                        if opp_raw is not None:
                            opp_fin, _ = extract_fixtures(opp_raw)
                            if opp_fin:
                                opp_last_ko = _parse_utc(opp_fin[-1].get("status", {}).get("utcTime"))
                    _store_upcoming_from_fixture(tx_conn, tid, nxt, opp_last_ko)
                    upcoming_restored = True

            ok_matches = 0
            scanned = 0
            for mf in rstore.list_match_files():
                scanned += 1
                try:
                    m_json = json.loads(mf.read_text(encoding="utf-8"))
                    if parse_and_store_match(tx_conn, m_json, tid, write_primary_table=True, write_shots=True):
                        ok_matches += 1
                except Exception as e:
                    logger.warning("Offline rebuild skipped %s: %s", mf.name, e)

            tm_rows = rstore.load_latest_tm_injuries(cfg["transfermarkt_club_id"]) if cfg.get("transfermarkt_club_id") else None
            tm_cnt = store_tm_injuries(tx_conn, tm_rows) if tm_rows else 0
            StorageFacade(tx_conn).players.canonicalize_player_names()

        fp = db.touch_data_version(f"team_{cfg['team_key']}")

    res = {
        "mode": "offline_team_rebuild",
        "db_path": str(target_db),
        "raw_matches_scanned": scanned,
        "matches_stored": ok_matches,
        "baselines_stored": b_cnt,
        "environment_stored": env_cnt,
        "upcoming_restored": upcoming_restored,
        "tm_injuries_restored": tm_cnt,
        "fingerprint": fp,
    }
    logger.info("Offline team DB rebuild complete: %s", res)
    return res


def rebuild_corpus_db_from_raw(
    cfg: Dict[str, Any],
    corpus_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """Pure offline league corpus DuckDB rebuild from archived L1 RawStore (zero Playwright / zero network)."""
    target_db = (
        Path(corpus_db_path)
        if corpus_db_path is not None
        else get_corpus_db_path(cfg.get("fotmob_league_slug"), for_write=True)
    )
    rstore = raw_store if raw_store is not None else RawStore()

    with DuckDBClient(target_db) as db:
        with db.transaction() as tx_conn:
            b_cnt = 0
            lg_raw = rstore.load_league(cfg["fotmob_league_id"])
            if lg_raw is not None:
                b_cnt = parse_and_store_league_baselines(tx_conn, lg_raw, cfg)
                parse_and_store_team_environment(tx_conn, None, league_raw=lg_raw)

            teams_dir = rstore.raw_root / "fotmob" / "teams"
            if teams_dir.exists():
                for tf in sorted(teams_dir.glob("team_*.json")):
                    try:
                        t_raw = json.loads(tf.read_text(encoding="utf-8"))
                        parse_and_store_team_environment(tx_conn, t_raw, league_raw=None)
                    except Exception:
                        continue

            ok_matches = 0
            ok_team_rows = 0
            scanned = 0
            for mf in rstore.list_match_files():
                scanned += 1
                try:
                    m_json = json.loads(mf.read_text(encoding="utf-8"))
                    n_sides = parse_and_store_match_both_teams(tx_conn, m_json)
                    if n_sides > 0:
                        ok_matches += 1
                        ok_team_rows += n_sides
                except Exception as e:
                    logger.warning("Offline corpus rebuild skipped %s: %s", mf.name, e)
            StorageFacade(tx_conn).players.canonicalize_player_names()

        store = StorageFacade(db.conn)
        fp = db.touch_data_version(f"corpus_{cfg.get('fotmob_league_slug', 'default')}")
        res = {
            "mode": "offline_corpus_rebuild",
            "corpus_db": str(target_db),
            "raw_matches_scanned": scanned,
            "unique_matches_stored": ok_matches,
            "team_match_contexts": ok_team_rows,
            "baselines_stored": b_cnt,
            "player_appearances": store.players.count_played_rows(),
            "fingerprint": fp,
        }
    logger.info("Offline corpus DB rebuild complete: %s", res)
    return res


def rebuild_opponent_dbs_from_raw(
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """Pure offline rebuild for all existing `database/duckdb/opponents/opp_<id>.duckdb` files from L1 RawStore."""
    rstore = raw_store if raw_store is not None else RawStore()
    opp_dir = get_database_root() / "duckdb" / "opponents"
    rebuilt: list[Dict[str, Any]] = []
    if not opp_dir.exists():
        return {"mode": "offline_opponents_rebuild", "opponents_rebuilt": 0, "details": []}

    match_files = rstore.list_match_files()
    parsed_cache: list[tuple[int, int, Dict[str, Any]]] = []
    for mf in match_files:
        try:
            m_json = json.loads(mf.read_text(encoding="utf-8"))
            gen = m_json.get("general") or {}
            hid = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
            aid = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
            parsed_cache.append((hid, aid, m_json))
        except Exception:
            continue

    for db_file in sorted(opp_dir.glob("opp_*.duckdb")):
        stem = db_file.stem
        try:
            opp_id = int(stem.replace("opp_", ""))
        except ValueError:
            continue
        ok = 0
        env_cnt = {"standings_rows": 0, "schedule_horizon_rows": 0}
        with DuckDBClient(db_file) as db:
            with db.transaction() as tx_conn:
                t_raw = rstore.load_team(opp_id)
                if t_raw is not None:
                    env_cnt = parse_and_store_team_environment(tx_conn, t_raw, team_id_override=opp_id)
                for hid, aid, m_json in parsed_cache:
                    if opp_id in (hid, aid):
                        if parse_and_store_match(tx_conn, m_json, opp_id, write_primary_table=True, write_shots=True):
                            ok += 1
                StorageFacade(tx_conn).players.canonicalize_player_names()
            fp = db.touch_data_version(f"opp_{opp_id}")
        rebuilt.append(
            {
                "opponent_id": opp_id,
                "db_path": str(db_file),
                "matches_stored": ok,
                "environment_stored": env_cnt,
                "fingerprint": fp,
            }
        )
    res = {"mode": "offline_opponents_rebuild", "opponents_rebuilt": len(rebuilt), "details": rebuilt}
    logger.info("Offline opponent DBs rebuild complete: count=%d", len(rebuilt))
    return res


def sync_opponent_recent_data(
    opponent_id: int,
    opponent_name: str = "",
    limit: int = 8,
    min_matches: int = 3,
    ensure_match_id: Optional[int] = None,
    before_utc: Optional[datetime] = None,
    headed: bool = False,
    opponent_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
    allow_network: bool = True,
) -> Dict[str, Any]:
    """
    Ensure reusable opponent DuckDB (`database/duckdb/opponents/opp_<id>.duckdb`) contains
    fine-grained recent match contexts, shotmaps, tactical meta, substitutions, standings/schedule,
    player stats, and unavailable lists.
    """
    opp_id = int(opponent_id)
    if opp_id <= 0:
        return {"status": "invalid_opponent_id", "opponent_id": opp_id, "matches_stored": 0, "fetched_new": 0}

    target_db = Path(opponent_db_path) if opponent_db_path is not None else get_opponent_db_path(opp_id)
    rstore = raw_store if raw_store is not None else RawStore()
    cut = before_utc.replace(tzinfo=None) if before_utc is not None else None

    def _inspect_db(conn) -> tuple[int, bool, bool, bool]:
        st = StorageFacade(conn)
        ctx = st.matches.get_team_recent_contexts(opp_id, limit=max(limit, min_matches), before_utc=cut)
        n_ctx = int(len(ctx))
        has_ensured = True
        if ensure_match_id:
            mp = st.players.get_match_players(int(ensure_match_id), team_id=opp_id, only_played=True)
            has_ensured = not mp.empty
        n_tm = st.tactical.count_team_tactical_meta(opp_id)
        has_tact = n_ctx == 0 or n_tm >= min(n_ctx, min_matches)
        has_standings = st.environment.count_team_standings(opp_id) > 0
        return n_ctx, has_ensured, has_tact, has_standings

    # Step 1: Hydrate offline from L1 RawStore (including V3.2 tactical_meta & standings backfill)
    offline_added = 0
    with DuckDBClient(target_db) as db:
        cur_n, has_ensured, has_tact, has_standings = _inspect_db(db.conn)
        cached_team_raw = rstore.load_team(opp_id)
        needs_env_hydrate = (not has_standings) and (cached_team_raw is not None)
        needs_match_hydrate = (cur_n < min_matches) or (not has_ensured) or (not has_tact)

        if needs_match_hydrate or needs_env_hydrate:
            with db.transaction() as tx_conn:
                if needs_env_hydrate and cached_team_raw is not None:
                    parse_and_store_team_environment(tx_conn, cached_team_raw, team_id_override=opp_id)
                if ensure_match_id and (not has_ensured or not has_tact):
                    raw_em = rstore.load_match(int(ensure_match_id))
                    if raw_em and parse_and_store_match(tx_conn, raw_em, opp_id, write_primary_table=True, write_shots=True):
                        offline_added += 1
                if cur_n + offline_added < min_matches or not has_tact:
                    for mf in rstore.list_match_files():
                        try:
                            m_json = json.loads(mf.read_text(encoding="utf-8"))
                            gen = m_json.get("general") or {}
                            hid = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
                            aid = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
                            if opp_id in (hid, aid):
                                if parse_and_store_match(tx_conn, m_json, opp_id, write_primary_table=True, write_shots=True):
                                    offline_added += 1
                        except Exception:
                            continue
                StorageFacade(tx_conn).players.canonicalize_player_names()
            if offline_added > 0 or needs_env_hydrate:
                db.touch_data_version(f"opp_{opp_id}")
            cur_n, has_ensured, has_tact, has_standings = _inspect_db(db.conn)

        if cur_n >= min_matches and has_ensured and has_tact and (has_standings or cached_team_raw is None):
            return {
                "status": "local_ready",
                "opponent_id": opp_id,
                "opponent_name": opponent_name,
                "db_path": str(target_db),
                "matches_available": cur_n,
                "offline_hydrated": offline_added,
                "fetched_new": 0,
            }

        if not allow_network or os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip() in ("1", "true", "yes"):
            return {
                "status": "offline_skipped",
                "opponent_id": opp_id,
                "opponent_name": opponent_name,
                "db_path": str(target_db),
                "matches_available": cur_n,
                "offline_hydrated": offline_added,
                "fetched_new": 0,
            }

        # Step 2: Automatic network fetch via FotMobFetcher
        slug = "".join(ch if ch.isalnum() else "-" for ch in str(opponent_name or "team").lower()).strip("-") or "team"
        fetched_new = 0
        try:
            logger.info(
                "Auto-fetching opponent recent matches for %s (opp_id=%d, local=%d < %d)...",
                opponent_name or opp_id,
                opp_id,
                cur_n,
                min_matches,
            )
            with FotMobFetcher(headless=not headed, raw_store=rstore) as fetcher:
                t_raw = rstore.load_team(opp_id, ttl_seconds=21600)
                if t_raw is None:
                    t_raw = fetcher.fetch_team_overview(opp_id, slug)
                opp_lg_raw = None
                opp_lid = _to_int(((t_raw or {}).get("details") or {}).get("primaryLeagueId"), 0)
                opp_lname = str(((t_raw or {}).get("details") or {}).get("primaryLeagueName") or "")
                if opp_lid > 0:
                    opp_lg_slug = "".join(ch if ch.isalnum() else "-" for ch in opp_lname.lower()).strip("-") or f"league-{opp_lid}"
                    opp_lg_raw = rstore.load_league(opp_lid, ttl_seconds=21600)
                    if opp_lg_raw is None:
                        try:
                            opp_lg_raw = fetcher.fetch_league_table(opp_lid, opp_lg_slug)
                        except Exception as lg_err:
                            logger.warning("Could not fetch opponent domestic league %d: %s", opp_lid, lg_err)
                fin, _ = extract_fixtures(t_raw)
                comp_fin = [
                    fx for fx in fin
                    if "friendl" not in str((fx.get("tournament") or {}).get("name") or "").lower()
                ]
                if cut is not None:
                    filtered = []
                    for fx in comp_fin:
                        ko_dt = _parse_utc((fx.get("status") or {}).get("utcTime"))
                        if ko_dt is not None and ko_dt <= cut:
                            filtered.append(fx)
                    if filtered:
                        comp_fin = filtered
                target_fx = comp_fin[-limit:]
                seen_mids = set()
                with db.transaction() as tx_conn:
                    if opp_lg_raw is not None:
                        parse_and_store_league_baselines(
                            tx_conn,
                            opp_lg_raw,
                            {"fotmob_league_id": opp_lid, "bayesian_k": 5.0, "league_prior_npxg": 1.32, "league_prior_npxga": 1.32},
                        )
                    if t_raw is not None or opp_lg_raw is not None:
                        parse_and_store_team_environment(tx_conn, t_raw, league_raw=opp_lg_raw, team_id_override=opp_id)
                    for fx in target_fx:
                        mid = _to_int(fx.get("id"), 0)
                        if mid <= 0 or mid in seen_mids:
                            continue
                        seen_mids.add(mid)
                        raw_m = fetcher.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                        if raw_m and parse_and_store_match(tx_conn, raw_m, opp_id, write_primary_table=True, write_shots=True):
                            fetched_new += 1
                    if ensure_match_id and int(ensure_match_id) not in seen_mids:
                        raw_em = fetcher.fetch_match_details(int(ensure_match_id))
                        if raw_em and parse_and_store_match(tx_conn, raw_em, opp_id, write_primary_table=True, write_shots=True):
                            fetched_new += 1
                    StorageFacade(tx_conn).players.canonicalize_player_names()
            if fetched_new > 0 or t_raw is not None:
                db.touch_data_version(f"opp_{opp_id}")
            cur_n, has_ensured, has_tact, has_standings = _inspect_db(db.conn)
            return {
                "status": "synced",
                "opponent_id": opp_id,
                "opponent_name": opponent_name,
                "db_path": str(target_db),
                "matches_available": cur_n,
                "offline_hydrated": offline_added,
                "fetched_new": fetched_new,
            }
        except Exception as e:
            logger.warning("Auto-fetch for opponent %s (opp_id=%d) failed gracefully: %s", opponent_name, opp_id, e)
            return {
                "status": "network_error",
                "error": str(e),
                "opponent_id": opp_id,
                "opponent_name": opponent_name,
                "db_path": str(target_db),
                "matches_available": cur_n,
                "offline_hydrated": offline_added,
                "fetched_new": fetched_new,
            }


def get_lake_status(lake_db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect current coverage of the persistent V4.0 Master Historical Lakehouse."""
    target = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    if not target.exists():
        return {"exists": False, "lake_db": str(target), "summary": {}}
    with DuckDBClient(target) as db:
        st = StorageFacade(db.conn)
        return {
            "exists": True,
            "lake_db": str(target),
            "size_bytes": target.stat().st_size,
            "fingerprint": st.fingerprint(),
            "summary": st.lake.summary(),
        }


def rebuild_lake_from_raw(
    cfg: Optional[Dict[str, Any]] = None,
    lake_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """
    Pure offline rebuild of the persistent Master Historical Lakehouse (`historical_lake.duckdb`)
    from archived L1 RawStore (zero Playwright / zero network).
    """
    target = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    rstore = raw_store if raw_store is not None else RawStore()

    with DuckDBClient(target) as db:
        with db.transaction() as tx_conn:
            b_cnt = 0
            for lf in rstore.list_league_files():
                try:
                    lg_raw = json.loads(lf.read_text(encoding="utf-8"))
                    eff_lg_cfg = cfg
                    if eff_lg_cfg is None:
                        from src.common.config import load_reference_league_priors
                        priors_doc = load_reference_league_priors()
                        def_p = dict(priors_doc.get("default") or {})
                        lg_id_parsed = _to_int((lg_raw.get("details") or {}).get("id"), 0)
                        if lg_id_parsed <= 0:
                            m_lid = re.search(r"(\d+)", lf.stem)
                            lg_id_parsed = int(m_lid.group(1)) if m_lid else 0
                        eff_lg_cfg = {
                            "fotmob_league_id": lg_id_parsed,
                            "bayesian_k": int(def_p.get("bayesian_k", 5)),
                            "league_prior_npxg": float(def_p.get("league_prior_npxg", 1.32)),
                            "league_prior_npxga": float(def_p.get("league_prior_npxga", 1.32)),
                        }
                    b_cnt += parse_and_store_league_baselines(tx_conn, lg_raw, eff_lg_cfg)
                    parse_and_store_team_environment(tx_conn, None, league_raw=lg_raw)
                except Exception as e:
                    logger.warning("Lake rebuild skipped league file %s: %s", lf.name, e)

            for tf in sorted(rstore.fotmob_teams_dir.glob("team_*.json")):
                try:
                    t_raw = json.loads(tf.read_text(encoding="utf-8"))
                    parse_and_store_team_environment(tx_conn, t_raw)
                except Exception as e:
                    logger.warning("Lake rebuild skipped team file %s: %s", tf.name, e)

            ok_matches, ok_sides, scanned = 0, 0, 0
            for mf in rstore.list_match_files():
                scanned += 1
                try:
                    m_raw = json.loads(mf.read_text(encoding="utf-8"))
                    n_s = parse_and_store_match_for_lake(tx_conn, m_raw)
                    if n_s > 0:
                        ok_matches += 1
                        ok_sides += n_s
                except Exception as e:
                    logger.warning("Lake rebuild skipped match %s: %s", mf.name, e)

            summary = StorageFacade(tx_conn).lake.refresh_master_dimensions_from_facts()
            StorageFacade(tx_conn).players.canonicalize_player_names()
        fp = db.touch_data_version("master_historical_lake")

    res = {
        "mode": "offline_lake_rebuild",
        "lake_db": str(target),
        "raw_matches_scanned": scanned,
        "unique_matches_stored": ok_matches,
        "team_match_sides": ok_sides,
        "baselines_stored": b_cnt,
        "fingerprint": fp,
        "summary": summary,
    }
    logger.info("Offline master lake rebuild complete: %s", res)
    return res


def sync_league_season_to_lake(
    cfg: Dict[str, Any],
    league_id: Optional[int] = None,
    league_slug: Optional[str] = None,
    teams_limit: int = 20,
    matches_per_team: Optional[int] = None,
    competition_only: bool = True,
    season_only: bool = True,
    allow_network: bool = True,
    headed: bool = False,
    lake_db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    mirror_to_corpus: bool = True,
    mirror_to_team_db: bool = True,
    team_db_path: Optional[Path] = None,
    raw_store: Optional[RawStore] = None,
) -> Dict[str, Any]:
    """
    Read-Through + Write-Through long-term historical ingestion for Engine 4 & all engines.
    1) Checks `historical_lake.duckdb` (`meta_ingestion_registry`) -> 0 network for already-ingested matches.
    2) Hydrates missing matches offline from L1 `RawStore` -> 0 network for archived JSONs.
    3) Incrementally fetches ONLY genuinely missing fixtures/matches via FotMobFetcher when `allow_network=True`.
    4) Materializes reusable `dim_players_master`, `dim_coaches_master`, `fact_coach_tenure_history`,
       `fact_standings_history`, and optionally mirrors to `corpus/<league>.duckdb` and `teams/<team>.duckdb`.
    """
    lg_id = int(league_id or cfg["fotmob_league_id"])
    lg_slug = str(league_slug or cfg.get("fotmob_league_slug") or f"league-{lg_id}")
    target_lake = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    rstore = raw_store if raw_store is not None else RawStore()
    offline_env = os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    net_ok = bool(allow_network) and not offline_env

    eff_cfg = dict(cfg)
    eff_cfg["fotmob_league_id"] = lg_id
    eff_cfg["fotmob_league_slug"] = lg_slug

    reused_from_lake = 0
    hydrated_from_raw = 0
    fetched_new_network = 0
    failed_matches = 0
    selected_teams: list[Dict[str, Any]] = []
    unique_fixtures: Dict[int, Dict[str, Any]] = {}
    league_raw: Optional[Dict[str, Any]] = None
    team_raws: Dict[int, Dict[str, Any]] = {}

    with DuckDBClient(target_lake) as lake_db:
        existing_mids = StorageFacade(lake_db.conn).lake.get_ingested_match_ids(min_parser_version=PARSER_VERSION)

        # Step 1: Load or fetch league overview + teams + league-wide fixtures
        league_raw = rstore.load_league(lg_id, ttl_seconds=21600 if net_ok else None)
        fetcher_ctx = None
        if league_raw is None and net_ok:
            fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
            fetcher_ctx.__enter__()
            league_raw = fetcher_ctx.fetch_league_table(lg_id, lg_slug)

        try:
            if league_raw is not None:
                selected_teams = extract_league_teams(league_raw)[: max(int(teams_limit), 1)]
                for fx in extract_league_finished_matches(league_raw):
                    mid = _to_int(fx.get("id"), 0)
                    if mid > 0:
                        unique_fixtures[mid] = fx

            # Step 2: Load/fetch team overviews so schedule horizon, standings & primary upcoming fixture cover ALL league teams
            primary_tid_opt = int(cfg["fotmob_team_id"]) if cfg.get("fotmob_team_id") else None
            existing_horizon_tids = StorageFacade(lake_db.conn).environment.get_schedule_horizon_team_ids()
            need_all_team_overviews = (
                (not unique_fixtures)
                or (not competition_only)
                or (not season_only)
                or bool(matches_per_team)
                or len(unique_fixtures) < len(selected_teams) * 5
            )
            if selected_teams:
                for idx, tinfo in enumerate(selected_teams, 1):
                    t_id = int(tinfo["team_id"])
                    t_raw = rstore.load_team(t_id, ttl_seconds=21600 if net_ok else None)
                    missing_horizon = t_id not in existing_horizon_tids
                    should_fetch_team = (
                        need_all_team_overviews
                        or missing_horizon
                        or (primary_tid_opt is not None and t_id == primary_tid_opt)
                    )
                    if t_raw is None and net_ok and should_fetch_team:
                        if fetcher_ctx is None:
                            fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                            fetcher_ctx.__enter__()
                        try:
                            t_raw = fetcher_ctx.fetch_team_overview(t_id, tinfo["slug"])
                        except Exception as e:
                            logger.warning("Lake sync skipped team overview %s (%s): %s", tinfo["name"], t_id, e)
                    # Always fall back to existing local raw JSON rather than discarding valid schedule_horizon on TTL expiry
                    if t_raw is None:
                        t_raw = rstore.load_team(t_id, ttl_seconds=None)
                    if t_raw is None:
                        continue
                    team_raws[t_id] = t_raw
                    if need_all_team_overviews or not unique_fixtures:
                        fin, _ = extract_fixtures(t_raw)
                        for fx in fin:
                            tour = fx.get("tournament") or {}
                            cname = str(tour.get("name") or "").lower()
                            if "friendl" in cname:
                                continue
                            if competition_only:
                                cid = _canonical_competition_id(tour)
                                slug_token = lg_slug.replace("-", " ").lower()
                                if cid != lg_id and slug_token not in cname:
                                    continue
                            mid = _to_int(fx.get("id"), 0)
                            if mid > 0 and mid not in unique_fixtures:
                                unique_fixtures[mid] = fx
            elif primary_tid_opt is not None:
                t_raw = rstore.load_team(primary_tid_opt, ttl_seconds=21600 if net_ok else None)
                if t_raw is None and net_ok:
                    if fetcher_ctx is None:
                        fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                        fetcher_ctx.__enter__()
                    try:
                        t_raw = fetcher_ctx.fetch_team_overview(primary_tid_opt, str(cfg.get("fotmob_team_slug") or "team"))
                    except Exception as e:
                        logger.warning("Lake sync skipped primary team overview (%s): %s", primary_tid_opt, e)
                if t_raw is not None:
                    team_raws[primary_tid_opt] = t_raw

            # Filter per-team match cap if specified without season_only
            ordered_fx = sorted(
                unique_fixtures.values(),
                key=lambda x: str((x.get("status") or {}).get("utcTime") or ""),
            )
            if matches_per_team and not season_only and ordered_fx:
                per_team_counts: Dict[int, int] = {}
                kept: list[Dict[str, Any]] = []
                for fx in reversed(ordered_fx):
                    hid = _to_int((fx.get("home") or {}).get("id"), 0)
                    aid = _to_int((fx.get("away") or {}).get("id"), 0)
                    if (hid > 0 and per_team_counts.get(hid, 0) < int(matches_per_team)) or (
                        aid > 0 and per_team_counts.get(aid, 0) < int(matches_per_team)
                    ):
                        kept.append(fx)
                        if hid > 0:
                            per_team_counts[hid] = per_team_counts.get(hid, 0) + 1
                        if aid > 0:
                            per_team_counts[aid] = per_team_counts.get(aid, 0) + 1
                ordered_fx = list(reversed(kept))

            # Fallback to all raw matches if offline and league_raw had no fixtures list
            if not ordered_fx and not net_ok:
                for mf in rstore.list_match_files():
                    try:
                        m_raw = json.loads(mf.read_text(encoding="utf-8"))
                        gen = m_raw.get("general") or {}
                        mid = _to_int(gen.get("matchId"), 0)
                        cid = _canonical_competition_id(gen)
                        if mid > 0 and (not competition_only or cid == lg_id or lg_slug.replace("-", " ") in str(gen.get("leagueName", "")).lower()):
                            ordered_fx.append({"id": mid, "pageUrl": None})
                    except Exception:
                        continue

            logger.info(
                "Master lake sync plan: league=%s(%d) teams=%d target_matches=%d already_in_lake=%d",
                lg_slug,
                lg_id,
                len(selected_teams),
                len(ordered_fx),
                len(existing_mids),
            )

            # Step 3: Store baselines & team environments into Master Lake
            with lake_db.transaction() as tx_conn:
                if league_raw is not None:
                    parse_and_store_league_baselines(tx_conn, league_raw, eff_cfg)
                    parse_and_store_team_environment(tx_conn, None, league_raw=league_raw)
                for t_id, t_raw in team_raws.items():
                    parse_and_store_team_environment(tx_conn, t_raw, league_raw=None, team_id_override=t_id)

            # Step 4: Read-Through ingest (Lake hit -> L1 Raw hit -> Incremental Network fetch)
            newly_ingested_jsons: list[Dict[str, Any]] = []
            for idx, fx in enumerate(ordered_fx, 1):
                mid = _to_int(fx.get("id"), 0)
                if mid <= 0:
                    continue
                if mid in existing_mids:
                    reused_from_lake += 1
                    continue
                raw_m = rstore.load_match(mid)
                from_network = False
                if raw_m is None and net_ok:
                    if fetcher_ctx is None:
                        fetcher_ctx = FotMobFetcher(headless=not headed, raw_store=rstore)
                        fetcher_ctx.__enter__()
                    raw_m = fetcher_ctx.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                    from_network = raw_m is not None
                if raw_m is None:
                    failed_matches += 1
                    continue

                with lake_db.transaction() as tx_conn:
                    n_s = parse_and_store_match_for_lake(tx_conn, raw_m)
                if n_s > 0:
                    existing_mids.add(mid)
                    newly_ingested_jsons.append(raw_m)
                    if from_network:
                        fetched_new_network += 1
                    else:
                        hydrated_from_raw += 1
                else:
                    failed_matches += 1

                if idx % 25 == 0 or idx == len(ordered_fx):
                    logger.info(
                        "Lake sync progress %d/%d (reused_lake=%d, hydrated_raw=%d, fetched_net=%d, failed=%d)",
                        idx,
                        len(ordered_fx),
                        reused_from_lake,
                        hydrated_from_raw,
                        fetched_new_network,
                        failed_matches,
                    )

            with lake_db.transaction() as tx_conn:
                lake_summary = StorageFacade(tx_conn).lake.refresh_master_dimensions_from_facts()
                StorageFacade(tx_conn).players.canonicalize_player_names()
            lake_fp = lake_db.touch_data_version(f"master_lake_{lg_slug}")
        finally:
            if fetcher_ctx is not None:
                fetcher_ctx.__exit__(None, None, None)

    # Step 5: Incremental mirror into league corpus DB & primary team DB for seamless V3.2/V4.0 cross-reuse
    target_corpus = (
        Path(corpus_db_path) if corpus_db_path is not None else get_corpus_db_path(lg_slug, for_write=True)
    )
    if mirror_to_corpus:
        with DuckDBClient(target_corpus) as c_db:
            existing_c_df = StorageFacade(c_db.conn).matches.get_all_valid_contexts()
            existing_c_mids = (
                set(int(x) for x in existing_c_df["match_id"].dropna().unique())
                if not existing_c_df.empty
                else set()
            )
            missing_c_fx = [fx for fx in ordered_fx if _to_int(fx.get("id"), 0) not in existing_c_mids]
            if missing_c_fx or fetched_new_network > 0 or hydrated_from_raw > 0 or not existing_c_mids:
                with c_db.transaction() as tx_c:
                    if league_raw is not None:
                        parse_and_store_league_baselines(tx_c, league_raw, eff_cfg)
                        parse_and_store_team_environment(tx_c, None, league_raw=league_raw)
                    for t_id, t_raw in team_raws.items():
                        parse_and_store_team_environment(tx_c, t_raw, league_raw=None, team_id_override=t_id)
                    for fx in missing_c_fx:
                        mid = _to_int(fx.get("id"), 0)
                        raw_m = rstore.load_match(mid) if mid > 0 else None
                        if raw_m is not None:
                            parse_and_store_match_both_teams(tx_c, raw_m)
                    StorageFacade(tx_c).players.canonicalize_player_names()
                c_db.touch_data_version(f"corpus_{lg_slug}")

    if mirror_to_team_db and cfg.get("fotmob_team_id"):
        primary_tid = int(cfg["fotmob_team_id"])
        t_db_path = Path(team_db_path) if team_db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)
        with DuckDBClient(t_db_path) as t_db:
            existing_t_df = StorageFacade(t_db.conn).matches.get_team_matches(primary_tid, ascending=True)
            existing_t_mids = (
                set(int(x) for x in existing_t_df["match_id"].dropna().unique())
                if not existing_t_df.empty
                else set()
            )
            missing_t_fx = [fx for fx in ordered_fx if _to_int(fx.get("id"), 0) not in existing_t_mids]
            if missing_t_fx or fetched_new_network > 0 or hydrated_from_raw > 0 or not existing_t_mids:
                with t_db.transaction() as tx_t:
                    if league_raw is not None:
                        parse_and_store_league_baselines(tx_t, league_raw, eff_cfg)
                        parse_and_store_team_environment(tx_t, None, league_raw=league_raw)
                    if primary_tid in team_raws:
                        parse_and_store_team_environment(tx_t, team_raws[primary_tid], league_raw=league_raw, team_id_override=primary_tid)
                        _, nxt = extract_fixtures(team_raws[primary_tid])
                        if nxt:
                            h_id = _to_int(nxt.get("home", {}).get("id"), 0)
                            a_id = _to_int(nxt.get("away", {}).get("id"), 0)
                            opp_id = a_id if h_id == primary_tid else h_id
                            opp_last_ko = None
                            if opp_id in team_raws:
                                opp_fin, _ = extract_fixtures(team_raws[opp_id])
                                if opp_fin:
                                    opp_last_ko = _parse_utc(opp_fin[-1].get("status", {}).get("utcTime"))
                            _store_upcoming_from_fixture(tx_t, primary_tid, nxt, opp_last_ko)
                    for fx in missing_t_fx:
                        mid = _to_int(fx.get("id"), 0)
                        raw_m = rstore.load_match(mid) if mid > 0 else None
                        if raw_m is not None:
                            gen = raw_m.get("general") or {}
                            hid = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
                            aid = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
                            if primary_tid in (hid, aid):
                                parse_and_store_match(tx_t, raw_m, primary_tid, write_primary_table=True, write_shots=True)
                    StorageFacade(tx_t).players.canonicalize_player_names()
                t_db.touch_data_version(f"team_{cfg['team_key']}")

    return {
        "lake_db": str(target_lake),
        "corpus_db": str(target_corpus) if mirror_to_corpus else None,
        "league_id": lg_id,
        "league_slug": lg_slug,
        "competition_only": competition_only,
        "season_only": season_only,
        "teams_found": len(selected_teams),
        "target_matches": len(ordered_fx),
        "reused_from_lake": reused_from_lake,
        "hydrated_from_raw": hydrated_from_raw,
        "fetched_new_network": fetched_new_network,
        "failed_matches": failed_matches,
        "lake_fingerprint": lake_fp,
        "lake_summary": lake_summary,
    }

