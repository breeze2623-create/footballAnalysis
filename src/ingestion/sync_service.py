from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from src.common.logging_setup import get_logger
from src.common.paths import get_corpus_db_path, get_database_root, get_opponent_db_path, get_team_db_path
from src.ingestion.fotmob_client import FotMobFetcher
from src.ingestion.fotmob_parser import (
    _parse_utc,
    _to_int,
    extract_fixtures,
    extract_league_teams,
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_both_teams,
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
                    parse_and_store_team_environment(db.conn, t_raw, league_raw=lg_raw, team_id_override=t_id)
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
                        parse_and_store_team_environment(tx_conn, t_raw, league_raw=lg_raw)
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
                    if t_raw is not None:
                        parse_and_store_team_environment(tx_conn, t_raw, team_id_override=opp_id)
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

