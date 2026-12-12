from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.app.match_intel import (
    build_opponent_profile,
    build_post_match_player_evaluation,
    build_post_match_tactical_review,
    build_pre_match_player_dossier,
    build_pre_match_tactical_matchup,
    compute_scoreline_forecast,
    synthesize_post_match_commentary,
    synthesize_pre_match_commentary,
)
from src.app.radar.match_model import build_post_match_review, build_pre_match_preview
from src.app.radar.profile_builder import build_all_radar_outputs
from src.app.rendering.charts_service import (
    generate_all_charts,
    generate_preview_charts,
    generate_review_charts,
)
from src.app.rendering.html_renderer import (
    render_html_report,
    render_match_preview_html,
    render_match_review_html,
)
from src.app.rendering.markdown_renderer import (
    render_fatigue_backtest_markdown,
    render_markdown_report,
    render_match_preview_markdown,
    render_match_review_markdown,
    render_tactical_backtest_markdown,
)
from src.common.logging_setup import get_logger
from src.common.paths import (
    get_charts_dir,
    get_corpus_db_path,
    get_opponent_db_path,
    get_output_dir,
    get_team_db_path,
)
from src.contracts.engine_protocol import TacticalOverrides
from src.contracts.schemas import SCHEMA_VERSION
from src.engine.facade import QuantEngineFacade, apply_engine1_prior_to_cfg, resolve_engine_params
from src.ingestion.sync_service import sync_league_corpus, sync_opponent_recent_data
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.causal_view import compute_causal_opponent_baselines, create_causal_point_in_time_conn
from src.storage.duckdb_client import DuckDBClient, resolve_runtime_corpus_db_path
from src.storage.repositories import StorageFacade
from src.storage.snapshot_store import PreMatchSnapshotStore

logger = get_logger("app.services.analysis")


def _resolve_db_paths(
    cfg: Dict[str, Any],
    db_path: Optional[Path],
    corpus_db_path: Optional[Path],
) -> tuple[Path, Optional[Path]]:
    target_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=False)
    target_corpus: Optional[Path] = None
    if corpus_db_path is not None and Path(corpus_db_path).exists():
        target_corpus = Path(corpus_db_path)
    elif db_path is None:
        target_corpus = resolve_runtime_corpus_db_path(cfg, explicit_corpus_path=corpus_db_path)
    return target_db, target_corpus


def _ensure_online_corpus_db(
    cfg: Dict[str, Any],
    db_path: Optional[Path],
    corpus_db_path: Optional[Path],
    auto_sync_corpus: bool = True,
    min_corpus_matches: int = 40,
) -> Optional[Path]:
    """
    Enforce online multi-team league corpus for production model training & backtesting.
    Isolated unit tests passing an explicit synthetic `db_path` are unaffected; production CLI runs
    require a populated online league corpus (or master historical lake) and auto-sync when missing.
    """
    if corpus_db_path is not None and Path(corpus_db_path).exists():
        return Path(corpus_db_path)
    if db_path is not None:
        return None  # Explicit synthetic/local test DB override

    resolved = resolve_runtime_corpus_db_path(cfg, explicit_corpus_path=corpus_db_path)
    corpus_ok = False
    if resolved is not None and resolved.exists():
        try:
            with DuckDBClient(resolved) as cdb:
                n_m = len(StorageFacade(cdb.conn).matches.get_all_valid_contexts())
                corpus_ok = n_m >= min_corpus_matches
        except Exception:
            corpus_ok = False
    if corpus_ok and resolved is not None:
        return resolved

    default_corpus = resolved if resolved is not None else get_corpus_db_path(cfg.get("fotmob_league_slug"), for_write=False)
    offline_env = os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    if offline_env and default_corpus.exists():
        return default_corpus
    if auto_sync_corpus and not offline_env:
        logger.info(
            "Online league corpus missing or incomplete (%s); syncing full league corpus online before training/backtest...",
            default_corpus,
        )
        sync_league_corpus(cfg, teams_limit=20, matches_per_team=15)
        refreshed = resolve_runtime_corpus_db_path(cfg)
        if refreshed is not None and refreshed.exists():
            return refreshed

    raise RuntimeError(
        f"Online multi-team league corpus is required for production model training/backtest, "
        f"but '{default_corpus}' is missing or has < {min_corpus_matches} matches. "
        f"Run `./scripts/run_agent.sh sync-corpus --team {cfg['team_key']}` first."
    )


def _should_use_disk_cache(db_path: Optional[Path], use_cache: Optional[bool]) -> bool:
    if use_cache is not None:
        return bool(use_cache)
    return db_path is None or bool(os.environ.get("FOOTBALL_QUANT_DATA_DIR"))


def _should_use_disk_opponent_db(
    cfg: Dict[str, Any],
    db_path: Optional[Path],
    use_disk_opponent_db: Optional[bool] = None,
) -> bool:
    """Decouple L2 reusable opponent DB discovery (`opponents/opp_<id>.duckdb`) from L3/L4 `use_cache` toggle."""
    if use_disk_opponent_db is not None:
        return bool(use_disk_opponent_db)
    if db_path is None or bool(os.environ.get("FOOTBALL_QUANT_DATA_DIR")):
        return True
    try:
        return Path(db_path).resolve() == get_team_db_path(cfg["team_key"], for_write=False).resolve()
    except Exception:
        return False


def _merge_opponent_baselines(team_conn, opp_conn=None, corpus_conn=None) -> Dict[int, Dict[str, Any]]:
    """Merge `dim_opponent_baselines` across team, opponent (cross-league!), and corpus/lake DBs matching Coordinator Pass 2."""
    merged: Dict[int, Dict[str, Any]] = {}
    if team_conn is not None:
        try:
            merged.update(StorageFacade(team_conn).baselines.get_opponent_map())
        except Exception:
            pass
    for extra in (opp_conn, corpus_conn):
        if extra is None or extra is team_conn:
            continue
        try:
            for k_oid, v_info in StorageFacade(extra).baselines.get_opponent_map().items():
                merged.setdefault(int(k_oid), v_info)
        except Exception:
            continue
    return merged


def _resolve_auto_fetch(db_path: Optional[Path], auto_fetch_opponent: Optional[bool]) -> bool:
    if os.environ.get("FOOTBALL_QUANT_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False
    if auto_fetch_opponent is not None:
        return bool(auto_fetch_opponent)
    # Default True in normal CLI/production runs (Mandatory Bidirectional Mode);
    # when an isolated synthetic db_path is passed directly by unit tests without explicit opt-in, stay offline.
    return db_path is None


def _count_local_opponent_matches(
    conn,
    opp_id: int,
    before_utc: Optional[datetime],
    ensure_match_id: Optional[int],
    limit: int = 8,
) -> Tuple[int, bool, bool]:
    if conn is None or opp_id <= 0:
        return 0, False, False
    try:
        st = StorageFacade(conn)
        df = st.matches.get_team_recent_contexts(opp_id, limit=limit, before_utc=before_utc)
        has_em = True
        if ensure_match_id:
            mp = st.players.get_match_players(int(ensure_match_id), team_id=opp_id, only_played=True)
            has_em = not mp.empty
        has_tact = st.tactical.count_team_tactical_meta(opp_id) > 0
        return int(len(df)), has_em, has_tact
    except Exception:
        return 0, False, False


def _prepare_opponent_connection(
    opp_id: Optional[int],
    opp_name: str,
    team_conn,
    corpus_conn,
    before_utc: Optional[datetime],
    ensure_match_id: Optional[int],
    allow_network: bool,
    disk_enabled: bool,
    min_matches: int = 3,
) -> Tuple[Optional[DuckDBClient], Dict[str, Any]]:
    """
    Ensure bidirectional opponent data is ready BEFORE running Engine 3 and App enrichment.
    1) Checks local corpus DB, team DB, and reusable opponent DB (`database/duckdb/opponents/opp_<id>.duckdb`)
       including V3.2 `fact_match_tactical_meta` coverage.
    2) If insufficient (< min_matches, missing reviewed match opponent lineup, or stale without tactical meta
       in disk/network mode), calls `sync_opponent_recent_data` (hydrates offline from RawStore first, then
       auto-fetches from FotMob if `allow_network=True`).
    """
    if not opp_id or int(opp_id) <= 0:
        return None, {"status": "no_opponent_id"}

    oid = int(opp_id)
    corp_n, corp_em, corp_tact = _count_local_opponent_matches(corpus_conn, oid, before_utc, ensure_match_id)
    team_n, team_em, team_tact = _count_local_opponent_matches(team_conn, oid, before_utc, ensure_match_id)

    opp_db_path = get_opponent_db_path(oid) if disk_enabled else None
    opp_client: Optional[DuckDBClient] = None
    opp_n, opp_em, opp_tact = 0, False, False
    if opp_db_path is not None and opp_db_path.exists():
        opp_client = DuckDBClient(opp_db_path)
        opp_n, opp_em, opp_tact = _count_local_opponent_matches(opp_client.conn, oid, before_utc, ensure_match_id)

    best_n = max(corp_n, team_n, opp_n)
    best_em = corp_em or team_em or opp_em
    best_tact = corp_tact or team_tact or opp_tact
    # Require tactical meta hydration in live disk mode; allow synthetic unit test DBs (disk_enabled=False) without it
    tact_satisfied = best_tact or (not disk_enabled)
    if best_n >= min_matches and best_em and tact_satisfied:
        return opp_client, {
            "status": "local_ready",
            "local_matches_found": best_n,
            "has_tactical_meta": best_tact,
            "fetched_new": 0,
        }

    # Need hydration (offline raw archive + optional automatic network fetch)
    if opp_client is not None:
        opp_client.close()
        opp_client = None

    if not disk_enabled and not allow_network:
        return None, {"status": "offline_skipped", "local_matches_found": best_n, "fetched_new": 0}

    sync_meta = sync_opponent_recent_data(
        opponent_id=oid,
        opponent_name=opp_name,
        min_matches=min_matches,
        ensure_match_id=ensure_match_id,
        before_utc=before_utc,
        opponent_db_path=opp_db_path,
        allow_network=allow_network,
    )
    res_db = Path(sync_meta["db_path"]) if sync_meta.get("db_path") else None
    if res_db is not None and res_db.exists():
        opp_client = DuckDBClient(res_db)
    return opp_client, sync_meta


def _resolve_preview_target(
    team_conn,
    cfg: Dict[str, Any],
    opponent_override: Optional[str],
    is_home_override: Optional[bool],
    ref_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Resolve upcoming fixture metadata (opponent_id, name, kickoff, comp) BEFORE running Engine Facade."""
    tid = int(cfg["fotmob_team_id"])
    store = StorageFacade(team_conn)
    df_up = store.matches.get_upcoming_fixture(tid)
    opp_map = store.baselines.get_opponent_map()

    opp_id: Optional[int] = None
    next_mid: Optional[int] = None
    comp_id: Optional[int] = None
    opp_name = opponent_override
    comp_name = ""
    ko_dt: Optional[datetime] = None
    is_home = True if is_home_override is None else bool(is_home_override)
    matches_upcoming = False

    def _name_matches(a: str, b: str) -> bool:
        al, bl = a.strip().lower(), b.strip().lower()
        return bool(al and bl and (al == bl or al in bl or bl in al))

    if not df_up.empty:
        u = df_up.iloc[0]
        u_opp_name = str(u.get("next_opponent_name") or "")
        if opponent_override is None or _name_matches(str(opponent_override), u_opp_name):
            matches_upcoming = True
            if u["next_match_id"] is not None and int(u["next_match_id"]) > 0:
                next_mid = int(u["next_match_id"])
            if u["next_opponent_id"] is not None and int(u["next_opponent_id"]) > 0:
                opp_id = int(u["next_opponent_id"])
            opp_name = u_opp_name or (opponent_override or "")
            comp_name = str(u["next_competition"] or "")
            if u["next_kickoff_utc"] is not None:
                try:
                    ko_dt = u["next_kickoff_utc"].to_pydatetime().replace(tzinfo=None)
                except Exception:
                    ko_dt = None
            is_home = bool(u["next_is_home"]) if is_home_override is None else bool(is_home_override)
            if next_mid:
                cid_h = store.environment.get_match_competition_id(tid, next_mid)
                if cid_h > 0:
                    comp_id = cid_h

    if opp_name and not opp_id:
        low_t = opp_name.strip().lower()
        for oid_c, info in opp_map.items():
            tn = str(info.get("team_name") or "").strip().lower()
            if tn == low_t or low_t in tn:
                opp_id = int(oid_c)
                break

    # Fallback: if overridden to a future opponent in fact_schedule_horizon, recover real fixture metadata
    if opponent_override is not None and not matches_upcoming:
        sched = store.environment.find_scheduled_fixture_vs_opponent(
            tid,
            opponent_id=opp_id,
            opponent_name=opp_name,
            after_utc=ref_utc,
        )
        if sched is not None:
            matches_upcoming = True
            next_mid = sched.get("match_id")
            comp_id = sched.get("competition_id")
            comp_name = str(sched.get("competition_name") or "")
            opp_id = sched.get("opponent_id") or opp_id
            opp_name = str(sched.get("opponent_name") or opp_name or "")
            ko_dt = sched.get("kickoff_utc")
            is_home = bool(sched.get("is_home", True)) if is_home_override is None else bool(is_home_override)

    return {
        "opponent_id": opp_id,
        "opponent_name": opp_name or "",
        "match_id": next_mid,
        "competition_id": comp_id,
        "competition_name": comp_name,
        "kickoff_utc": ko_dt,
        "is_home": is_home,
        "matches_upcoming_fixture": matches_upcoming,
    }


def _resolve_review_target(
    team_conn,
    cfg: Dict[str, Any],
    match_id: Optional[int],
) -> Dict[str, Any]:
    """Resolve reviewed finished match metadata (match_id, opponent_id, name, kickoff) BEFORE running Engine Facade."""
    tid = int(cfg["fotmob_team_id"])
    df_m = StorageFacade(team_conn).matches.get_team_matches(tid, ascending=True)
    if df_m.empty:
        return {"match_id": match_id, "opponent_id": None, "opponent_name": "", "kickoff_utc": None}
    if match_id is not None:
        sel = df_m[df_m["match_id"].astype(int) == int(match_id)]
        row = sel.iloc[0] if not sel.empty else None
    else:
        row = df_m.iloc[-1]
    if row is None:
        return {"match_id": match_id, "opponent_id": None, "opponent_name": "", "kickoff_utc": None}
    try:
        ko_dt = row["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
    except Exception:
        ko_dt = None
    return {
        "match_id": int(row["match_id"]),
        "opponent_id": int(row["opponent_id"]) if row.get("opponent_id") is not None else None,
        "opponent_name": str(row.get("opponent_name") or ""),
        "kickoff_utc": ko_dt,
    }


def _attach_snapshot_metadata(target: Dict[str, Any], eng: Dict[str, Any]) -> None:
    """Attach declarative EngineRunSnapshot capabilities, factor_ledger, engine_manifests, and param_lineage."""
    snap = eng.get("engine_snapshot")
    if snap is None:
        return
    mut = snap.to_mutable_dict()
    target["protocol_version"] = snap.protocol_version
    target["engine_version_fingerprint"] = snap.engine_version_fingerprint
    target["capabilities"] = sorted(snap.capabilities)
    target["factor_ledger"] = [fc.to_dict() for fc in snap.factor_ledger]
    target["engine_manifests"] = mut.get("engine_manifests", {})
    target["param_lineage"] = mut.get("param_lineage", {})


def _enrich_pre_match_preview(
    preview: Dict[str, Any],
    team_conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]],
    corpus_conn=None,
    allow_network: bool = False,
    disk_enabled: bool = True,
    snapshot_store: Optional[PreMatchSnapshotStore] = None,
    save_snapshot: bool = True,
    preopened_opp_conn=None,
    preopened_fetch_meta: Optional[Dict[str, Any]] = None,
    engine3_tactical: Optional[Dict[str, Any]] = None,
    match_simulation: Optional[Dict[str, Any]] = None,
    what_if_scenarios: Optional[List[Dict[str, Any]]] = None,
    formation_override: Optional[str] = None,
    rest_players_override: Optional[List[str]] = None,
    ref_utc: Optional[datetime] = None,
    sim_params: Optional[Dict[str, Any]] = None,
    player_ctx_params: Optional[Dict[str, Any]] = None,
    is_live_preview: bool = True,
    verified_intel: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Attach V3.2 Broadcaster-Grade pre-match intelligence + Engine 3 Coach/Cross-Matchup/Env/What-If."""
    if not isinstance(preview, dict) or not preview.get("available"):
        return preview

    fx = preview.get("fixture") or {}
    opp_id = fx.get("opponent_id")
    opp_name = str(fx.get("opponent") or "")

    ko_dt = None
    if fx.get("kickoff_utc"):
        try:
            ko_dt = datetime.fromisoformat(str(fx["kickoff_utc"]).replace("Z", "")).replace(tzinfo=None)
        except Exception:
            ko_dt = None

    local_opp_client: Optional[DuckDBClient] = None
    if preopened_opp_conn is not None:
        opp_conn = preopened_opp_conn
        fetch_meta = preopened_fetch_meta or {"status": "local_ready"}
    else:
        local_opp_client, fetch_meta = _prepare_opponent_connection(
            opp_id=opp_id,
            opp_name=opp_name,
            team_conn=team_conn,
            corpus_conn=corpus_conn,
            before_utc=ko_dt,
            ensure_match_id=None,
            allow_network=allow_network,
            disk_enabled=disk_enabled,
        )
        opp_conn = local_opp_client.conn if local_opp_client is not None else None

    opp_map = _merge_opponent_baselines(team_conn, opp_conn, corpus_conn)
    opp_baseline = opp_map.get(int(opp_id)) if opp_id else None

    try:
        opp_profile = build_opponent_profile(
            opp_id=opp_id,
            opp_name=opp_name,
            opp_baseline=opp_baseline,
            team_conn=team_conn,
            our_team_id=int(cfg["fotmob_team_id"]),
            corpus_conn=corpus_conn,
            opponent_conn=opp_conn,
            cutoff_utc=ko_dt,
            auto_fetch_meta=fetch_meta,
            is_live_preview=is_live_preview,
            ref_utc=ref_utc or ko_dt,
        )
    finally:
        if local_opp_client is not None:
            local_opp_client.close()

    tact_field = (engine3_tactical or {}).get("tactical_field") if isinstance(engine3_tactical, dict) else None
    proj_lineup = (engine3_tactical or {}).get("projected_lineup") if isinstance(engine3_tactical, dict) else None
    player_dossier = build_pre_match_player_dossier(
        team_conn,
        cfg,
        engine1=engine1,
        engine2=engine2,
        preview_core=preview,
        engine2_ml=engine2_ml,
        tactical_field=tact_field,
        formation_override=formation_override,
        rest_players_override=rest_players_override,
        projected_lineup=proj_lineup,
        ref_utc=ref_utc or ko_dt,
        sim_params=sim_params,
        player_ctx_params=player_ctx_params,
        match_simulation=match_simulation,
        engine3_tactical=engine3_tactical,
    )
    tactical_matchup = build_pre_match_tactical_matchup(
        cfg,
        engine1=engine1,
        engine2=engine2,
        preview_core=preview,
        opp_profile=opp_profile,
        player_dossier=player_dossier,
        engine3_tactical=engine3_tactical,
    )

    exp = preview.get("match_expected") or {}
    exp_hl = exp.get("headline") or {}
    exp_raw = exp.get("raw_metrics") or {}
    fat = exp.get("fatigue_adjustment") or {}
    our_ch = tactical_matchup.get("our_channels_summary") or {}
    gk_info = (tact_field or {}).get("starting_goalkeepers") or {}
    ml_gk_delta = float((fat.get("ml_orthogonal_deltas") or {}).get("ml_gk_delta", 0.0))

    scoreline_forecast = compute_scoreline_forecast(
        expected_npxg_for=float(exp_hl.get("expected_npxg_for", 1.3)),
        expected_npxg_against=float(exp_hl.get("expected_npxg_against", 1.3)),
        expected_finishing_edge=float(exp_raw.get("finishing_edge", 0.0)),
        expected_gk_prevented=float(exp_raw.get("gk_goals_prevented", 0.0)),
        is_home=bool(fx.get("is_home", True)),
        expected_tilt=float(exp_raw.get("half_pitch_tilt", 0.50)),
        expected_ppda=float(exp_raw.get("proxy_ppda", 11.0)),
        expected_set_play_diff=float(exp_raw.get("set_play_xg_diff", 0.0)),
        our_team_name=str(cfg.get("team_name", "我方")),
        opp_team_name=opp_name,
        fatigue=fat,
        pre_readiness_ctx=preview.get("pre_match_readiness_context"),
        opp_profile=opp_profile,
        strongest_channel_zh=our_ch.get("strongest_attack_zh"),
        weakest_channel_zh=our_ch.get("leakiest_defense_zh"),
        our_gk_goals_prevented_p90=gk_info.get("our_gk_goals_prevented_p90"),
        our_gk_ml_delta=ml_gk_delta,
        opp_gk_goals_prevented_p90=gk_info.get("opp_gk_goals_prevented_p90"),
        our_tempo_weights_15m=(tact_field or {}).get("our_tempo_weights_15m"),
        opp_tempo_weights_15m=(tact_field or {}).get("opp_tempo_weights_15m"),
        sim_params=sim_params,
        player_dossier=player_dossier,
    )
    cue_sheet = synthesize_pre_match_commentary(
        team_name=str(cfg.get("team_name", "我方")),
        preview_core=preview,
        opp_profile=opp_profile,
        player_dossier=player_dossier,
        tactical_matchup=tactical_matchup,
        scoreline_forecast=scoreline_forecast,
        engine2_ml=engine2_ml,
    )

    preview["broadcaster_cue_sheet"] = cue_sheet
    preview["opponent_profile"] = opp_profile
    preview["tactical_matchup"] = tactical_matchup
    preview["scoreline_forecast"] = scoreline_forecast
    preview["player_dossier"] = player_dossier
    if isinstance(engine3_tactical, dict) and engine3_tactical.get("available"):
        preview["engine3_tactical"] = engine3_tactical
    if isinstance(match_simulation, dict) and match_simulation:
        preview["match_simulation"] = match_simulation
    if what_if_scenarios:
        preview["what_if_scenarios"] = list(what_if_scenarios)
    tp_vm: Optional[Dict[str, Any]] = None
    if isinstance(engine3_tactical, dict) and engine3_tactical.get("available"):
        from src.app.match_intel.pattern_viewmodel import build_tactical_patterns_viewmodel

        tp_vm = build_tactical_patterns_viewmodel(engine3_tactical, mode="preview")
        if tp_vm.get("available"):
            preview["tactical_patterns_view"] = tp_vm

    from src.app.match_intel.broadcast_desk import build_pre_match_broadcast_desk

    desk_vm, pred_ledger = build_pre_match_broadcast_desk(
        cfg=cfg,
        preview=preview,
        engine2=engine2,
        engine3_tactical=engine3_tactical,
        opp_profile=opp_profile,
        player_dossier=player_dossier,
        scoreline_forecast=scoreline_forecast,
        tactical_patterns_view=tp_vm,
        cue_sheet=cue_sheet,
        verified_intel=verified_intel,
    )
    preview["broadcast_desk"] = desk_vm
    preview["prediction_ledger"] = pred_ledger

    if save_snapshot and (snapshot_store is not None or disk_enabled):
        sstore = snapshot_store if snapshot_store is not None else PreMatchSnapshotStore()
        snap_path = sstore.save_snapshot(
            cfg["team_key"],
            preview,
            match_id=fx.get("match_id"),
            as_of_utc=ref_utc,
        )
        if snap_path is not None:
            preview["snapshot_saved_path"] = str(snap_path)

    return preview


def _enrich_post_match_review(
    review: Dict[str, Any],
    team_conn,
    cfg: Dict[str, Any],
    engine1: Optional[Dict[str, Any]],
    engine2: Optional[Dict[str, Any]],
    engine2_ml: Optional[Dict[str, Any]],
    physical_audit: Optional[Dict[str, Any]],
    corpus_conn=None,
    allow_network: bool = False,
    disk_enabled: bool = True,
    snapshot_store: Optional[PreMatchSnapshotStore] = None,
    preopened_opp_conn=None,
    preopened_fetch_meta: Optional[Dict[str, Any]] = None,
    engine3_tactical: Optional[Dict[str, Any]] = None,
    player_ctx_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach V3.2 Broadcaster-Grade post-match intelligence + Engine 3 Coach/Tactical Drift Audit."""
    if not isinstance(review, dict) or not review.get("available"):
        return review

    mi = review.get("match_info") or {}
    mid = int(mi["match_id"])
    opp_id = int(mi.get("opponent_id") or 0)
    opp_name = str(mi.get("opponent") or "")
    m_ko = datetime.fromisoformat(str(mi["kickoff_utc"]).replace("Z", "")).replace(tzinfo=None)

    local_opp_client: Optional[DuckDBClient] = None
    if preopened_opp_conn is not None:
        opp_conn = preopened_opp_conn
        fetch_meta = preopened_fetch_meta or {"status": "local_ready"}
    else:
        local_opp_client, fetch_meta = _prepare_opponent_connection(
            opp_id=opp_id,
            opp_name=opp_name,
            team_conn=team_conn,
            corpus_conn=corpus_conn,
            before_utc=m_ko,
            ensure_match_id=mid,
            allow_network=allow_network,
            disk_enabled=disk_enabled,
        )
        opp_conn = local_opp_client.conn if local_opp_client is not None else None

    opp_map = _merge_opponent_baselines(team_conn, opp_conn, corpus_conn)
    opp_baseline = opp_map.get(opp_id) if opp_id else None

    try:
        opp_profile = build_opponent_profile(
            opp_id=opp_id,
            opp_name=opp_name,
            opp_baseline=opp_baseline,
            team_conn=team_conn,
            our_team_id=int(cfg["fotmob_team_id"]),
            corpus_conn=corpus_conn,
            opponent_conn=opp_conn,
            cutoff_utc=m_ko,
            auto_fetch_meta=fetch_meta,
            is_live_preview=False,
            ref_utc=m_ko,
        )
        player_eval = build_post_match_player_evaluation(
            team_conn,
            cfg,
            match_id=mid,
            kickoff_utc=m_ko,
            review_core=review,
            physical_audit=physical_audit,
            corpus_conn=corpus_conn,
            opponent_conn=opp_conn,
            player_ctx_params=player_ctx_params,
            engine3_tactical=engine3_tactical,
        )
        tactical_review = build_post_match_tactical_review(
            team_conn,
            cfg,
            match_id=mid,
            kickoff_utc=m_ko,
            review_core=review,
            opp_profile=opp_profile,
            player_eval=player_eval,
            corpus_conn=corpus_conn,
            opponent_conn=opp_conn,
        )
    finally:
        if local_opp_client is not None:
            local_opp_client.close()

    # Load frozen pre-match snapshot if available (strictly pre-kickoff verified inside PreMatchSnapshotStore)
    saved_snap = None
    if snapshot_store is not None or disk_enabled:
        sstore = snapshot_store if snapshot_store is not None else PreMatchSnapshotStore()
        saved_snap = sstore.load_snapshot(
            cfg["team_key"],
            match_id=mid,
            opponent_id=opp_id,
            opponent_name=opp_name,
            kickoff_utc=mi.get("kickoff_utc"),
        )

    synth = synthesize_post_match_commentary(
        team_name=str(cfg.get("team_name", "我方")),
        cfg=cfg,
        review_core=review,
        player_eval=player_eval,
        tactical_review=tactical_review,
        opp_profile=opp_profile,
        saved_snapshot=saved_snap,
        engine1=engine1,
        engine2=engine2,
        engine2_ml=engine2_ml,
    )

    review["opponent_profile"] = opp_profile
    review["player_evaluation"] = player_eval
    review["tactical_review"] = tactical_review
    review["verdict_banner"] = synth["verdict_banner"]
    review["pre_vs_post_diff"] = synth["pre_vs_post_diff"]
    review["player_highlights_and_flaws"] = synth["player_highlights_and_flaws"]
    review["key_insights"] = synth["key_insights"]
    review["key_data_updates"] = synth["key_data_updates"]
    if isinstance(engine3_tactical, dict) and engine3_tactical.get("available"):
        review["engine3_tactical"] = engine3_tactical
        if isinstance(engine3_tactical.get("post_match_drift"), dict) and engine3_tactical["post_match_drift"].get("available"):
            review["tactical_drift"] = engine3_tactical["post_match_drift"]
        from src.app.match_intel.pattern_viewmodel import build_tactical_patterns_viewmodel

        tp_vm = build_tactical_patterns_viewmodel(engine3_tactical, mode="review")
        if tp_vm.get("available"):
            review["tactical_patterns_view"] = tp_vm

    from src.app.match_intel.post_match_scorecard import build_post_match_prediction_scorecard

    review["post_match_scorecard"] = build_post_match_prediction_scorecard(
        review=review,
        saved_snapshot=saved_snap,
    )
    return review


def _clean_chart_files_for_json(chart_files: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in chart_files.items() if not k.startswith("_")}


def run_full_analysis(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    fmt: str = "all",
    render_charts: bool = True,
    use_cache: Optional[bool] = None,
    feature_cache: Optional[FeatureCacheStore] = None,
    model_cache: Optional[ModelCacheStore] = None,
    auto_fetch_opponent: Optional[bool] = None,
    snapshot_store: Optional[PreMatchSnapshotStore] = None,
    use_disk_opponent_db: Optional[bool] = None,
    param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Full dual-engine + Engine 2.5 + Engine 3 Tactical + Broadcaster Match Intelligence MECE analysis."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = get_charts_dir(target_out)
    disk_cache = _should_use_disk_cache(db_path, use_cache)
    allow_disk_opp = _should_use_disk_opponent_db(cfg, db_path, use_disk_opponent_db)
    allow_net = _resolve_auto_fetch(db_path, auto_fetch_opponent)

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        prev_opp_client: Optional[DuckDBClient] = None
        rev_opp_client: Optional[DuckDBClient] = None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            # Audit Fix M6: Prepare BOTH opponent connections BEFORE calling QuantEngineFacade
            p_tgt = _resolve_preview_target(team_db.conn, cfg, preview_opponent, preview_is_home)
            r_tgt = _resolve_review_target(team_db.conn, cfg, review_match_id)

            prev_opp_client, prev_fetch_meta = _prepare_opponent_connection(
                opp_id=p_tgt["opponent_id"],
                opp_name=p_tgt["opponent_name"],
                team_conn=team_db.conn,
                corpus_conn=corpus_conn,
                before_utc=p_tgt["kickoff_utc"],
                ensure_match_id=None,
                allow_network=allow_net,
                disk_enabled=allow_disk_opp,
            )
            if r_tgt["opponent_id"] and r_tgt["opponent_id"] == p_tgt["opponent_id"] and prev_opp_client is not None:
                rev_opp_conn = prev_opp_client.conn
                rev_fetch_meta = prev_fetch_meta
            else:
                rev_opp_client, rev_fetch_meta = _prepare_opponent_connection(
                    opp_id=r_tgt["opponent_id"],
                    opp_name=r_tgt["opponent_name"],
                    team_conn=team_db.conn,
                    corpus_conn=corpus_conn,
                    before_utc=r_tgt["kickoff_utc"],
                    ensure_match_id=r_tgt["match_id"],
                    allow_network=allow_net,
                    disk_enabled=allow_disk_opp,
                )
                rev_opp_conn = rev_opp_client.conn if rev_opp_client is not None else None

            prev_opp_conn = prev_opp_client.conn if prev_opp_client is not None else None

            facade = QuantEngineFacade(
                team_db.conn,
                cfg,
                corpus_conn=corpus_conn,
                use_cache=disk_cache,
                feature_cache=feature_cache,
                model_cache=model_cache,
                param_overrides=param_overrides,
            )
            eng = facade.run_full_suite(
                review_match_id=review_match_id,
                preview_opponent_conn=prev_opp_conn,
                review_opponent_conn=rev_opp_conn,
                preview_opponent_id=p_tgt["opponent_id"],
                preview_opponent_name=p_tgt["opponent_name"] or None,
                preview_is_home=preview_is_home,
            )
            e3 = eng.get("engine3_tactical") or {}
            tact_deltas = ((e3.get("tactical_field") or {}).get("tactical_deltas")) if isinstance(e3, dict) else None
            env_deltas = ((e3.get("environment") or {}).get("environment_deltas")) if isinstance(e3, dict) else None

            # Run strictly causal review engines for the reviewed match so `analyze` and `match --mode review`
            # NEVER split-brain on pre-match Parma baseline or upcoming Sunderland Engine 3 tactical state!
            rev_ko_dt = r_tgt.get("kickoff_utc")
            rev_eng = facade.run_review_engines(
                match_id=r_tgt["match_id"],
                ref_utc=(rev_ko_dt + timedelta(hours=3)) if rev_ko_dt is not None else None,
                opponent_conn=rev_opp_conn,
                opponent_id=r_tgt["opponent_id"],
                opponent_name=r_tgt["opponent_name"] or None,
            )
            rev_e3 = rev_eng.get("engine3_tactical") or {}
            rev_tact_deltas = ((rev_e3.get("tactical_field") or {}).get("tactical_deltas")) if isinstance(rev_e3, dict) else None
            rev_env_deltas = ((rev_e3.get("environment") or {}).get("environment_deltas")) if isinstance(rev_e3, dict) else None
            rev_phys_audit = rev_eng.get("physical_audit") or eng["physical_audit"]

            prev_opp_map = _merge_opponent_baselines(team_db.conn, prev_opp_conn, corpus_conn)
            rev_opp_map = (
                compute_causal_opponent_baselines([corpus_conn, rev_opp_conn, team_db.conn], before_utc=rev_ko_dt, cfg=cfg)
                if rev_ko_dt is not None
                else None
            )
            if rev_opp_map is not None and r_tgt.get("opponent_id") and int(r_tgt["opponent_id"]) not in rev_opp_map:
                static_m = _merge_opponent_baselines(team_db.conn, rev_opp_conn, corpus_conn)
                if int(r_tgt["opponent_id"]) in static_m:
                    fb_item = dict(static_m[int(r_tgt["opponent_id"])])
                    fb_item["source"] = f"static_table_fallback (n={fb_item.get('matches_played', 0)})"
                    rev_opp_map[int(r_tgt["opponent_id"])] = fb_item

            param_bundle = resolve_engine_params(cfg, overrides=param_overrides)
            eff_cfg = apply_engine1_prior_to_cfg(cfg, param_bundle)
            sched_params = param_bundle.for_engine("engine2_schedule_mod")
            sim_params = param_bundle.for_engine("engine_simulation")
            player_ctx_params = param_bundle.for_engine("engine_player_context")

            radar_bundle = build_all_radar_outputs(
                team_db.conn,
                eff_cfg,
                eng["engine1"],
                eng["engine2"],
                review_match_id=review_match_id,
                preview_opponent=preview_opponent,
                preview_is_home=preview_is_home,
                engine2_ml=eng["engine2_ml"],
                physical_audit=rev_phys_audit,
                tactical_deltas=tact_deltas,
                env_deltas=env_deltas,
                review_tactical_deltas=rev_tact_deltas,
                review_env_deltas=rev_env_deltas,
                preview_opp_map=prev_opp_map,
                review_opp_map=rev_opp_map,
                schedule_params=sched_params,
                sim_params=sim_params,
            )
            _attach_snapshot_metadata(radar_bundle["match_preview"], eng)
            _enrich_pre_match_preview(
                radar_bundle["match_preview"],
                team_db.conn,
                eff_cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=allow_disk_opp,
                snapshot_store=snapshot_store,
                save_snapshot=not bool(preview_opponent),
                preopened_opp_conn=prev_opp_conn,
                preopened_fetch_meta=prev_fetch_meta,
                engine3_tactical=e3,
                match_simulation=eng.get("match_simulation"),
                what_if_scenarios=eng.get("what_if_scenarios"),
                sim_params=sim_params,
                player_ctx_params=player_ctx_params,
                is_live_preview=True,
            )
            _attach_snapshot_metadata(radar_bundle["match_review"], rev_eng)
            _enrich_post_match_review(
                radar_bundle["match_review"],
                team_db.conn,
                eff_cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                physical_audit=rev_phys_audit,
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=allow_disk_opp,
                snapshot_store=snapshot_store,
                preopened_opp_conn=rev_opp_conn,
                preopened_fetch_meta=rev_fetch_meta,
                engine3_tactical=rev_e3,
                player_ctx_params=player_ctx_params,
            )
        finally:
            if rev_opp_client is not None:
                rev_opp_client.close()
            if prev_opp_client is not None:
                prev_opp_client.close()
            if corpus_client is not None:
                corpus_client.close()

    snap = eng.get("engine_snapshot")
    report: Dict[str, Any] = {
        "team": cfg["team_name"],
        "meta": {
            "schema_version": SCHEMA_VERSION,
            "protocol_version": snap.protocol_version if snap is not None else "3.2.0",
            "engine_version_fingerprint": snap.engine_version_fingerprint if snap is not None else "",
            "team_key": cfg["team_key"],
            "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "bayesian_k": cfg["bayesian_k"],
            "league_prior_npxg": cfg["league_prior_npxg"],
            "league_prior_npxga": cfg["league_prior_npxga"],
            "min_player_minutes": cfg["min_player_minutes"],
            "sliding_window_minutes": cfg["sliding_window_minutes"],
        },
        "engine1": eng["engine1"],
        "engine2": eng["engine2"],
        "engine2_ml_readiness": eng["engine2_ml"],
        "engine3_tactical": eng.get("engine3_tactical"),
        "capabilities": sorted(snap.capabilities) if snap is not None else [],
        "radar_profiles": radar_bundle["radar_profiles"],
        "match_preview": radar_bundle["match_preview"],
        "match_review": radar_bundle["match_review"],
        "manual_gate_reminder": "第10项人工一票否决闸门（更衣室关系/续约心态/主帅信任度）严禁入模，须结合线下信息人工核验。",
    }

    artifacts: Dict[str, Dict[str, Any]] = {}
    if render_charts:
        artifacts = generate_all_charts(report, charts_dir, cfg["team_key"])
        report["artifacts"] = {
            k: {"title": v["title"], "svg": v["svg_rel"], "png": v["png_rel"]}
            for k, v in artifacts.items()
        }

    out_json = target_out / f"{cfg['team_key']}_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Generated JSON report: %s", out_json)

    if fmt in ("all", "md"):
        out_md = target_out / f"{cfg['team_key']}_report.md"
        out_md.write_text(render_markdown_report(report, artifacts), encoding="utf-8")
        logger.info("Generated Markdown report: %s", out_md)

    if fmt in ("all", "html"):
        out_html = target_out / f"{cfg['team_key']}_report.html"
        out_html.write_text(render_html_report(report, artifacts), encoding="utf-8")
        logger.info("Generated HTML dashboard: %s", out_html)

    return report


def run_match_briefing(
    cfg: Dict[str, Any],
    mode: str,
    match_id: Optional[int] = None,
    opponent: Optional[str] = None,
    is_home: Optional[bool] = None,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    fmt: str = "all",
    render_charts: bool = True,
    use_cache: Optional[bool] = None,
    auto_fetch_opponent: Optional[bool] = None,
    snapshot_store: Optional[PreMatchSnapshotStore] = None,
    ref_utc: Optional[datetime] = None,
    formation_override: Optional[str] = None,
    rest_players_override: Optional[List[str]] = None,
    as_of_utc: Optional[datetime] = None,
    param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    use_disk_opponent_db: Optional[bool] = None,
    verified_intel: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Dedicated Broadcaster-Grade Pre-Match Preview or Post-Match Review briefing orchestration (V3.2)."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = get_charts_dir(target_out)
    disk_cache = _should_use_disk_cache(db_path, use_cache)
    allow_disk_opp = _should_use_disk_opponent_db(cfg, db_path, use_disk_opponent_db)
    allow_net = _resolve_auto_fetch(db_path, auto_fetch_opponent)

    team_key = cfg["team_key"]
    team_name = cfg["team_name"]
    tid = int(cfg["fotmob_team_id"])

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        opp_client: Optional[DuckDBClient] = None
        causal_team_conn = None
        causal_opp_conn = None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None

            if mode == "preview":
                # Check if user requested a historical pre-match replay (`--match-id <completed_match>` or `--as-of <UTC>`)
                replay_cutoff: Optional[datetime] = as_of_utc.replace(tzinfo=None) if as_of_utc is not None else None
                replay_fixture: Optional[Dict[str, Any]] = None
                if match_id is not None:
                    df_m_all = StorageFacade(team_db.conn).matches.get_team_matches(tid, ascending=True)
                    sel_hist = df_m_all[df_m_all["match_id"].astype(int) == int(match_id)] if not df_m_all.empty else df_m_all
                    if not sel_hist.empty:
                        hr = sel_hist.iloc[0]
                        h_ko = hr["kickoff_utc"].to_pydatetime().replace(tzinfo=None)
                        replay_cutoff = h_ko if replay_cutoff is None else min(replay_cutoff, h_ko)
                        replay_fixture = {
                            "match_id": int(hr["match_id"]),
                            "opponent_id": int(hr["opponent_id"]) if hr.get("opponent_id") is not None else None,
                            "opponent_name": str(hr.get("opponent_name") or ""),
                            "competition_name": str(hr.get("competition") or ""),
                            "kickoff_utc": h_ko,
                            "is_home": bool(hr["is_home"]) if is_home is None else bool(is_home),
                        }

                if replay_fixture is not None:
                    p_tgt = dict(replay_fixture)
                else:
                    p_tgt = _resolve_preview_target(team_db.conn, cfg, opponent, is_home, ref_utc=ref_utc)

                opp_client, fetch_meta = _prepare_opponent_connection(
                    opp_id=p_tgt["opponent_id"],
                    opp_name=p_tgt["opponent_name"],
                    team_conn=team_db.conn,
                    corpus_conn=corpus_conn,
                    before_utc=replay_cutoff or p_tgt["kickoff_utc"],
                    ensure_match_id=None,
                    allow_network=allow_net,
                    disk_enabled=allow_disk_opp,
                )
                opp_conn = opp_client.conn if opp_client is not None else None

                # Structural Zero-Leakage Isolation when simulating a historical match or past timestamp
                is_causal_replay = replay_cutoff is not None
                if is_causal_replay:
                    causal_team_conn = create_causal_point_in_time_conn(
                        team_db.conn,
                        cutoff_utc=replay_cutoff,
                        cfg=cfg,
                        corpus_conn=corpus_conn,
                        opponent_conn=opp_conn,
                        include_cutoff=False,
                        target_fixture=replay_fixture,
                    )
                    if opp_conn is not None:
                        causal_opp_conn = create_causal_point_in_time_conn(
                            opp_conn,
                            cutoff_utc=replay_cutoff,
                            cfg=cfg,
                            include_cutoff=False,
                        )
                    active_team_conn = causal_team_conn
                    active_opp_conn = causal_opp_conn
                    eff_ref_utc = replay_cutoff - timedelta(seconds=1)
                    eff_cutoff_utc = eff_ref_utc
                    eff_use_cache = False
                    eff_opp_override = None if replay_fixture is not None else opponent
                    eff_is_home = replay_fixture["is_home"] if replay_fixture is not None else is_home
                else:
                    active_team_conn = team_db.conn
                    active_opp_conn = opp_conn
                    eff_ref_utc = ref_utc
                    eff_cutoff_utc = None
                    eff_use_cache = disk_cache
                    eff_opp_override = opponent
                    eff_is_home = is_home

                facade = QuantEngineFacade(
                    active_team_conn,
                    cfg,
                    corpus_conn=corpus_conn,
                    use_cache=eff_use_cache,
                    param_overrides=param_overrides,
                )

                overrides = None
                if formation_override or rest_players_override:
                    overrides = TacticalOverrides(
                        formation=formation_override,
                        rest_players=tuple(rest_players_override or ()),
                        label_code="CUSTOM_WHAT_IF",
                    )

                eng = facade.run_preview_engines(
                    ref_utc=eff_ref_utc,
                    cutoff_utc=eff_cutoff_utc,
                    opponent_conn=active_opp_conn,
                    opponent_id=p_tgt["opponent_id"],
                    opponent_name=p_tgt["opponent_name"] or None,
                    is_home=eff_is_home,
                    competition_id=p_tgt.get("competition_id"),
                    competition_name=p_tgt["competition_name"] or None,
                    target_kickoff_utc=p_tgt["kickoff_utc"],
                    tactical_overrides=overrides,
                )
                engine1 = eng["engine1"]
                engine2 = eng["engine2"]
                engine2_ml = eng["engine2_ml"]
                e3 = eng.get("engine3_tactical") or {}
                tact_deltas = ((e3.get("tactical_field") or {}).get("tactical_deltas")) if isinstance(e3, dict) else None
                env_deltas = ((e3.get("environment") or {}).get("environment_deltas")) if isinstance(e3, dict) else None

                param_bundle = resolve_engine_params(cfg, overrides=param_overrides)
                eff_cfg = apply_engine1_prior_to_cfg(cfg, param_bundle)
                sched_params = param_bundle.for_engine("engine2_schedule_mod")
                sim_params = param_bundle.for_engine("engine_simulation")
                player_ctx_params = param_bundle.for_engine("engine_player_context")
                prev_opp_map = _merge_opponent_baselines(active_team_conn, active_opp_conn, corpus_conn)

                payload = build_pre_match_preview(
                    active_team_conn,
                    eff_cfg,
                    engine2,
                    opponent_name_override=eff_opp_override,
                    is_home_override=eff_is_home,
                    engine2_ml=engine2_ml,
                    preloaded_opp_map=prev_opp_map,
                    tactical_deltas=tact_deltas,
                    env_deltas=env_deltas,
                    schedule_params=sched_params,
                    sim_params=sim_params,
                )
                payload["engine2_ml_readiness"] = engine2_ml
                if is_causal_replay:
                    payload["causal_replay"] = {
                        "enabled": True,
                        "cutoff_utc": replay_cutoff.isoformat(),
                        "mode": "strict_pre_kickoff_replay",
                    }
                _attach_snapshot_metadata(payload, eng)

                # Only persist frozen pre-match snapshots for real upcoming baseline fixtures (never ad-hoc What-If or historical replays)
                is_adhoc_opp = bool(opponent) and not bool(p_tgt.get("matches_upcoming_fixture"))
                should_save_snap = not (
                    is_causal_replay
                    or is_adhoc_opp
                    or bool(formation_override)
                    or bool(rest_players_override)
                )
                _enrich_pre_match_preview(
                    payload,
                    active_team_conn,
                    eff_cfg,
                    engine1=engine1,
                    engine2=engine2,
                    engine2_ml=engine2_ml,
                    corpus_conn=corpus_conn,
                    allow_network=False if is_causal_replay else allow_net,
                    disk_enabled=False if is_causal_replay else allow_disk_opp,
                    snapshot_store=snapshot_store,
                    save_snapshot=should_save_snap,
                    preopened_opp_conn=active_opp_conn,
                    preopened_fetch_meta=fetch_meta,
                    engine3_tactical=e3,
                    match_simulation=eng.get("match_simulation"),
                    what_if_scenarios=eng.get("what_if_scenarios"),
                    formation_override=formation_override,
                    rest_players_override=rest_players_override,
                    ref_utc=eff_ref_utc,
                    sim_params=sim_params,
                    player_ctx_params=player_ctx_params,
                    is_live_preview=(not is_causal_replay),
                    verified_intel=verified_intel,
                )

                stem = f"{team_key}_match_preview"
                chart_files: Dict[str, Optional[str]] = {}
                svg_radar, svg_quadrant, svg_scoreline, svg_tempo, svg_player_radars = "", "", "", "", ""
                if payload.get("available") and render_charts:
                    chart_files, svg_radar, svg_quadrant = generate_preview_charts(
                        team_name, stem, payload, engine2_ml, charts_dir
                    )
                    svg_scoreline = str(chart_files.get("_scoreline_svg_inline") or "")
                    svg_tempo = str(chart_files.get("_tempo_15m_svg_inline") or "")
                    svg_player_radars = str(chart_files.get("_player_radars_svg_inline") or "")
                    payload["chart_files"] = _clean_chart_files_for_json(chart_files)

                out_json = target_out / f"{stem}.json"
                out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info("Generated pre-match preview JSON: %s", out_json)
                if fmt in ("all", "md"):
                    out_md = target_out / f"{stem}.md"
                    out_md.write_text(render_match_preview_markdown(team_name, payload, engine2_ml, chart_files), encoding="utf-8")
                    logger.info("Generated pre-match preview MD: %s", out_md)
                if fmt in ("all", "html"):
                    out_html = target_out / f"{stem}.html"
                    out_html.write_text(
                        render_match_preview_html(
                            team_name,
                            payload,
                            engine2_ml,
                            svg_radar=svg_radar,
                            svg_quadrant=svg_quadrant,
                            svg_scoreline=svg_scoreline,
                            svg_tempo=svg_tempo,
                            svg_player_radars=svg_player_radars,
                        ),
                        encoding="utf-8",
                    )
                    logger.info("Generated pre-match preview HTML: %s", out_html)
                return payload

            # mode == "review"
            r_tgt = _resolve_review_target(team_db.conn, cfg, match_id)
            rev_ko = r_tgt.get("kickoff_utc")
            opp_client, fetch_meta = _prepare_opponent_connection(
                opp_id=r_tgt["opponent_id"],
                opp_name=r_tgt["opponent_name"],
                team_conn=team_db.conn,
                corpus_conn=corpus_conn,
                before_utc=rev_ko,
                ensure_match_id=r_tgt["match_id"],
                allow_network=allow_net,
                disk_enabled=allow_disk_opp,
            )
            opp_conn = opp_client.conn if opp_client is not None else None

            # Strictly causal post-match boundary (`<= rev_ko + 3h`) so reviewing any historical match
            # never leaks future matches into Engine 1/2/2.5/3 or 14-day workload alerts.
            rev_post_cut = (rev_ko + timedelta(hours=3)) if rev_ko is not None else None
            eff_rev_ref_utc = ref_utc if ref_utc is not None else rev_post_cut
            max_team_ko = StorageFacade(team_db.conn).get_max_kickoff_utc()
            has_future_matches = bool(rev_post_cut is not None and max_team_ko is not None and max_team_ko > rev_post_cut)

            if has_future_matches and rev_post_cut is not None:
                causal_team_conn = create_causal_point_in_time_conn(
                    team_db.conn,
                    cutoff_utc=rev_post_cut,
                    cfg=cfg,
                    corpus_conn=corpus_conn,
                    opponent_conn=opp_conn,
                    include_cutoff=True,
                )
                active_rev_team_conn = causal_team_conn
                eff_rev_cache = False
            else:
                active_rev_team_conn = team_db.conn
                eff_rev_cache = disk_cache

            facade = QuantEngineFacade(
                active_rev_team_conn,
                cfg,
                corpus_conn=corpus_conn,
                use_cache=eff_rev_cache,
                param_overrides=param_overrides,
            )
            eng = facade.run_review_engines(
                match_id=match_id,
                ref_utc=eff_rev_ref_utc,
                opponent_conn=opp_conn,
                opponent_id=r_tgt["opponent_id"],
                opponent_name=r_tgt["opponent_name"] or None,
            )
            physical_audit = eng["physical_audit"]

            # Strictly causal pre-match opponent baseline (`< rev_ko`, ZERO target/future match leakage)
            causal_opp_map = (
                compute_causal_opponent_baselines([corpus_conn, opp_conn, team_db.conn], before_utc=rev_ko, cfg=cfg)
                if rev_ko is not None
                else None
            )
            if causal_opp_map is not None and r_tgt.get("opponent_id") and int(r_tgt["opponent_id"]) not in causal_opp_map:
                static_m = _merge_opponent_baselines(team_db.conn, opp_conn, corpus_conn)
                if int(r_tgt["opponent_id"]) in static_m:
                    fb_item = dict(static_m[int(r_tgt["opponent_id"])])
                    fb_item["source"] = f"static_table_fallback (n={fb_item.get('matches_played', 0)})"
                    causal_opp_map[int(r_tgt["opponent_id"])] = fb_item

            rev_e3 = eng.get("engine3_tactical") or {}
            rev_tact_deltas = ((rev_e3.get("tactical_field") or {}).get("tactical_deltas")) if isinstance(rev_e3, dict) else None
            rev_env_deltas = ((rev_e3.get("environment") or {}).get("environment_deltas")) if isinstance(rev_e3, dict) else None
            param_bundle = resolve_engine_params(cfg, overrides=param_overrides)
            eff_cfg = apply_engine1_prior_to_cfg(cfg, param_bundle)
            sched_params = param_bundle.for_engine("engine2_schedule_mod")
            sim_params = param_bundle.for_engine("engine_simulation")
            player_ctx_params = param_bundle.for_engine("engine_player_context")

            payload = build_post_match_review(
                active_rev_team_conn,
                eff_cfg,
                match_id=match_id,
                physical_audit=physical_audit,
                preloaded_opp_map=causal_opp_map,
                tactical_deltas=rev_tact_deltas,
                env_deltas=rev_env_deltas,
                schedule_params=sched_params,
                sim_params=sim_params,
            )
            _attach_snapshot_metadata(payload, eng)
            _enrich_post_match_review(
                payload,
                active_rev_team_conn,
                eff_cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                physical_audit=physical_audit,
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=allow_disk_opp,
                snapshot_store=snapshot_store,
                preopened_opp_conn=opp_conn,
                preopened_fetch_meta=fetch_meta,
                engine3_tactical=rev_e3,
                player_ctx_params=player_ctx_params,
            )

            mid_tag = payload.get("match_info", {}).get("match_id", match_id or "latest")
            stem = f"{team_key}_match_review_{mid_tag}"
            chart_files = {}
            svg_radar, svg_player_delta, svg_physical_shift, svg_player_radars = "", "", "", ""
            if payload.get("available") and render_charts:
                chart_files, svg_radar = generate_review_charts(team_name, stem, payload, charts_dir)
                svg_player_delta = str(chart_files.get("_player_delta_svg_inline") or "")
                svg_physical_shift = str(chart_files.get("_physical_shift_svg_inline") or "")
                svg_player_radars = str(chart_files.get("_player_radars_svg_inline") or "")
                payload["chart_files"] = _clean_chart_files_for_json(chart_files)

            out_json = target_out / f"{stem}.json"
            out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("Generated post-match review JSON: %s", out_json)
            if fmt in ("all", "md"):
                out_md = target_out / f"{stem}.md"
                out_md.write_text(render_match_review_markdown(team_name, payload, chart_files), encoding="utf-8")
                logger.info("Generated post-match review MD: %s", out_md)
            if fmt in ("all", "html"):
                out_html = target_out / f"{stem}.html"
                out_html.write_text(
                    render_match_review_html(
                        team_name,
                        payload,
                        svg_radar=svg_radar,
                        svg_player_delta=svg_player_delta,
                        svg_physical_shift=svg_physical_shift,
                        svg_player_radars=svg_player_radars,
                    ),
                    encoding="utf-8",
                )
                logger.info("Generated post-match review HTML: %s", out_html)
            return payload
        finally:
            if causal_opp_conn is not None:
                causal_opp_conn.close()
            if causal_team_conn is not None:
                causal_team_conn.close()
            if opp_client is not None:
                opp_client.close()
            if corpus_client is not None:
                corpus_client.close()


def run_fatigue_backtest_report(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    replay_players: Optional[List[str]] = None,
    use_cache: Optional[bool] = None,
    auto_sync_corpus: bool = True,
    param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run Engine 2.5 Walk-Forward Backtest & Player Trajectory Replay on live online league corpus."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    if db_path is None:
        target_corpus = _ensure_online_corpus_db(cfg, db_path, corpus_db_path, auto_sync_corpus=auto_sync_corpus)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    disk_cache = _should_use_disk_cache(db_path, use_cache)

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            facade = QuantEngineFacade(
                team_db.conn,
                cfg,
                corpus_conn=corpus_conn,
                use_cache=disk_cache,
                param_overrides=param_overrides,
            )
            out = facade.run_fatigue_backtest(replay_players=replay_players)
        finally:
            if corpus_client is not None:
                corpus_client.close()

    ml_res = out["ml_result"]
    replays = out["player_replays"]
    payload = {
        "team": cfg["team_name"],
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "train_source": ml_res.get("train_source"),
        "train_outfield_rows": ml_res.get("train_outfield_rows"),
        "train_gk_rows": ml_res.get("train_gk_rows"),
        "champion_model": ml_res.get("champion_model"),
        "conformal_q80_sigma": ml_res.get("conformal_q80_sigma"),
        "outfield_ridge_weights": ml_res.get("outfield_ridge_weights"),
        "effort_rl_summary": ml_res.get("effort_rl_summary"),
        "walk_forward_backtest": ml_res.get("walk_forward_backtest"),
        "latest_readiness_board": ml_res.get("players", []),
        "player_replays": replays,
    }

    out_json = target_out / f"{cfg['team_key']}_fatigue_backtest.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = target_out / f"{cfg['team_key']}_fatigue_backtest.md"
    out_md.write_text(render_fatigue_backtest_markdown(cfg["team_name"], payload), encoding="utf-8")
    logger.info("Generated ML fatigue backtest report: %s & %s", out_json, out_md)
    return payload


def run_tactical_backtest_report(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    min_prior_matches: int = 4,
    max_eval_matches: int = 120,
    use_cache: Optional[bool] = None,
    auto_sync_corpus: bool = True,
) -> Dict[str, Any]:
    """Run Engine 3 Tactical & Cross-Matchup Walk-Forward Backtest on live online league corpus."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    if db_path is None:
        target_corpus = _ensure_online_corpus_db(cfg, db_path, corpus_db_path, auto_sync_corpus=auto_sync_corpus)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    disk_cache = _should_use_disk_cache(db_path, use_cache)

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            facade = QuantEngineFacade(team_db.conn, cfg, corpus_conn=corpus_conn, use_cache=disk_cache)
            bt = facade.run_tactical_backtest(
                min_prior_matches=min_prior_matches,
                max_eval_matches=max_eval_matches,
            )
        finally:
            if corpus_client is not None:
                corpus_client.close()

    payload = {
        "team": cfg["team_name"],
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        **bt,
    }
    out_json = target_out / f"{cfg['team_key']}_tactical_backtest.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = target_out / f"{cfg['team_key']}_tactical_backtest.md"
    out_md.write_text(render_tactical_backtest_markdown(cfg["team_name"], payload), encoding="utf-8")
    logger.info("Generated Engine 3 tactical backtest report: %s & %s", out_json, out_md)
    return payload
