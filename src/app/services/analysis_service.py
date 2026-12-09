from __future__ import annotations

from datetime import datetime, timezone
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
)
from src.common.logging_setup import get_logger
from src.common.paths import (
    get_charts_dir,
    get_corpus_db_path,
    get_opponent_db_path,
    get_output_dir,
    get_team_db_path,
)
from src.contracts.schemas import SCHEMA_VERSION
from src.engine.facade import QuantEngineFacade
from src.ingestion.sync_service import sync_opponent_recent_data
from src.storage.cache_store import FeatureCacheStore, ModelCacheStore
from src.storage.duckdb_client import DuckDBClient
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
        default_corpus = get_corpus_db_path(cfg.get("fotmob_league_slug"), for_write=False)
        if default_corpus.exists():
            target_corpus = default_corpus
    return target_db, target_corpus


def _should_use_disk_cache(db_path: Optional[Path], use_cache: Optional[bool]) -> bool:
    if use_cache is not None:
        return bool(use_cache)
    return db_path is None or bool(os.environ.get("FOOTBALL_QUANT_DATA_DIR"))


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
) -> Tuple[int, bool]:
    if conn is None or opp_id <= 0:
        return 0, False
    try:
        st = StorageFacade(conn)
        df = st.matches.get_team_recent_contexts(opp_id, limit=limit, before_utc=before_utc)
        has_em = True
        if ensure_match_id:
            mp = st.players.get_match_players(int(ensure_match_id), team_id=opp_id, only_played=True)
            has_em = not mp.empty
        return int(len(df)), has_em
    except Exception:
        return 0, False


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
    Ensure bidirectional opponent data is ready.
    1) Checks local corpus DB, team DB, and reusable opponent DB (`database/duckdb/opponents/opp_<id>.duckdb`).
    2) If insufficient (< min_matches or missing reviewed match opponent lineup), calls `sync_opponent_recent_data`
       (which hydrates offline from RawStore first and then auto-fetches from FotMob if `allow_network=True`).
    """
    if not opp_id or int(opp_id) <= 0:
        return None, {"status": "no_opponent_id"}

    oid = int(opp_id)
    # Check corpus & team DBs first
    corp_n, corp_em = _count_local_opponent_matches(corpus_conn, oid, before_utc, ensure_match_id)
    team_n, team_em = _count_local_opponent_matches(team_conn, oid, before_utc, ensure_match_id)

    opp_db_path = get_opponent_db_path(oid) if disk_enabled else None
    opp_client: Optional[DuckDBClient] = None
    opp_n, opp_em = 0, False
    if opp_db_path is not None and opp_db_path.exists():
        opp_client = DuckDBClient(opp_db_path)
        opp_n, opp_em = _count_local_opponent_matches(opp_client.conn, oid, before_utc, ensure_match_id)

    best_n = max(corp_n, team_n, opp_n)
    best_em = corp_em or team_em or opp_em
    if best_n >= min_matches and best_em:
        return opp_client, {
            "status": "local_ready",
            "local_matches_found": best_n,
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
) -> Dict[str, Any]:
    """Attach V3.1 Broadcaster-Grade pre-match intelligence (Opponent Profile, Player Dossier, Bidirectional Tactics, Scoreline & Scenarios, Cue Sheet)."""
    if not isinstance(preview, dict) or not preview.get("available"):
        return preview

    fx = preview.get("fixture") or {}
    opp_id = fx.get("opponent_id")
    opp_name = str(fx.get("opponent") or "")
    opp_map = StorageFacade(team_conn).baselines.get_opponent_map()
    opp_baseline = opp_map.get(int(opp_id)) if opp_id else None

    ko_dt = None
    if fx.get("kickoff_utc"):
        try:
            ko_dt = datetime.fromisoformat(str(fx["kickoff_utc"]).replace("Z", "")).replace(tzinfo=None)
        except Exception:
            ko_dt = None

    opp_client, fetch_meta = _prepare_opponent_connection(
        opp_id=opp_id,
        opp_name=opp_name,
        team_conn=team_conn,
        corpus_conn=corpus_conn,
        before_utc=ko_dt,
        ensure_match_id=None,
        allow_network=allow_network,
        disk_enabled=disk_enabled,
    )
    try:
        opp_conn = opp_client.conn if opp_client is not None else None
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
        )
    finally:
        if opp_client is not None:
            opp_client.close()

    player_dossier = build_pre_match_player_dossier(
        team_conn,
        cfg,
        engine1=engine1,
        engine2=engine2,
        preview_core=preview,
        engine2_ml=engine2_ml,
    )
    tactical_matchup = build_pre_match_tactical_matchup(
        cfg,
        engine1=engine1,
        engine2=engine2,
        preview_core=preview,
        opp_profile=opp_profile,
        player_dossier=player_dossier,
    )

    exp = preview.get("match_expected") or {}
    exp_hl = exp.get("headline") or {}
    exp_raw = exp.get("raw_metrics") or {}
    our_ch = tactical_matchup.get("our_channels_summary") or {}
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
        fatigue=exp.get("fatigue_adjustment"),
        pre_readiness_ctx=preview.get("pre_match_readiness_context"),
        opp_profile=opp_profile,
        strongest_channel_zh=our_ch.get("strongest_attack_zh"),
        weakest_channel_zh=our_ch.get("leakiest_defense_zh"),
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

    if save_snapshot and (snapshot_store is not None or disk_enabled):
        sstore = snapshot_store if snapshot_store is not None else PreMatchSnapshotStore()
        snap_path = sstore.save_snapshot(cfg["team_key"], preview, match_id=fx.get("match_id"))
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
) -> Dict[str, Any]:
    """Attach V3.1 Broadcaster-Grade post-match intelligence (Pre-vs-Post Diff, Over/Underperformers, Tactical Review, Highlights/Flaws, Insights, Data Updates)."""
    if not isinstance(review, dict) or not review.get("available"):
        return review

    mi = review.get("match_info") or {}
    mid = int(mi["match_id"])
    opp_id = int(mi.get("opponent_id") or 0)
    opp_name = str(mi.get("opponent") or "")
    m_ko = datetime.fromisoformat(str(mi["kickoff_utc"]).replace("Z", "")).replace(tzinfo=None)

    opp_map = StorageFacade(team_conn).baselines.get_opponent_map()
    opp_baseline = opp_map.get(opp_id) if opp_id else None

    opp_client, fetch_meta = _prepare_opponent_connection(
        opp_id=opp_id,
        opp_name=opp_name,
        team_conn=team_conn,
        corpus_conn=corpus_conn,
        before_utc=m_ko,
        ensure_match_id=mid,
        allow_network=allow_network,
        disk_enabled=disk_enabled,
    )
    try:
        opp_conn = opp_client.conn if opp_client is not None else None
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
        if opp_client is not None:
            opp_client.close()

    # Load frozen pre-match snapshot if available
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
) -> Dict[str, Any]:
    """Full dual-engine + Engine 2.5 + Broadcaster Match Intelligence MECE analysis -> JSON + Charts + MD + HTML."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = get_charts_dir(target_out)
    disk_cache = _should_use_disk_cache(db_path, use_cache)
    allow_net = _resolve_auto_fetch(db_path, auto_fetch_opponent)

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            facade = QuantEngineFacade(
                team_db.conn,
                cfg,
                corpus_conn=corpus_conn,
                use_cache=disk_cache,
                feature_cache=feature_cache,
                model_cache=model_cache,
            )
            eng = facade.run_full_suite(review_match_id=review_match_id)
            radar_bundle = build_all_radar_outputs(
                team_db.conn,
                cfg,
                eng["engine1"],
                eng["engine2"],
                review_match_id=review_match_id,
                preview_opponent=preview_opponent,
                preview_is_home=preview_is_home,
                engine2_ml=eng["engine2_ml"],
                physical_audit=eng["physical_audit"],
            )
            _enrich_pre_match_preview(
                radar_bundle["match_preview"],
                team_db.conn,
                cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=disk_cache,
                snapshot_store=snapshot_store,
                save_snapshot=True,
            )
            _enrich_post_match_review(
                radar_bundle["match_review"],
                team_db.conn,
                cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                physical_audit=eng["physical_audit"],
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=disk_cache,
                snapshot_store=snapshot_store,
            )
        finally:
            if corpus_client is not None:
                corpus_client.close()

    report: Dict[str, Any] = {
        "team": cfg["team_name"],
        "meta": {
            "schema_version": SCHEMA_VERSION,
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
) -> Dict[str, Any]:
    """Dedicated Broadcaster-Grade Pre-Match Preview or Post-Match Review briefing orchestration."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = get_charts_dir(target_out)
    disk_cache = _should_use_disk_cache(db_path, use_cache)
    allow_net = _resolve_auto_fetch(db_path, auto_fetch_opponent)

    team_key = cfg["team_key"]
    team_name = cfg["team_name"]

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            facade = QuantEngineFacade(team_db.conn, cfg, corpus_conn=corpus_conn, use_cache=disk_cache)

            if mode == "preview":
                eng = facade.run_preview_engines(ref_utc=ref_utc)
                engine1 = eng["engine1"]
                engine2 = eng["engine2"]
                engine2_ml = eng["engine2_ml"]
                payload = build_pre_match_preview(
                    team_db.conn,
                    cfg,
                    engine2,
                    opponent_name_override=opponent,
                    is_home_override=is_home,
                    engine2_ml=engine2_ml,
                )
                payload["engine2_ml_readiness"] = engine2_ml
                _enrich_pre_match_preview(
                    payload,
                    team_db.conn,
                    cfg,
                    engine1=engine1,
                    engine2=engine2,
                    engine2_ml=engine2_ml,
                    corpus_conn=corpus_conn,
                    allow_network=allow_net,
                    disk_enabled=disk_cache,
                    snapshot_store=snapshot_store,
                    save_snapshot=True,
                )

                stem = f"{team_key}_match_preview"
                chart_files: Dict[str, Optional[str]] = {}
                svg_radar, svg_quadrant, svg_scoreline = "", "", ""
                if payload.get("available") and render_charts:
                    chart_files, svg_radar, svg_quadrant = generate_preview_charts(
                        team_name, stem, payload, engine2_ml, charts_dir
                    )
                    svg_scoreline = str(chart_files.get("_scoreline_svg_inline") or "")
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
                        ),
                        encoding="utf-8",
                    )
                    logger.info("Generated pre-match preview HTML: %s", out_html)
                return payload

            # mode == "review"
            eng = facade.run_review_engines(match_id=match_id)
            physical_audit = eng["physical_audit"]
            payload = build_post_match_review(team_db.conn, cfg, match_id=match_id, physical_audit=physical_audit)
            _enrich_post_match_review(
                payload,
                team_db.conn,
                cfg,
                engine1=eng["engine1"],
                engine2=eng["engine2"],
                engine2_ml=eng["engine2_ml"],
                physical_audit=physical_audit,
                corpus_conn=corpus_conn,
                allow_network=allow_net,
                disk_enabled=disk_cache,
                snapshot_store=snapshot_store,
            )

            mid_tag = payload.get("match_info", {}).get("match_id", match_id or "latest")
            stem = f"{team_key}_match_review_{mid_tag}"
            chart_files = {}
            svg_radar, svg_player_delta, svg_physical_shift = "", "", ""
            if payload.get("available") and render_charts:
                chart_files, svg_radar = generate_review_charts(team_name, stem, payload, charts_dir)
                svg_player_delta = str(chart_files.get("_player_delta_svg_inline") or "")
                svg_physical_shift = str(chart_files.get("_physical_shift_svg_inline") or "")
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
                    ),
                    encoding="utf-8",
                )
                logger.info("Generated post-match review HTML: %s", out_html)
            return payload
        finally:
            if corpus_client is not None:
                corpus_client.close()


def run_fatigue_backtest_report(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    replay_players: Optional[List[str]] = None,
    use_cache: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run Engine 2.5 Walk-Forward Backtest & Player Trajectory Replay -> JSON + Markdown."""
    target_db, target_corpus = _resolve_db_paths(cfg, db_path, corpus_db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    disk_cache = _should_use_disk_cache(db_path, use_cache)

    with DuckDBClient(target_db) as team_db:
        corpus_client = DuckDBClient(target_corpus) if target_corpus is not None else None
        try:
            corpus_conn = corpus_client.conn if corpus_client is not None else None
            facade = QuantEngineFacade(team_db.conn, cfg, corpus_conn=corpus_conn, use_cache=disk_cache)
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
