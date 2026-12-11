from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from src.app.radar.profile_builder import build_all_radar_outputs
from src.app.rendering.html_renderer import render_html_report
from src.app.rendering.markdown_renderer import (
    render_markdown_report,
    render_match_preview_markdown,
    render_match_review_markdown,
)
from src.common.logging_setup import get_logger
from src.common.paths import (
    get_corpus_db_path,
    get_database_root,
    get_log_root,
    get_output_dir,
    get_project_root,
    get_reference_dir,
    get_team_db_path,
)
from src.engine.facade import get_engine_health_contracts
from src.storage.cache_store import CacheManager
from src.storage.duckdb_client import DuckDBClient
from src.storage.raw_store import RawStore
from src.storage.repositories import StorageFacade

logger = get_logger("app.services.diagnostics")


def run_verify(cfg: Dict[str, Any], db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Deterministic data integrity & field mapping verification gate (zero raw SQL)."""
    target_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=False)
    tid = int(cfg["fotmob_team_id"])

    with DuckDBClient(target_db) as db:
        store = StorageFacade(db.conn)
        m_df = store.matches.get_team_matches(tid)
        s_df = store.matches.get_team_shots(tid)
        p_df = store.players.get_team_appearances(tid, only_played=True)
        opp_n = store.baselines.count()
        tl_mids = store.matches.get_timeline_match_ids()

    issues: List[str] = []
    if m_df.empty:
        issues.append("fact_matches_all_comps 为空")
    else:
        valid = m_df[m_df["imputed_flag"] == 0]
        if valid.empty:
            issues.append("所有场次均未抓到 xG（检查 fotmob_parser 字段名）")
        else:
            for col in ["xg_for", "xgot_for", "own_half_passes_for", "opp_half_passes_for", "def_actions_for"]:
                if (valid[col] > 0).mean() < 0.5:
                    issues.append(f"球队字段 {col} 非零覆盖率 <50%，请检查 database/raw/fotmob/matches/ 映射")

    optical_rows = 0
    if p_df.empty:
        issues.append("fact_player_match 无出场记录")
    else:
        for col in ["rating", "passes_total", "dribbled_past", "possession_lost"]:
            if (p_df[col].fillna(0) > 0).sum() == 0:
                issues.append(f"球员字段 {col} 全为 0，请核对 playerStats 键名")
        if "distance_km" in p_df.columns:
            non_null_dist = p_df["distance_km"].dropna()
            non_zero_dist = non_null_dist[non_null_dist > 0]
            optical_rows = int(len(non_zero_dist))
            bad_dist = non_zero_dist[(non_zero_dist <= 0.0) | (non_zero_dist > 22.0)]
            if len(bad_dist) > 0:
                issues.append(
                    f"distance_km 存在超出 (0, 22] km 物理边界的异常值 ({len(bad_dist)} 行，max={float(bad_dist.max()):.2f})，请核对米→千米单位归一"
                )
        if not s_df.empty and "shots_in_box" in p_df.columns and (p_df["shots_in_box"].fillna(0) > 0).sum() == 0:
            issues.append("球员 shots_in_box 全为 0，请检查 shotmap isFromInsideBox 聚合映射")

    bounds = {}
    if not s_df.empty:
        bounds = {
            "x_min_max": [round(float(s_df["x"].min()), 1), round(float(s_df["x"].max()), 1)],
            "y_min_max": [round(float(s_df["y"].min()), 1), round(float(s_df["y"].max()), 1)],
        }

    result = {
        "STATUS": "PASS" if not issues else "NEEDS_FIELD_PATCH",
        "db_path": str(target_db),
        "counts": {
            "matches": len(m_df),
            "shots": len(s_df),
            "player_appearances": len(p_df),
            "opponent_baselines": int(opp_n),
            "timeline_matches": int(len(tl_mids)),
            "optical_tracking_rows": int(optical_rows),
        },
        "shot_coord_bounds": bounds,
        "issues": issues,
    }
    logger.info("Verify status=%s (matches=%d, issues=%d)", result["STATUS"], len(m_df), len(issues))
    return result


def run_doctor(
    cfg: Dict[str, Any],
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Five-Dimensional Full-Stack Self-Check:
      1) Runtime dependencies
      2) Reusable Database & Caches (L0 Reference / L1 Raw / L2 DuckDB / L3 Features / L4 Models)
      3) Independent Logging root
      4) Engine <-> Application Contracts
      5) Multi-IDE / Agent Instruction Sync
    """
    root = get_project_root()
    issues: List[str] = []
    warnings: List[str] = []

    required_pkgs = ["duckdb", "pandas", "numpy", "scipy", "sklearn", "optuna", "matplotlib", "playwright"]
    pkg_status = {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in required_pkgs}
    missing_pkgs = [p for p, ok in pkg_status.items() if not ok]
    if missing_pkgs:
        issues.append(f"缺少依赖包: {', '.join(missing_pkgs)}")

    target_db = Path(db_path) if db_path is not None else get_team_db_path(cfg["team_key"], for_write=False)
    tid = int(cfg["fotmob_team_id"])
    with DuckDBClient(target_db) as team_db:
        store = StorageFacade(team_db.conn)
        m_cnt = store.matches.count_team_matches(tid)
        p_cnt = store.players.count_team_appearances(tid)
        s_cnt = store.matches.count_team_shots(tid)
    if m_cnt == 0:
        warnings.append("主库尚未同步完赛记录，请运行 sync 或 rebuild-db")

    corp_path = (
        Path(corpus_db_path)
        if corpus_db_path is not None
        else get_corpus_db_path(cfg.get("fotmob_league_slug"), for_write=False)
    )
    corp_info: Dict[str, Any] = {"exists": corp_path.exists(), "path": str(corp_path)}
    if corp_path.exists():
        with DuckDBClient(corp_path) as c_db:
            c_store = StorageFacade(c_db.conn)
            corp_info["matches"] = c_store.matches.count_corpus_matches()
            corp_info["player_rows"] = c_store.players.count_all_rows()
            corp_info["injured_sub_outs"] = c_store.players.count_injured_sub_outs()
    else:
        warnings.append("尚未构建全联赛语料库 database/duckdb/corpus/（可运行 sync-corpus 提升引擎 2.5 泛化力）")

    from src.common.paths import get_master_lake_db_path, get_params_dir

    lake_path = get_master_lake_db_path()
    lake_info: Dict[str, Any] = {"exists": lake_path.exists(), "path": str(lake_path)}
    if lake_path.exists():
        try:
            with DuckDBClient(lake_path) as l_db:
                lake_info["summary"] = StorageFacade(l_db.conn).lake.summary()
        except Exception as exc:
            lake_info["busy_locked"] = True
            lake_info["note"] = f"Master lake currently locked by active writer ({type(exc).__name__})"

    ref_dir = get_reference_dir()
    ref_ok = (ref_dir / "stadiums.json").exists() and (ref_dir / "league_priors.json").exists()
    if not ref_ok:
        issues.append("缺少 L0 参考主数据 database/reference/{stadiums,league_priors}.json")

    eng_health = get_engine_health_contracts()
    app_contracts_ok = all(
        callable(fn)
        for fn in (
            build_all_radar_outputs,
            render_markdown_report,
            render_html_report,
            render_match_preview_markdown,
            render_match_review_markdown,
        )
    )
    contracts_ok = bool(eng_health.get("contracts_callable")) and app_contracts_ok
    if not contracts_ok:
        issues.append("引擎或应用层契约函数缺失")

    ide_files = [
        "AGENTS.md",
        "GEMINI.md",
        ".cursor/rules/football-analyst.mdc",
        ".agent/skills/football-analyst/SKILL.md",
        "CLAUDE.md",
        ".github/copilot-instructions.md",
        ".windsurfrules",
        ".clinerules",
    ]
    ide_status: Dict[str, Dict[str, Any]] = {}
    for rel in ide_files:
        fp = root / rel
        exists = fp.exists() and fp.stat().st_size > 50
        txt = fp.read_text(encoding="utf-8") if exists else ""
        synced_e25 = ("2.5" in txt or "engine2_ml_readiness" in txt or "backtest-fatigue" in txt)
        ide_status[rel] = {"exists": exists, "engine25_synced": synced_e25}
        if not exists:
            issues.append(f"缺少 IDE 规范文件: {rel}")
        elif not synced_e25:
            warnings.append(f"IDE 规范文件尚未同步引擎 2.5: {rel}")

    status = "READY" if (not issues and not warnings) else ("READY_WITH_WARNINGS" if not issues else "NOT_READY")
    report = {
        "STATUS": status,
        "python_executable": sys.executable,
        "project_root": str(root),
        "team": cfg["team_name"],
        "packages": pkg_status,
        "architecture_layers": {
            "database_root": str(get_database_root()),
            "reference_ready": ref_ok,
            "params_dir": str(get_params_dir()),
            "team_db_path": str(target_db),
            "master_lake": lake_info,
            "log_root": str(get_log_root()),
            "output_root": str(get_output_dir()),
            "raw_archive": RawStore().summary(),
            "derived_cache": CacheManager().status(),
        },
        "engine_data": {
            "team_matches": m_cnt,
            "team_player_appearances": p_cnt,
            "team_shots": s_cnt,
            "public_corpus": corp_info,
        },
        "engine_registry": eng_health.get("registry", {}),
        "param_registry": eng_health.get("param_registry", {}),
        "engine_app_contracts_ok": contracts_ok,
        "ide_agent_files": ide_status,
        "issues": issues,
        "warnings": warnings,
    }
    logger.info("Doctor completed: status=%s, issues=%d, warnings=%d", status, len(issues), len(warnings))
    return report
