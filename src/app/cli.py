from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.app.services.acceptance_service import run_four_pillar_acceptance
from src.app.services.analysis_service import (
    run_fatigue_backtest_report,
    run_full_analysis,
    run_match_briefing,
    run_tactical_backtest_report,
)
from src.app.services.compatibility_service import (
    format_breaking_change_approval_notice,
    run_compatibility_check,
)
from src.app.services.diagnostics_service import run_doctor, run_verify
from src.app.services.optimization_service import (
    run_autonomous_optimization_workflow,
    run_declarative_intent,
)
from src.common.config import load_team_config, resolve_or_build_team_config
from src.common.logging_setup import RunAuditRecorder, get_logger, setup_logging
from src.contracts.intent_protocol import ExecutionMode
from src.engine.facade import get_param_store
from src.ingestion.sync_service import (
    get_lake_status,
    rebuild_corpus_db_from_raw,
    rebuild_lake_from_raw,
    rebuild_opponent_dbs_from_raw,
    rebuild_team_db_from_raw,
    sync_league_corpus,
    sync_league_season_to_lake,
    sync_team_data,
)
from src.storage.cache_store import CacheManager

logger = get_logger("app.cli")


def load_cfg(team_key: str) -> dict:
    return load_team_config(team_key)


def cmd_sync(cfg: dict, limit: int, headed: bool, db_path: Optional[Path] = None) -> Dict[str, Any]:
    res = sync_team_data(cfg, limit=limit, headed=headed, db_path=db_path)
    logger.info("sync done: %s", res)
    return res


def cmd_sync_corpus(
    cfg: dict,
    teams_limit: int = 20,
    matches_per_team: int = 30,
    headed: bool = False,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    res = sync_league_corpus(
        cfg,
        teams_limit=teams_limit,
        matches_per_team=matches_per_team,
        headed=headed,
        corpus_db_path=corpus_db_path,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def cmd_rebuild_db(
    cfg: dict,
    corpus: bool = False,
    opponents: bool = False,
    rebuild_all: bool = False,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if rebuild_all:
        res: Dict[str, Any] = {
            "team": rebuild_team_db_from_raw(cfg, db_path=db_path),
            "opponents": rebuild_opponent_dbs_from_raw(),
            "corpus": rebuild_corpus_db_from_raw(cfg, corpus_db_path=corpus_db_path),
            "lake": rebuild_lake_from_raw(cfg=cfg),
        }
    elif opponents:
        res = rebuild_opponent_dbs_from_raw()
    elif corpus:
        res = rebuild_corpus_db_from_raw(cfg, corpus_db_path=corpus_db_path)
    else:
        res = rebuild_team_db_from_raw(cfg, db_path=db_path)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return res


def cmd_verify(cfg: dict, db_path: Optional[Path] = None) -> Dict[str, Any]:
    result = run_verify(cfg, db_path=db_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def cmd_doctor(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    report = run_doctor(cfg, db_path=db_path, corpus_db_path=corpus_db_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def cmd_analyze(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    fmt: str = "all",
    render_charts: bool = True,
    auto_fetch_opponent: Optional[bool] = None,
) -> Dict[str, Any]:
    return run_full_analysis(
        cfg,
        db_path=db_path,
        corpus_db_path=corpus_db_path,
        out_dir=out_dir,
        review_match_id=review_match_id,
        preview_opponent=preview_opponent,
        preview_is_home=preview_is_home,
        fmt=fmt,
        render_charts=render_charts,
        auto_fetch_opponent=auto_fetch_opponent,
    )


def cmd_match(
    cfg: dict,
    mode: str,
    match_id: Optional[int] = None,
    opponent: Optional[str] = None,
    is_home: Optional[bool] = None,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    fmt: str = "all",
    render_charts: bool = True,
    auto_fetch_opponent: Optional[bool] = None,
    formation_override: Optional[str] = None,
    rest_players_override: Optional[List[str]] = None,
    as_of_utc: Optional[str] = None,
    verified_intel: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    parsed_as_of = None
    if as_of_utc:
        from datetime import datetime

        parsed_as_of = datetime.fromisoformat(str(as_of_utc).replace("Z", "")).replace(tzinfo=None)
    return run_match_briefing(
        cfg,
        mode=mode,
        match_id=match_id,
        opponent=opponent,
        is_home=is_home,
        db_path=db_path,
        corpus_db_path=corpus_db_path,
        out_dir=out_dir,
        fmt=fmt,
        render_charts=render_charts,
        auto_fetch_opponent=auto_fetch_opponent,
        formation_override=formation_override,
        rest_players_override=rest_players_override,
        as_of_utc=parsed_as_of,
        verified_intel=verified_intel,
    )


def cmd_backtest_fatigue(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    replay_players: Optional[List[str]] = None,
    auto_sync_corpus: bool = True,
) -> Dict[str, Any]:
    return run_fatigue_backtest_report(
        cfg,
        db_path=db_path,
        corpus_db_path=corpus_db_path,
        out_dir=out_dir,
        replay_players=replay_players,
        auto_sync_corpus=auto_sync_corpus,
    )


def cmd_backtest_tactical(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    min_prior_matches: int = 4,
    max_eval_matches: int = 120,
    auto_sync_corpus: bool = True,
) -> Dict[str, Any]:
    return run_tactical_backtest_report(
        cfg,
        db_path=db_path,
        corpus_db_path=corpus_db_path,
        out_dir=out_dir,
        min_prior_matches=min_prior_matches,
        max_eval_matches=max_eval_matches,
        auto_sync_corpus=auto_sync_corpus,
    )


def cmd_cache(action: str) -> Dict[str, Any]:
    cm = CacheManager()
    res = cm.clear() if action == "clear" else cm.status()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def cmd_lake(
    cfg: dict,
    action: str = "status",
    league: Optional[str] = None,
    teams_limit: int = 20,
    matches_per_team: Optional[int] = None,
    all_comps: bool = False,
    cross_seasons: bool = False,
    headed: bool = False,
) -> Dict[str, Any]:
    if action == "rebuild":
        res = rebuild_lake_from_raw(cfg=cfg)
    elif action == "sync":
        from src.app.services.optimization_service import resolve_league_spec

        lg_id, lg_slug = resolve_league_spec(league, cfg)
        res = sync_league_season_to_lake(
            cfg=cfg,
            league_id=lg_id,
            league_slug=lg_slug,
            teams_limit=teams_limit,
            matches_per_team=matches_per_team,
            competition_only=not all_comps,
            season_only=not cross_seasons,
            allow_network=True,
            headed=headed,
        )
    else:
        res = get_lake_status()
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return res


def cmd_compat_check() -> Dict[str, Any]:
    rep = run_compatibility_check()
    out = rep.to_dict()
    if rep.requires_user_confirmation:
        out["approval_notice_markdown"] = format_breaking_change_approval_notice(rep)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def _parse_cli_mode(mode_arg: Optional[str], no_network: bool = False) -> ExecutionMode:
    if mode_arg:
        m = mode_arg.strip().lower()
        if m in ("live", "live_strict"):
            return ExecutionMode.LIVE_STRICT
        if m in ("offline", "offline_deterministic"):
            return ExecutionMode.OFFLINE_DETERMINISTIC
        if m in ("causal", "causal_replay"):
            return ExecutionMode.CAUSAL_REPLAY
    return ExecutionMode.OFFLINE_DETERMINISTIC if no_network else ExecutionMode.LIVE_STRICT


def cmd_accept(
    cfg: dict,
    pillars: Optional[List[str]] = None,
    match_id: Optional[int] = None,
    mode: str = "live",
) -> Dict[str, Any]:
    eff_mode = _parse_cli_mode(mode)
    sc = run_four_pillar_acceptance(
        cfg=cfg,
        pillars=pillars,
        review_match_id=match_id,
        execution_mode=eff_mode,
        allow_network=(eff_mode == ExecutionMode.LIVE_STRICT),
    )
    out = sc.to_dict()
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return out


def cmd_params(
    action: str = "list",
    scope: str = "league:serie_a",
    engine_id: Optional[str] = None,
    to_version: Optional[str] = None,
    league: Optional[str] = None,
) -> Dict[str, Any]:
    pstore = get_param_store()
    if action == "diff":
        lg = league or (scope.split(":", 1)[1] if ":" in scope else "serie_a")
        res = pstore.diff_against_defaults(league_slug=lg)
    elif action == "rollback":
        if not engine_id:
            raise ValueError("--engine is required for `params --action rollback`")
        res = pstore.rollback(scope=scope, engine_id=engine_id, to_version=to_version)
    else:
        res = pstore.list_packs()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def cmd_optimize(
    cfg: dict,
    league: Optional[str] = None,
    teams_limit: int = 20,
    matches_per_team: Optional[int] = None,
    all_comps: bool = False,
    cross_seasons: bool = False,
    targets: Optional[List[str]] = None,
    scope: Optional[str] = None,
    n_trials: int = 40,
    n_folds: int = 5,
    embargo_days: int = 3,
    seed: int = 42,
    no_network: bool = False,
    mode: Optional[str] = None,
    create_pr: bool = False,
    dry_run: bool = False,
    apply_local: bool = False,
    instruction: str = "",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    eff_mode = _parse_cli_mode(mode, no_network=no_network)
    res = run_autonomous_optimization_workflow(
        cfg=cfg,
        league=league,
        teams_limit=teams_limit,
        matches_per_team=matches_per_team,
        competition_only=not all_comps,
        season_only=not cross_seasons,
        target_engines=targets,
        param_scope=scope,
        n_trials=n_trials,
        n_outer_folds=n_folds,
        embargo_days=embargo_days,
        random_seed=seed,
        allow_network=(not no_network and eff_mode == ExecutionMode.LIVE_STRICT),
        create_pr=create_pr,
        dry_run=dry_run,
        apply_local=apply_local,
        instruction=instruction,
        out_dir=out_dir,
        execution_mode=eff_mode,
    )
    # Emit clean compact summary to stdout JSON (full details persisted in optimization_report.json & .md)
    rq_aud = (((res.get("acceptance") or {}).get("pillars") or {}).get("report_quality") or {}).get("metrics", {}).get("integrity_audit")
    summary = {
        "run_id": res.get("run_id"),
        "decision": res.get("decision"),
        "execution_mode": res.get("execution_mode"),
        "evaluation_protocol": ((res.get("calibration") or {}).get("evaluation") or {}).get("evaluation_protocol"),
        "param_scope": res.get("param_scope"),
        "promoted_engines": (res.get("calibration") or {}).get("promoted_engines", []),
        "compatibility_status": (res.get("compatibility") or {}).get("status"),
        "acceptance_overall_passed": (res.get("acceptance") or {}).get("overall_passed"),
        "acceptance_pillars": {
            k: {"passed": v.get("passed"), "score": v.get("score")}
            for k, v in ((res.get("acceptance") or {}).get("pillars") or {}).items()
        },
        "integrity_audit": rq_aud,
        "pr_delivery": res.get("pr_delivery"),
        "report_md_path": res.get("report_md_path"),
        "report_json_path": res.get("report_json_path"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return res


def cmd_run_intent(
    cfg: Optional[dict],
    spec_input: str,
    out_dir: Optional[Path] = None,
    team_hint: Optional[str] = None,
) -> Dict[str, Any]:
    raw_txt = str(spec_input).strip()
    if raw_txt.startswith("{"):
        spec_dict = json.loads(raw_txt)
    else:
        p = Path(raw_txt)
        if p.exists() and p.is_file():
            spec_dict = json.loads(p.read_text(encoding="utf-8"))
        else:
            spec_dict = json.loads(raw_txt)
    eff_cfg = cfg
    if eff_cfg is None:
        eff_cfg = resolve_or_build_team_config(
            team_key=str(spec_dict.get("team_key") or team_hint or "").strip() or None,
            team_id=int(spec_dict["team_id"]) if spec_dict.get("team_id") is not None else None,
            team_name=str(spec_dict.get("team_name") or "").strip() or None,
            league_slug=str(spec_dict.get("league") or "").strip() or None,
        )
    res = run_declarative_intent(spec_dict=spec_dict, cfg=eff_cfg, out_dir=out_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Football Quant Dual-Engine CLI (V4.0 Multi-Engine Platform: V2.1 + E2.5 ML + E3 Tactical + E4 Optuna Calibration + Master Lakehouse + Four-Pillar Acceptance)"
    )
    ap.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO", help="日志级别（写入独立 logs/ 与 stderr）")
    ap.add_argument("--out-dir", type=Path, default=None, help="覆盖默认 outputs/ 产物目录")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="从 FotMob 与 Transfermarkt 增量同步赛程、对手基准、比赛与伤病数据")
    p_sync.add_argument("--team", default="ac_milan")
    p_sync.add_argument("--limit", type=int, default=15)
    p_sync.add_argument("--headed", action="store_true")

    p_corp = sub.add_parser("sync-corpus", help="同步全联赛多队全赛事公开去重连贯语料至 database/duckdb/corpus/")
    p_corp.add_argument("--team", default="ac_milan", help="主参考球队配置（用于确定联赛 league_id）")
    p_corp.add_argument("--teams", type=int, default=20, help="同步联赛内球队数量（默认 20 队全量）")
    p_corp.add_argument("--matches-per-team", type=int, default=30, help="每队拉取最近完赛场数上限")
    p_corp.add_argument("--headed", action="store_true")

    p_reb = sub.add_parser("rebuild-db", help="纯离线从 database/raw/ 归档秒级重建 DuckDB（零网络/零 Playwright）")
    p_reb.add_argument("--team", default="ac_milan")
    p_reb.add_argument("--corpus", action="store_true", help="重建联赛多队语料库而非单队主库")
    p_reb.add_argument("--opponents", action="store_true", help="重建所有已缓存对手库 database/duckdb/opponents/")
    p_reb.add_argument("--lake", action="store_true", help="重建长期共享主历史库 database/duckdb/master/historical_lake.duckdb")
    p_reb.add_argument("--all", dest="rebuild_all", action="store_true", help="一次性离线重建主队库 + 对手库 + 语料库 + 长期主库")

    p_ver = sub.add_parser("verify", help="确定性数据完整性与字段映射自检闸门")
    p_ver.add_argument("--team", default="ac_milan")

    p_doc = sub.add_parser("doctor", help="全栈架构自检（日志 / 数据库 / 长期湖 / 参数仓 / 引擎注册表 / 应用 / 多 IDE 规范）")
    p_doc.add_argument("--team", default="ac_milan")

    p_ana = sub.add_parser("analyze", help="运行全套引擎（V2.1 + 引擎2.5 + 引擎3战术）并输出 JSON + 全套图表 + MD + HTML 报告")
    p_ana.add_argument("--team", default="ac_milan")
    p_ana.add_argument("--match-id", type=int, default=None, help="指定赛后复盘场次 match_id（默认最新完赛）")
    p_ana.add_argument("--opponent", type=str, default=None, help="覆盖赛前预测对手名称")
    p_ana.add_argument("--away", action="store_true", help="与 --opponent 配合指定客场")
    p_ana.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_ana.add_argument("--no-charts", action="store_true", help="仅输出纯文本/JSON，跳过图表渲染")
    p_ana.add_argument("--no-fetch-opponent", action="store_true", help="禁用对手细粒度数据自动联网抓取（纯离线模式）")

    p_match = sub.add_parser("match", help="单场专业解说专项报告：preview(赛前全维度+主帅博弈+环境+What-If) 或 review(赛后差异+偏差归因+主帅战术复盘+数据更新)")
    p_match.add_argument("--team", default="ac_milan")
    p_match.add_argument("--mode", choices=["preview", "review"], required=True)
    p_match.add_argument("--match-id", type=int, default=None, help="review 模式指定复盘场次；preview 模式若指定已完赛 match_id 则自动启用开球前严格因果回放（零泄露）")
    p_match.add_argument("--as-of", type=str, default=None, help="preview 模式指定历史截断时间（ISO UTC，如 2026-12-06T19:45:00）以启用严格零泄露回放")
    p_match.add_argument("--opponent", type=str, default=None, help="preview 模式手动指定对手名")
    p_match.add_argument("--away", action="store_true", help="preview 模式指定为客场")
    p_match.add_argument("--formation", type=str, default=None, help="preview 模式指定阵型推演（如 4-3-3 / 3-4-2-1）")
    p_match.add_argument("--rest-players", nargs="*", default=None, help="preview 模式指定轮休球员名单进行 What-If 推演")
    p_match.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_match.add_argument("--no-charts", action="store_true", help="跳过图表渲染")
    p_match.add_argument("--no-fetch-opponent", action="store_true", help="禁用对手细粒度数据自动联网抓取（纯离线模式）")
    p_match.add_argument("--intel-note", action="append", default=None, help="可选：已确认的场外/媒体信息（格式 '来源|内容' 或纯文本，可多次传入；绝不入模）")
    p_match.add_argument("--intel-json", type=str, default=None, help="可选：已确认场外信息的 JSON 文件路径（绝不入模）")

    p_bt = sub.add_parser("backtest-fatigue", help="在联网联赛语料库上运行 Engine 2.5 ML 个体体能模型 Walk-Forward 回测")
    p_bt.add_argument("--team", default="ac_milan")
    p_bt.add_argument("--players", nargs="*", default=None, help="指定逐轮回放的球员姓名列表")
    p_bt.add_argument("--no-auto-sync", action="store_true", help="若联赛语料库缺失则报错而非自动联网同步")

    p_btt = sub.add_parser("backtest-tactical", help="在联网联赛语料库上运行 Engine 3 战术对位与主帅画像 Walk-Forward 消融回测")
    p_btt.add_argument("--team", default="ac_milan")
    p_btt.add_argument("--min-prior", type=int, default=4, help="每支球队最低前置样本场次（默认 4）")
    p_btt.add_argument("--max-matches", type=int, default=120, help="最大滚动评测场次上限（默认 120）")
    p_btt.add_argument("--no-auto-sync", action="store_true", help="若联赛语料库缺失则报错而非自动联网同步")

    p_cache = sub.add_parser("cache", help="查看或清理 L3/L4 可复用衍生缓存（绝不删除原始归档、核心库、长期实验库与历史赛前快照）")
    p_cache.add_argument("--action", choices=["status", "clear"], default="status")

    p_lake = sub.add_parser("lake", help="V4.0 长期可复用主历史数据库（球员/教练/球队/全粒度比赛/时序积分榜）管理")
    p_lake.add_argument("--team", default="ac_milan")
    p_lake.add_argument("--action", choices=["status", "sync", "rebuild"], default="status")
    p_lake.add_argument("--league", type=str, default=None, help="联赛标识（如 serie-a / premier-league）")
    p_lake.add_argument("--teams", type=int, default=20)
    p_lake.add_argument("--matches-per-team", type=int, default=None)
    p_lake.add_argument("--all-comps", action="store_true", help="包含杯赛/欧战（默认仅目标联赛）")
    p_lake.add_argument("--cross-seasons", action="store_true", help="跨赛季回溯（默认仅本赛季）")
    p_lake.add_argument("--headed", action="store_true")

    p_opt = sub.add_parser("optimize", help="V4.0 Engine 4 Optuna 分层参数优化 + 长期库沉淀 + 兼容预检 + 四维验收 + 达标自动发 PR")
    p_opt.add_argument("--team", default="ac_milan", help="参考与验收球队配置")
    p_opt.add_argument("--league", type=str, default=None, help="目标训练联赛（默认取球队所属联赛，如 serie-a）")
    p_opt.add_argument("--teams", type=int, default=20, help="目标联赛球队数（默认 20 全量）")
    p_opt.add_argument("--matches-per-team", type=int, default=None, help="每队最大场次（不填则采集本赛季全部比赛）")
    p_opt.add_argument("--all-comps", action="store_true", help="包含球队所有赛事（默认仅采集本联赛比赛）")
    p_opt.add_argument("--cross-seasons", action="store_true", help="跨赛季（默认仅本赛季）")
    p_opt.add_argument("--targets", nargs="*", default=["all"], help="目标优化引擎列表（默认 all）")
    p_opt.add_argument("--scope", type=str, default=None, help="参数包作用域（默认 league:<slug>）")
    p_opt.add_argument("--n-trials", type=int, default=40, help="Optuna 每阶段试验次数")
    p_opt.add_argument("--n-folds", type=int, default=5, help="Purged Walk-Forward 外层折数")
    p_opt.add_argument("--embargo-days", type=int, default=3, help="Purge 隔离天数")
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--no-network", action="store_true", help="纯离线模式（仅复用本地长期库与 L1 RawStore）")
    p_opt.add_argument("--mode", choices=["live", "offline"], default=None, help="执行模式：live(LIVE_STRICT) 或 offline(OFFLINE_DETERMINISTIC)")
    p_opt.add_argument("--create-pr", action="store_true", help="达标并通过四维验收时自动创建分支并发起 GitHub PR")
    p_opt.add_argument("--dry-run", action="store_true", help="演练模式（不执行 git push / gh pr）")
    p_opt.add_argument("--apply-local", action="store_true", help="达标时直接写入本地 L0 参数包（不发 PR）")
    p_opt.add_argument("--instruction", type=str, default="", help="记录本次优化/迭代的用户指令")

    sub.add_parser("compat-check", help="V5.0 全引擎契约兼容性与 L2 破坏性变更提前确认闸门")

    p_acc = sub.add_parser("accept", help="V5.0 应用侧四维独立验收（准确度 / 报告质量 / 性能 / 架构稳定性，含零假绿门禁）")
    p_acc.add_argument("--team", default="ac_milan")
    p_acc.add_argument("--pillars", nargs="*", default=None, choices=["accuracy", "report_quality", "performance", "architecture_stability"])
    p_acc.add_argument("--match-id", type=int, default=None)
    p_acc.add_argument("--mode", choices=["live", "offline"], default="live", help="执行模式：live(LIVE_STRICT，自动补采并硬验收) 或 offline(OFFLINE_DETERMINISTIC)")

    p_int = sub.add_parser("run-intent", help="V5.0 声明式意图执行器（支持下游 Agent 灵活下发任意球队/联赛 acquire / iterate / report JSON 指令）")
    p_int.add_argument("--team", default=None, help="可选默认参考球队键（未填时自动从 spec 中的 team_key / team_id 解析，支持任意俱乐部）")
    p_int.add_argument("--spec", "--intent-json", dest="spec", type=str, required=True, help="JSON 文件路径或内联 JSON 字符串")

    p_par = sub.add_parser("params", help="V5.0 联赛级/全局版本化参数包查询、对比与秒级回滚")
    p_par.add_argument("--action", choices=["list", "diff", "rollback"], default="list")
    p_par.add_argument("--scope", type=str, default="league:serie_a")
    p_par.add_argument("--engine", type=str, default=None)
    p_par.add_argument("--to-version", type=str, default=None)
    p_par.add_argument("--league", type=str, default=None)

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    run_id = setup_logging(log_level=args.log_level, console=True)

    if args.cmd == "cache":
        with RunAuditRecorder(cmd="cache", team="", run_id=run_id, extra={"action": args.action}):
            cmd_cache(args.action)
        return
    if args.cmd == "compat-check":
        with RunAuditRecorder(cmd="compat-check", team="", run_id=run_id):
            cmd_compat_check()
        return
    if args.cmd == "params":
        with RunAuditRecorder(cmd="params", team="", run_id=run_id, extra={"action": args.action}):
            cmd_params(
                action=args.action,
                scope=args.scope,
                engine_id=args.engine,
                to_version=args.to_version,
                league=args.league,
            )
        return
    if args.cmd == "run-intent":
        with RunAuditRecorder(cmd="run-intent", team=str(args.team or "dynamic"), run_id=run_id):
            cmd_run_intent(None, spec_input=args.spec, out_dir=args.out_dir, team_hint=args.team)
        return

    cfg = load_cfg(args.team)
    with RunAuditRecorder(cmd=args.cmd, team=args.team, run_id=run_id):
        if args.cmd == "sync":
            cmd_sync(cfg, args.limit, args.headed)
        elif args.cmd == "sync-corpus":
            cmd_sync_corpus(cfg, teams_limit=args.teams, matches_per_team=args.matches_per_team, headed=args.headed)
        elif args.cmd == "rebuild-db":
            if getattr(args, "lake", False):
                res = rebuild_lake_from_raw(cfg=cfg)
                print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            else:
                cmd_rebuild_db(cfg, corpus=args.corpus, opponents=args.opponents, rebuild_all=args.rebuild_all)
        elif args.cmd == "verify":
            cmd_verify(cfg)
        elif args.cmd == "doctor":
            cmd_doctor(cfg)
        elif args.cmd == "lake":
            cmd_lake(
                cfg,
                action=args.action,
                league=args.league,
                teams_limit=args.teams,
                matches_per_team=args.matches_per_team,
                all_comps=args.all_comps,
                cross_seasons=args.cross_seasons,
                headed=args.headed,
            )
        elif args.cmd == "accept":
            cmd_accept(cfg, pillars=args.pillars, match_id=args.match_id, mode=args.mode)
        elif args.cmd == "optimize":
            cmd_optimize(
                cfg,
                league=args.league,
                teams_limit=args.teams,
                matches_per_team=args.matches_per_team,
                all_comps=args.all_comps,
                cross_seasons=args.cross_seasons,
                targets=args.targets,
                scope=args.scope,
                n_trials=args.n_trials,
                n_folds=args.n_folds,
                embargo_days=args.embargo_days,
                seed=args.seed,
                no_network=args.no_network,
                mode=args.mode,
                create_pr=args.create_pr,
                dry_run=args.dry_run,
                apply_local=args.apply_local,
                instruction=args.instruction,
                out_dir=args.out_dir,
            )
        elif args.cmd == "analyze":
            cmd_analyze(
                cfg,
                out_dir=args.out_dir,
                review_match_id=args.match_id,
                preview_opponent=args.opponent,
                preview_is_home=(False if args.away else None),
                fmt=args.format,
                render_charts=not args.no_charts,
                auto_fetch_opponent=(False if args.no_fetch_opponent else True),
            )
        elif args.cmd == "match":
            intel_items: List[Dict[str, Any]] = []
            if getattr(args, "intel_json", None):
                ij_p = Path(args.intel_json)
                if ij_p.exists():
                    loaded = json.loads(ij_p.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        intel_items.extend([x for x in loaded if isinstance(x, dict)])
                    elif isinstance(loaded, dict):
                        intel_items.append(loaded)
            for raw_n in (getattr(args, "intel_note", None) or []):
                s_n = str(raw_n or "").strip()
                if not s_n:
                    continue
                if "|" in s_n:
                    src_p, txt_p = s_n.split("|", 1)
                    intel_items.append({"source": src_p.strip(), "summary": txt_p.strip()})
                else:
                    intel_items.append({"source": "已确认公开消息", "summary": s_n})
            cmd_match(
                cfg,
                mode=args.mode,
                match_id=args.match_id,
                opponent=args.opponent,
                is_home=(False if args.away else None),
                out_dir=args.out_dir,
                fmt=args.format,
                render_charts=not args.no_charts,
                auto_fetch_opponent=(False if args.no_fetch_opponent else True),
                formation_override=args.formation,
                rest_players_override=args.rest_players,
                as_of_utc=args.as_of,
                verified_intel=(intel_items or None),
            )
        elif args.cmd == "backtest-fatigue":
            cmd_backtest_fatigue(
                cfg,
                out_dir=args.out_dir,
                replay_players=args.players,
                auto_sync_corpus=not args.no_auto_sync,
            )
        elif args.cmd == "backtest-tactical":
            cmd_backtest_tactical(
                cfg,
                out_dir=args.out_dir,
                min_prior_matches=args.min_prior,
                max_eval_matches=args.max_matches,
                auto_sync_corpus=not args.no_auto_sync,
            )


if __name__ == "__main__":
    main()
