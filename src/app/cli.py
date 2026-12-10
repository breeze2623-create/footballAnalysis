from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.app.services.analysis_service import (
    run_fatigue_backtest_report,
    run_full_analysis,
    run_match_briefing,
    run_tactical_backtest_report,
)
from src.app.services.diagnostics_service import run_doctor, run_verify
from src.common.config import load_team_config
from src.common.logging_setup import RunAuditRecorder, get_logger, setup_logging
from src.ingestion.sync_service import (
    rebuild_corpus_db_from_raw,
    rebuild_opponent_dbs_from_raw,
    rebuild_team_db_from_raw,
    sync_league_corpus,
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
        }
    elif opponents:
        res = rebuild_opponent_dbs_from_raw()
    elif corpus:
        res = rebuild_corpus_db_from_raw(cfg, corpus_db_path=corpus_db_path)
    else:
        res = rebuild_team_db_from_raw(cfg, db_path=db_path)
    print(json.dumps(res, ensure_ascii=False, indent=2))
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Football Quant Dual-Engine CLI (V3.2 Multi-Engine Locked Architecture: Storage + Contracts + Engines 1/2/2.5/3 + Broadcaster App + Independent Logs)"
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
    p_reb.add_argument("--all", dest="rebuild_all", action="store_true", help="一次性离线重建主队库 + 对手库 + 语料库")

    p_ver = sub.add_parser("verify", help="确定性数据完整性与字段映射自检闸门")
    p_ver.add_argument("--team", default="ac_milan")

    p_doc = sub.add_parser("doctor", help="五维全栈架构自检（日志 / 数据库 / 引擎注册表 / 应用 / 多 IDE 规范）")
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

    p_bt = sub.add_parser("backtest-fatigue", help="在联网联赛语料库上运行 Engine 2.5 ML 个体体能模型 Walk-Forward 回测")
    p_bt.add_argument("--team", default="ac_milan")
    p_bt.add_argument("--players", nargs="*", default=None, help="指定逐轮回放的球员姓名列表")
    p_bt.add_argument("--no-auto-sync", action="store_true", help="若联赛语料库缺失则报错而非自动联网同步")

    p_btt = sub.add_parser("backtest-tactical", help="在联网联赛语料库上运行 Engine 3 战术对位与主帅画像 Walk-Forward 消融回测")
    p_btt.add_argument("--team", default="ac_milan")
    p_btt.add_argument("--min-prior", type=int, default=4, help="每支球队最低前置样本场次（默认 4）")
    p_btt.add_argument("--max-matches", type=int, default=120, help="最大滚动评测场次上限（默认 120）")
    p_btt.add_argument("--no-auto-sync", action="store_true", help="若联赛语料库缺失则报错而非自动联网同步")

    p_cache = sub.add_parser("cache", help="查看或清理 L3/L4 可复用衍生缓存（绝不删除原始归档、核心库与历史赛前快照）")
    p_cache.add_argument("--action", choices=["status", "clear"], default="status")

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    run_id = setup_logging(log_level=args.log_level, console=True)

    if args.cmd == "cache":
        with RunAuditRecorder(cmd="cache", team="", run_id=run_id, extra={"action": args.action}):
            cmd_cache(args.action)
        return

    cfg = load_cfg(args.team)
    with RunAuditRecorder(cmd=args.cmd, team=args.team, run_id=run_id):
        if args.cmd == "sync":
            cmd_sync(cfg, args.limit, args.headed)
        elif args.cmd == "sync-corpus":
            cmd_sync_corpus(cfg, teams_limit=args.teams, matches_per_team=args.matches_per_team, headed=args.headed)
        elif args.cmd == "rebuild-db":
            cmd_rebuild_db(cfg, corpus=args.corpus, opponents=args.opponents, rebuild_all=args.rebuild_all)
        elif args.cmd == "verify":
            cmd_verify(cfg)
        elif args.cmd == "doctor":
            cmd_doctor(cfg)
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
