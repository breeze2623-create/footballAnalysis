from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.app.services.analysis_service import (
    run_fatigue_backtest_report,
    run_full_analysis,
    run_match_briefing,
)
from src.app.services.diagnostics_service import run_doctor, run_verify
from src.common.config import load_team_config
from src.common.logging_setup import RunAuditRecorder, get_logger, setup_logging
from src.ingestion.sync_service import (
    rebuild_corpus_db_from_raw,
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
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    res = (
        rebuild_corpus_db_from_raw(cfg, corpus_db_path=corpus_db_path)
        if corpus
        else rebuild_team_db_from_raw(cfg, db_path=db_path)
    )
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
) -> Dict[str, Any]:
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
    )


def cmd_backtest_fatigue(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    replay_players: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return run_fatigue_backtest_report(
        cfg,
        db_path=db_path,
        corpus_db_path=corpus_db_path,
        out_dir=out_dir,
        replay_players=replay_players,
    )


def cmd_cache(action: str) -> Dict[str, Any]:
    cm = CacheManager()
    res = cm.clear() if action == "clear" else cm.status()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Football Quant Dual-Engine CLI (V3.1 Layered Architecture: Storage + Engine + Broadcaster App + Independent Logs)"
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

    p_ver = sub.add_parser("verify", help="确定性数据完整性与字段映射自检闸门")
    p_ver.add_argument("--team", default="ac_milan")

    p_doc = sub.add_parser("doctor", help="五维全栈架构自检（日志 / 数据库 / 引擎 / 应用 / 多 IDE 规范）")
    p_doc.add_argument("--team", default="ac_milan")

    p_ana = sub.add_parser("analyze", help="运行双引擎 + 引擎 2.5 并输出 JSON + MECE雷达图 + 四象限图 + 解说级赛前/赛后 + HTML 完整报告")
    p_ana.add_argument("--team", default="ac_milan")
    p_ana.add_argument("--match-id", type=int, default=None, help="指定赛后复盘场次 match_id（默认最新完赛）")
    p_ana.add_argument("--opponent", type=str, default=None, help="覆盖赛前预测对手名称")
    p_ana.add_argument("--away", action="store_true", help="与 --opponent 配合指定客场")
    p_ana.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_ana.add_argument("--no-charts", action="store_true", help="仅输出纯文本/JSON，跳过图表渲染")
    p_ana.add_argument("--no-fetch-opponent", action="store_true", help="禁用对手细粒度数据自动联网抓取（纯离线模式）")

    p_match = sub.add_parser("match", help="单场专业解说专项报告：preview(球员预期+双向战术+比分剧本) 或 review(赛前赛后差异+预期偏差+亮败笔+Insights+数据更新)")
    p_match.add_argument("--team", default="ac_milan")
    p_match.add_argument("--mode", choices=["preview", "review"], required=True)
    p_match.add_argument("--match-id", type=int, default=None, help="review 模式指定 match_id（默认最新完赛）")
    p_match.add_argument("--opponent", type=str, default=None, help="preview 模式手动指定对手名")
    p_match.add_argument("--away", action="store_true", help="preview 模式指定为客场")
    p_match.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_match.add_argument("--no-charts", action="store_true", help="跳过图表渲染")
    p_match.add_argument("--no-fetch-opponent", action="store_true", help="禁用对手细粒度数据自动联网抓取（纯离线模式）")

    p_bt = sub.add_parser("backtest-fatigue", help="运行 Engine 2.5 ML 个体体能模型的严格 Walk-Forward 回测与重点球员逐轮回放")
    p_bt.add_argument("--team", default="ac_milan")
    p_bt.add_argument("--players", nargs="*", default=None, help="指定逐轮回放的球员姓名列表")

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
            cmd_rebuild_db(cfg, corpus=args.corpus)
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
            )
        elif args.cmd == "backtest-fatigue":
            cmd_backtest_fatigue(cfg, out_dir=args.out_dir, replay_players=args.players)


if __name__ == "__main__":
    main()
