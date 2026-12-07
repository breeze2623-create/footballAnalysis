"""Command line entry.

Report, scout and sandbox commands run on the standard library alone. The data commands
(sync / verify / analyze) need a browser driver, a database and network access, so they
import those dependencies only when they run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_cfg(team_key: str) -> dict:
    return json.loads(Path(f"config/{team_key}.json").read_text(encoding="utf-8"))

def cmd_sync(cfg: dict, limit: int, headed: bool, exclude_match_ids: list[int] | None = None) -> None:
    from src.db import get_conn, upsert_row
    from src.fetcher_fotmob import (
        FotMobFetcher, extract_fixtures, parse_and_store_league_baselines,
        parse_and_store_match, _parse_utc, _to_int,
    )
    from src.fetcher_tm import sync_tm_injuries

    conn = get_conn()
    tid = cfg["fotmob_team_id"]
    exclude_set = set(exclude_match_ids or [])
    for ex_mid in exclude_set:
        conn.execute("DELETE FROM fact_shot_events WHERE match_id = ?", [ex_mid])
        conn.execute("DELETE FROM fact_player_match WHERE match_id = ? AND team_id = ?", [ex_mid, tid])
        conn.execute("DELETE FROM fact_matches_all_comps WHERE match_id = ? AND team_id = ?", [ex_mid, tid])

    with FotMobFetcher(headless=not headed) as fetcher:
        print(f"[1/4] 拉取 {cfg['team_name']} 全赛事赛程...")
        team_raw = fetcher.fetch_team_overview(tid, cfg["fotmob_team_slug"])
        finished, nxt = extract_fixtures(team_raw)
        if exclude_set:
            finished = [f for f in finished if _to_int(f.get("id"), 0) not in exclude_set]
            print(f"  ✓ 已排除指定场次 match_id={sorted(exclude_set)}")
        target_fx = finished[-limit:]

        # 存储下一场赛程与对手上次完赛时间（计算 Rest Differential）
        if nxt:
            h_id = _to_int(nxt.get("home", {}).get("id"), 0)
            a_id = _to_int(nxt.get("away", {}).get("id"), 0)
            is_h = (h_id == tid)
            opp_id = a_id if is_h else h_id
            opp_name = str(nxt.get("away" if is_h else "home", {}).get("name", ""))
            opp_last_ko = None
            if opp_id > 0:
                try:
                    opp_raw = fetcher.fetch_team_overview(opp_id, "opp")
                    opp_fin, _ = extract_fixtures(opp_raw)
                    if opp_fin:
                        opp_last_ko = _parse_utc(opp_fin[-1].get("status", {}).get("utcTime"))
                except Exception:
                    pass
            upsert_row(conn, "meta_upcoming_fixture", {
                "team_id": tid, "next_match_id": _to_int(nxt.get("id"), 0),
                "next_opponent_id": opp_id, "next_opponent_name": opp_name,
                "next_competition": str(nxt.get("tournament", {}).get("name", "")),
                "next_kickoff_utc": _parse_utc(nxt.get("status", {}).get("utcTime")),
                "next_is_home": is_h, "opp_last_kickoff_utc": opp_last_ko,
                "updated_utc": datetime.now(timezone.utc).replace(tzinfo=None),
            })

        print(f"[2/4] 拉取联赛对手 xG 基准表 (league_id={cfg['fotmob_league_id']})...")
        lg_raw = fetcher.fetch_league_table(cfg["fotmob_league_id"], cfg["fotmob_league_slug"])
        b_cnt = parse_and_store_league_baselines(conn, lg_raw, cfg)
        print(f"  ✓ 写入对手基准：{b_cnt} 支球队")

        print(f"[3/4] 增量拉取最近 {len(target_fx)} 场完赛详情...")
        ok = 0
        for fx in target_fx:
            mid = _to_int(fx.get("id"), 0)
            raw = fetcher.fetch_match_details(mid, page_url=fx.get("pageUrl"))
            if raw and parse_and_store_match(conn, raw, tid):
                ok += 1
                print(f"  ✓ match_id={mid}")
        print(f"  ✓ FotMob 完赛入库：{ok}/{len(target_fx)} 场")

    print("[4/4] 同步 Transfermarkt 伤病表...")
    tm_n = sync_tm_injuries(conn, cfg["transfermarkt_club_id"], cfg["transfermarkt_slug"])
    print(f"  ✓ TM 伤病更新：{tm_n} 条")

def cmd_verify(cfg: dict) -> None:
    """确定性数据完整性自检，供 Cursor 判断是否需要修补字段映射。"""
    from src.db import get_conn

    conn = get_conn()
    tid = cfg["fotmob_team_id"]
    m_df = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ?", [tid]).df()
    s_df = conn.execute("SELECT * FROM fact_shot_events").df()
    p_df = conn.execute("SELECT * FROM fact_player_match WHERE team_id = ? AND minutes_played > 0", [tid]).df()
    opp_n = conn.execute("SELECT COUNT(*) FROM dim_opponent_baselines").fetchone()[0]

    issues = []
    if m_df.empty:
        issues.append("fact_matches_all_comps 为空")
    else:
        valid = m_df[m_df["imputed_flag"] == 0]
        if valid.empty:
            issues.append("所有场次均未抓到 xG（检查 _flatten_team_stats 字段名）")
        else:
            for col in ["xg_for", "xgot_for", "own_half_passes_for", "opp_half_passes_for", "def_actions_for"]:
                if (valid[col] > 0).mean() < 0.5:
                    issues.append(f"球队字段 {col} 非零覆盖率 <50%，请检查 data/raw/match_*.json 映射")

    if p_df.empty:
        issues.append("fact_player_match 无出场记录")
    else:
        for col in ["rating", "passes_total", "dribbled_past", "possession_lost"]:
            if (p_df[col] > 0).sum() == 0:
                issues.append(f"球员字段 {col} 全为 0，请核对 playerStats 键名")

    bounds = {}
    if not s_df.empty:
        bounds = {
            "x_min_max": [round(float(s_df["x"].min()), 1), round(float(s_df["x"].max()), 1)],
            "y_min_max": [round(float(s_df["y"].min()), 1), round(float(s_df["y"].max()), 1)],
        }

    result = {
        "STATUS": "PASS" if not issues else "NEEDS_FIELD_PATCH",
        "counts": {
            "matches": len(m_df), "shots": len(s_df),
            "player_appearances": len(p_df), "opponent_baselines": int(opp_n),
        },
        "shot_coord_bounds": bounds,
        "issues": issues,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

def cmd_analyze(cfg: dict) -> None:
    from src.db import get_conn
    from src.engine1_talent import run_engine1
    from src.engine2_fatigue import run_engine2

    conn = get_conn()
    report = {
        "team": cfg["team_name"],
        "engine1": run_engine1(conn, cfg),
        "engine2": run_engine2(conn, cfg),
        "manual_gate_reminder": "第10项人工一票否决闸门（更衣室关系/续约心态/主帅信任度）严禁入模，须结合线下信息人工核验。",
    }
    out_file = OUT_DIR / f"{cfg['team_key']}_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 双引擎报告已生成：{out_file}")

def main():
    # Reports are Chinese text; a console on a legacy code page must not crash while printing them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Football Quant Dual-Engine CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "verify", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--team", default="ac_milan")
        if name == "sync":
            p.add_argument("--limit", type=int, default=15)
            p.add_argument("--headed", action="store_true")
            p.add_argument("--exclude-match-id", type=int, action="append", default=[])

    # Scout
    p_scout = sub.add_parser("scout", help="球探查询（player/compare/rank/gaps）")
    p_scout.add_argument("--mode", choices=["player", "compare", "rank", "gaps"], required=True)
    p_scout.add_argument("--player", action="append", default=[])
    p_scout.add_argument("--team", default=None)
    p_scout.add_argument("--vs", default=None)
    p_scout.add_argument("--line", default=None)
    p_scout.add_argument("--by", default="rating_avg_15m")
    p_scout.add_argument("--limit", type=int, default=10)
    p_scout.add_argument("--home", default="ac_milan")
    p_scout.add_argument("--away", default="parma")

    # Detailed match reports (primary). `brief` kept as deprecated alias.
    p_report = sub.add_parser("report", help="赛前/赛中/赛后详细报告（含汇总+全量雷达/MetricCard，不略缩）")
    p_report.add_argument("--phase", choices=["pre", "live", "post"], required=True)
    p_report.add_argument("--home", default="ac_milan")
    p_report.add_argument("--away", default="parma")
    p_report.add_argument("--snapshot", default=None, help="live/post 快照路径")
    p_report.add_argument("--audit", default=None, help="post 可选 audit 路径")

    p_brief = sub.add_parser("brief", help="[已弃用] 请改用 report；行为等同详细报告")
    p_brief.add_argument("--phase", choices=["pre", "live", "post"], required=True)
    p_brief.add_argument("--home", default="ac_milan")
    p_brief.add_argument("--away", default="parma")
    p_brief.add_argument("--snapshot", default=None, help="live/post 快照路径")
    p_brief.add_argument("--audit", default=None, help="post 可选 audit 路径")

    # Scenario validation
    p_sim = sub.add_parser("simulate", help="球探+赛事三段模拟验收")
    p_sim.add_argument("--home", default="ac_milan")
    p_sim.add_argument("--away", default="parma")
    p_sim.add_argument("--ht", default="outputs/ac_milan_vs_parma_ht_20261206.json")
    p_sim.add_argument("--ft", default="data/fixtures/match_5749770_ft.json")
    p_sim.add_argument("--audit", default="outputs/ac_milan_vs_parma_audit_20261206.json")

    sub.add_parser("accept", help="真人级硬验收（human-grade pytest）")
    sub.add_parser("strict-accept", help="对抗+真人+simulate 代码硬验收 harness")

    # Sandbox commands: standard library only, no network (see src/portable.py).
    sub.add_parser("doctor", help="检查程序包是否完整、样例报告能否在当前环境复现")
    sub.add_parser("inventory", help="列出已有数据的球队和比赛，以及现在能生成的报告")
    p_ingest = sub.add_parser("ingest", help="把上传的数据文件按内容识别后放到程序读取的位置")
    p_ingest.add_argument("paths", nargs="+")
    p_show = sub.add_parser("show", help="原文打印报告（Markdown 版）的某个章节")
    p_show.add_argument("path")
    p_show.add_argument("--section", default=None)
    p_show.add_argument("--player", default=None)
    p_show.add_argument("--part", type=int, default=1)
    p_package = sub.add_parser("package", help="打包成可以上传到聊天沙箱的 zip")
    p_package.add_argument("--out", default=None)

    args = ap.parse_args()

    if args.cmd in ("doctor", "inventory", "ingest", "show", "package"):
        from src import portable
        if args.cmd == "doctor":
            raise SystemExit(portable.doctor())
        if args.cmd == "inventory":
            raise SystemExit(portable.inventory())
        if args.cmd == "ingest":
            raise SystemExit(portable.ingest(args.paths))
        if args.cmd == "show":
            raise SystemExit(portable.show(args.path, args.section, args.part, args.player))
        out = Path(args.out) if args.out else portable.DEFAULT_ZIP
        print(json.dumps(portable.build_package(out), ensure_ascii=False, indent=2))
        return

    if args.cmd in ("sync", "verify", "analyze"):
        cfg = load_cfg(args.team)
        if args.cmd == "sync":
            cmd_sync(cfg, args.limit, args.headed, args.exclude_match_id)
        elif args.cmd == "verify":
            cmd_verify(cfg)
        elif args.cmd == "analyze":
            cmd_analyze(cfg)
        return

    if args.cmd == "scout":
        from src.scout.query import scout_compare, scout_matchup_gaps, scout_player, scout_rank
        if args.mode == "player":
            if not args.player:
                raise SystemExit("--player 必填")
            res = scout_player(args.player[0], team_key=args.team, vs_team=args.vs)
        elif args.mode == "compare":
            if len(args.player) < 2:
                raise SystemExit("compare 需要至少两个 --player")
            res = scout_compare(args.player)
        elif args.mode == "rank":
            if not args.team:
                raise SystemExit("rank 需要 --team")
            res = scout_rank(args.team, line=args.line, by=args.by, limit=args.limit)
        else:
            res = scout_matchup_gaps(args.home, args.away)
        print(json.dumps({"validation": res.get("validation"), "output_path": res.get("output_path")}, ensure_ascii=False, indent=2))
        return

    if args.cmd in ("report", "brief"):
        if args.cmd == "brief":
            print(
                "WARNING: `brief` 已弃用，请改用 `python -m src.cli report ...`；本次仍生成详细报告（不略缩）。",
                file=sys.stderr,
            )
        if args.phase == "pre":
            from src.briefing.pre import build_pre_brief
            res = build_pre_brief(args.home, args.away)
        elif args.phase == "live":
            from src.briefing.live import build_live_brief
            snap = args.snapshot or "outputs/ac_milan_vs_parma_ht_20261206.json"
            res = build_live_brief(args.home, args.away, snap)
        else:
            from src.briefing.post import build_post_brief
            snap = args.snapshot or "data/fixtures/match_5749770_ft.json"
            res = build_post_brief(args.home, args.away, snap, audit_path=args.audit)
        print(json.dumps({
            "document_kind": res.get("document_kind"),
            "phase": res.get("phase"),
            "validation": res.get("validation"),
            "output_path": res.get("output_path"),
            "json_path": res.get("json_path"),
            "coach_artifacts": res.get("coach_artifacts"),
            "insights": len(res.get("insights", [])),
            "players_home": len((res.get("players") or {}).get("home") or []),
            "players_away": len((res.get("players") or {}).get("away") or []),
            "player_radars": len((res.get("radars") or {}).get("players") or {}),
            "team_radars": len((res.get("radars") or {}).get("teams") or {}),
        }, ensure_ascii=False, indent=2))
        return

    if args.cmd == "simulate":
        from src.sim.scenario_validate import run_simulation
        res = run_simulation(args.home, args.away, ht_path=args.ht, ft_path=args.ft, audit_path=args.audit)
        if res["STATUS"] != "PASS":
            raise SystemExit(1)
        return

    if args.cmd == "accept":
        from src.sim.human_accept import main as human_accept_main
        raise SystemExit(human_accept_main())

    if args.cmd == "strict-accept":
        from src.sim.strict_acceptance_harness import main as strict_main
        raise SystemExit(strict_main())

if __name__ == "__main__":
    main()
