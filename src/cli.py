import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from src.db import get_conn, upsert_row
from src.engine1_talent import run_engine1
from src.engine2_fatigue import run_engine2
from src.fetcher_fotmob import (
    FotMobFetcher,
    _parse_utc,
    _to_int,
    extract_fixtures,
    parse_and_store_league_baselines,
    parse_and_store_match,
)
from src.fetcher_tm import sync_tm_injuries
from src.match_radar import build_all_radar_outputs, build_post_match_review, build_pre_match_preview
from src.paths import get_charts_dir, get_config_path, get_output_dir
from src.report_renderer import (
    generate_all_charts,
    render_html_report,
    render_markdown_report,
    render_radar_svg,
    save_radar_png,
)


def load_cfg(team_key: str) -> dict:
    cfg_path = get_config_path(team_key)
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到球队配置文件: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def cmd_sync(cfg: dict, limit: int, headed: bool, db_path: Optional[Path] = None) -> None:
    conn = get_conn(db_path)
    tid = cfg["fotmob_team_id"]
    with FotMobFetcher(headless=not headed) as fetcher:
        print(f"[1/4] 拉取 {cfg['team_name']} 全赛事赛程...")
        team_raw = fetcher.fetch_team_overview(tid, cfg["fotmob_team_slug"])
        finished, nxt = extract_fixtures(team_raw)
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


def cmd_verify(cfg: dict, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """确定性数据完整性自检，供任意 IDE/Agent 判断是否需要修补字段映射。"""
    conn = get_conn(db_path)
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
    return result


def cmd_analyze(
    cfg: dict,
    db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    fmt: str = "all",
    render_charts: bool = True,
) -> Dict[str, Any]:
    conn = get_conn(db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = target_out / "charts" if out_dir is not None else get_charts_dir()

    engine1 = run_engine1(conn, cfg)
    engine2 = run_engine2(conn, cfg)
    radar_bundle = build_all_radar_outputs(
        conn,
        cfg,
        engine1,
        engine2,
        review_match_id=review_match_id,
        preview_opponent=preview_opponent,
        preview_is_home=preview_is_home,
    )

    # 100% V2.1 backwards-compatible JSON contract + MECE radar/match extensions
    report: Dict[str, Any] = {
        "team": cfg["team_name"],
        "meta": {
            "schema_version": "2.2-mece-radar",
            "team_key": cfg["team_key"],
            "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "bayesian_k": cfg["bayesian_k"],
            "league_prior_npxg": cfg["league_prior_npxg"],
            "league_prior_npxga": cfg["league_prior_npxga"],
            "min_player_minutes": cfg["min_player_minutes"],
            "sliding_window_minutes": cfg["sliding_window_minutes"],
        },
        "engine1": engine1,
        "engine2": engine2,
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
    print(f"✅ 双引擎 JSON 报告已生成：{out_json}")

    if fmt in ("all", "md"):
        md_text = render_markdown_report(report, artifacts)
        out_md = target_out / f"{cfg['team_key']}_report.md"
        out_md.write_text(md_text, encoding="utf-8")
        print(f"✅ MECE 雷达+明细 Markdown 报告已生成：{out_md}")

    if fmt in ("all", "html"):
        html_text = render_html_report(report, artifacts)
        out_html = target_out / f"{cfg['team_key']}_report.html"
        out_html.write_text(html_text, encoding="utf-8")
        print(f"✅ 单文件交互式 HTML 仪表盘已生成：{out_html}")

    return report


def cmd_match(
    cfg: dict,
    mode: str,
    match_id: Optional[int] = None,
    opponent: Optional[str] = None,
    is_home: Optional[bool] = None,
    db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Dedicated Pre-Match Preview (本场期望值) or Post-Match Review (本场实际值 + 赛后修正值) output."""
    conn = get_conn(db_path)
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = target_out / "charts" if out_dir is not None else get_charts_dir()
    charts_dir.mkdir(parents=True, exist_ok=True)

    team_key = cfg["team_key"]
    team_name = cfg["team_name"]

    if mode == "preview":
        engine2 = run_engine2(conn, cfg)
        payload = build_pre_match_preview(
            conn, cfg, engine2, opponent_name_override=opponent, is_home_override=is_home
        )
        stem = f"{team_key}_match_preview"
        if payload.get("available"):
            fx = payload["fixture"]
            hl = payload["match_expected"]["headline"]
            title = f"{team_name} 赛前预测雷达图：本场期望值 vs 赛季基准"
            sub = f"{fx['competition']} | {fx['venue_label']} vs {fx['opponent']} | 期望NPxG {hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f}"
            svg_str = render_radar_svg(title, sub, payload["axes"], payload["radar_series"])
            svg_path = charts_dir / f"{stem}_radar.svg"
            png_path = charts_dir / f"{stem}_radar.png"
            svg_path.write_text(svg_str, encoding="utf-8")
            png_ok = save_radar_png(png_path, title, sub, payload["axes"], payload["radar_series"])
            payload["chart_files"] = {
                "svg": f"charts/{svg_path.name}",
                "png": f"charts/{png_path.name}" if png_ok else None,
            }
        out_json = target_out / f"{stem}.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✅ 赛前期望分析已生成：{out_json}")
        return payload

    # mode == "review"
    payload = build_post_match_review(conn, cfg, match_id=match_id)
    mid_tag = payload.get("match_info", {}).get("match_id", match_id or "latest")
    stem = f"{team_key}_match_review_{mid_tag}"
    if payload.get("available"):
        mi = payload["match_info"]
        hl = payload["headline"]
        title = f"{team_name} 赛后复盘雷达图：本场实际值 vs 赛后修正值"
        sub = (
            f"{mi['competition']} | {mi['venue_label']} vs {mi['opponent']} ({mi['score']}) | "
            f"实际NPxG {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}"
        )
        svg_str = render_radar_svg(title, sub, payload["axes"], payload["radar_series"])
        svg_path = charts_dir / f"{stem}_radar.svg"
        png_path = charts_dir / f"{stem}_radar.png"
        svg_path.write_text(svg_str, encoding="utf-8")
        png_ok = save_radar_png(png_path, title, sub, payload["axes"], payload["radar_series"])
        payload["chart_files"] = {
            "svg": f"charts/{svg_path.name}",
            "png": f"charts/{png_path.name}" if png_ok else None,
        }
    out_json = target_out / f"{stem}.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 赛后复盘分析（实际值+修正值）已生成：{out_json}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description="Football Quant Dual-Engine CLI (V2.2 MECE Radar + Multi-IDE)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="从 FotMob 与 Transfermarkt 增量同步赛程、对手基准、比赛与伤病数据")
    p_sync.add_argument("--team", default="ac_milan")
    p_sync.add_argument("--limit", type=int, default=15)
    p_sync.add_argument("--headed", action="store_true")

    p_ver = sub.add_parser("verify", help="确定性数据完整性与字段映射自检闸门")
    p_ver.add_argument("--team", default="ac_milan")

    p_ana = sub.add_parser("analyze", help="运行双引擎并输出 JSON + MECE雷达图 + Markdown + HTML 完整报告")
    p_ana.add_argument("--team", default="ac_milan")
    p_ana.add_argument("--match-id", type=int, default=None, help="指定赛后复盘场次 match_id（默认最新完赛）")
    p_ana.add_argument("--opponent", type=str, default=None, help="覆盖赛前预测对手名称")
    p_ana.add_argument("--away", action="store_true", help="与 --opponent 配合指定客场")
    p_ana.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_ana.add_argument("--no-charts", action="store_true", help="仅输出纯文本/JSON，跳过图表渲染")

    p_match = sub.add_parser("match", help="单场专项分析：preview(本场期望值) 或 review(本场实际值+赛后修正值)")
    p_match.add_argument("--team", default="ac_milan")
    p_match.add_argument("--mode", choices=["preview", "review"], required=True)
    p_match.add_argument("--match-id", type=int, default=None, help="review 模式指定 match_id（默认最新完赛）")
    p_match.add_argument("--opponent", type=str, default=None, help="preview 模式手动指定对手名")
    p_match.add_argument("--away", action="store_true", help="preview 模式指定为客场")

    args = ap.parse_args(argv)
    cfg = load_cfg(args.team)
    if args.cmd == "sync":
        cmd_sync(cfg, args.limit, args.headed)
    elif args.cmd == "verify":
        cmd_verify(cfg)
    elif args.cmd == "analyze":
        cmd_analyze(
            cfg,
            review_match_id=args.match_id,
            preview_opponent=args.opponent,
            preview_is_home=(False if args.away else None),
            fmt=args.format,
            render_charts=not args.no_charts,
        )
    elif args.cmd == "match":
        cmd_match(
            cfg,
            mode=args.mode,
            match_id=args.match_id,
            opponent=args.opponent,
            is_home=(False if args.away else None),
        )


if __name__ == "__main__":
    main()
