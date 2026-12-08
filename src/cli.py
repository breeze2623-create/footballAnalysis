import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from src.db import get_conn, upsert_row
from src.engine1_talent import run_engine1
from src.engine2_fatigue import run_engine2
from src.engine2_ml_readiness import (
    build_causal_feature_panel,
    build_causal_match_physical_audit,
    replay_team_player_trajectories,
    run_engine2_ml_readiness,
)
from src.fetcher_fotmob import (
    FotMobFetcher,
    _parse_utc,
    _to_int,
    extract_fixtures,
    extract_league_teams,
    parse_and_store_league_baselines,
    parse_and_store_match,
    parse_and_store_match_both_teams,
)
from src.fetcher_tm import sync_tm_injuries
from src.match_radar import build_all_radar_outputs, build_post_match_review, build_pre_match_preview
from src.paths import get_charts_dir, get_config_path, get_corpus_db_path, get_output_dir, get_project_root, get_raw_dir
from src.report_renderer import (
    generate_all_charts,
    render_html_report,
    render_markdown_report,
    render_match_preview_html,
    render_match_preview_markdown,
    render_match_review_html,
    render_match_review_markdown,
    render_radar_svg,
    render_readiness_quadrant_svg,
    save_radar_png,
    save_readiness_quadrant_png,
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


def cmd_sync_corpus(
    cfg: dict,
    teams_limit: int = 20,
    matches_per_team: int = 30,
    headed: bool = False,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """同步全联赛多队全赛事去重连贯语料至独立 data/corpus.duckdb（不污染单队 quant.duckdb）。"""
    import time as _time

    target_db = Path(corpus_db_path) if corpus_db_path is not None else get_corpus_db_path()
    conn = get_conn(target_db)
    raw_dir = get_raw_dir()
    tid_primary = int(cfg["fotmob_team_id"])

    with FotMobFetcher(headless=not headed, raw_dir=raw_dir) as fetcher:
        lg_cache = raw_dir / f"league_{cfg['fotmob_league_id']}.json"
        if lg_cache.exists() and (_time.time() - lg_cache.stat().st_mtime) < 21600:
            lg_raw = json.loads(lg_cache.read_text(encoding="utf-8"))
        else:
            lg_raw = fetcher.fetch_league_table(cfg["fotmob_league_id"], cfg["fotmob_league_slug"])

        b_cnt = parse_and_store_league_baselines(conn, lg_raw, cfg)
        league_teams = extract_league_teams(lg_raw)
        # 确保主球队始终排在首位
        league_teams.sort(key=lambda t: (0 if t["team_id"] == tid_primary else 1, t["team_id"]))
        selected_teams = league_teams[:max(int(teams_limit), 1)]
        print(f"[1/3] 语料目标：{len(selected_teams)} 支球队（基准表 {b_cnt} 队）...")

        unique_fixtures: Dict[int, Dict[str, Any]] = {}
        for idx, tinfo in enumerate(selected_teams, 1):
            t_id = int(tinfo["team_id"])
            t_cache = raw_dir / f"team_{t_id}.json"
            try:
                if t_cache.exists() and (_time.time() - t_cache.stat().st_mtime) < 21600:
                    t_raw = json.loads(t_cache.read_text(encoding="utf-8"))
                else:
                    t_raw = fetcher.fetch_team_overview(t_id, tinfo["slug"])
                fin, _ = extract_fixtures(t_raw)
                comp_fin = [
                    fx for fx in fin
                    if "friendl" not in str((fx.get("tournament") or {}).get("name") or "").lower()
                ]
                for fx in comp_fin[-matches_per_team:]:
                    mid = _to_int(fx.get("id"), 0)
                    if mid > 0 and mid not in unique_fixtures:
                        unique_fixtures[mid] = fx
                print(f"  [{idx}/{len(selected_teams)}] {tinfo['name']} ({t_id}): {len(comp_fin)} 场正式完赛 -> 累计唯一比赛 {len(unique_fixtures)}")
            except Exception as e:
                print(f"  [跳过球队] {tinfo['name']} ({t_id}): {e}")

        # 按开球时间正序拉取去重后的全赛事比赛详情
        ordered_fx = sorted(
            unique_fixtures.values(),
            key=lambda x: str((x.get("status") or {}).get("utcTime") or ""),
        )
        print(f"[2/3] 增量拉取并解析 {len(ordered_fx)} 场唯一正式全赛事比赛（已缓存秒过）...")
        ok_matches, ok_team_rows = 0, 0
        for idx, fx in enumerate(ordered_fx, 1):
            mid = _to_int(fx.get("id"), 0)
            try:
                raw = fetcher.fetch_match_details(mid, page_url=fx.get("pageUrl"))
                if raw:
                    n_sides = parse_and_store_match_both_teams(conn, raw)
                    if n_sides > 0:
                        ok_matches += 1
                        ok_team_rows += n_sides
            except Exception as e:
                print(f"  [跳过异常比赛] match_id={mid}: {e}")
            if idx % 20 == 0 or idx == len(ordered_fx):
                print(f"  进度 {idx}/{len(ordered_fx)} | 成功入库比赛={ok_matches}, 队场记录={ok_team_rows}")

    p_cnt = conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE minutes_played > 0").fetchone()[0]
    inj_cnt = conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE injured_sub_out = TRUE").fetchone()[0]
    unavail_cnt = conn.execute("SELECT COUNT(*) FROM fact_player_unavailable WHERE unavail_type = 'injury'").fetchone()[0]
    summary = {
        "corpus_db": str(target_db),
        "teams_selected": len(selected_teams),
        "unique_matches_stored": ok_matches,
        "team_match_contexts": ok_team_rows,
        "player_appearances": int(p_cnt),
        "injured_sub_outs": int(inj_cnt),
        "injury_unavail_records": int(unavail_cnt),
    }
    print("[3/3] ✅ 全赛事连贯训练语料同步完成：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def cmd_verify(cfg: dict, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """确定性数据完整性自检，供任意 IDE/Agent 判断是否需要修补字段映射。"""
    conn = get_conn(db_path)
    tid = cfg["fotmob_team_id"]
    m_df = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ?", [tid]).df()
    s_df = conn.execute(
        "SELECT * FROM fact_shot_events WHERE match_id IN (SELECT match_id FROM fact_matches_all_comps WHERE team_id = ?)",
        [tid],
    ).df()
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
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    fmt: str = "all",
    render_charts: bool = True,
) -> Dict[str, Any]:
    conn = get_conn(db_path)
    corpus_conn = None
    if corpus_db_path is not None and Path(corpus_db_path).exists():
        corpus_conn = get_conn(Path(corpus_db_path))
    elif db_path is None:
        default_corpus = get_corpus_db_path()
        if default_corpus.exists():
            corpus_conn = get_conn(default_corpus)

    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = target_out / "charts" if out_dir is not None else get_charts_dir()

    engine1 = run_engine1(conn, cfg)
    engine2 = run_engine2(conn, cfg)

    corpus_panel = None
    if corpus_conn is not None:
        corpus_panel, _ = build_causal_feature_panel(corpus_conn, cfg)

    engine2_ml = run_engine2_ml_readiness(
        conn, cfg, corpus_conn=None if corpus_panel is not None else corpus_conn,
        precomputed_corpus_panel=corpus_panel,
    )
    physical_audit = build_causal_match_physical_audit(
        conn,
        cfg,
        target_match_id=review_match_id,
        corpus_conn=None if corpus_panel is not None else corpus_conn,
        precomputed_corpus_panel=corpus_panel,
    )
    radar_bundle = build_all_radar_outputs(
        conn,
        cfg,
        engine1,
        engine2,
        review_match_id=review_match_id,
        preview_opponent=preview_opponent,
        preview_is_home=preview_is_home,
        engine2_ml=engine2_ml,
        physical_audit=physical_audit,
    )

    # 100% V2.1 backwards-compatible JSON contract + MECE radar/match + Engine 2.5 ML readiness extensions
    report: Dict[str, Any] = {
        "team": cfg["team_name"],
        "meta": {
            "schema_version": "2.5-mece-radar-ml-readiness",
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
        "engine2_ml_readiness": engine2_ml,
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


def cmd_backtest_fatigue(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    replay_players: Optional[list] = None,
) -> Dict[str, Any]:
    """运行 Engine 2.5 严格时间前向滚动回测（Walk-Forward）与重点球员逐轮回放验证。"""
    conn = get_conn(db_path)
    target_corpus = Path(corpus_db_path) if corpus_db_path is not None else get_corpus_db_path()
    corpus_conn = get_conn(target_corpus) if target_corpus.exists() else None
    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)

    ml_res = run_engine2_ml_readiness(conn, cfg, corpus_conn=corpus_conn, include_backtest=True)
    default_players = replay_players or ["Adrien Rabiot", "Gonçalo Ramos", "Mike Maignan", "Luka Modrić", "Diego Moreira"]
    replays = replay_team_player_trajectories(conn, cfg, default_players, corpus_conn=corpus_conn)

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

    # Render concise Markdown summary
    bt = payload.get("walk_forward_backtest") or {}
    md_lines = [
        f"# {cfg['team_name']} 引擎 2.5 ML 个体体能模型 Walk-Forward 回测报告",
        "",
        f"- **训练语料**：`{payload['train_source']}`（外场 `{payload['train_outfield_rows']}` / 门将 `{payload['train_gk_rows']}` 条有效出场）",
        f"- **自动胜出冠军模型**：`{payload['champion_model']}` ｜ 80% 保形区间半宽 `{payload['conformal_q80_sigma']}σ`",
        "",
    ]
    if bt.get("available") and bt.get("models"):
        md_lines.extend([
            f"## 1. 严格时间前向滚动基准对比（OOF `n={bt['oof_samples']}`，`{bt['oof_folds']}` 折，机能下滑事件 `{bt['drop_events_count']}` 次，公开伤退/伤缺事件 `{bt['public_injury_events_count']}` 次）",
            "",
            "| 模型 | MAE (↓优) | RMSE (↓优) | Spearman IC (↑优) | 机能下滑 AUROC (↑优) | Top-20% 机能下滑 Lift | 公开伤退 AUROC | Top-20% 伤退 Lift |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mname, m in bt["models"].items():
            inj_lift_s = f"{m['top20_injury_lift']:.2f}×" if m["top20_injury_lift"] is not None else "—"
            md_lines.append(
                f"| **{mname}** | {m['mae']:.4f} | {m['rmse']:.4f} | {m['spearman_ic']:+.4f} | "
                f"{m['drop_auroc'] if m['drop_auroc'] is not None else '—'} | {m['top20_drop_lift']:.2f}× | "
                f"{m['injury_onset_auroc'] if m['injury_onset_auroc'] is not None else '—'} | "
                f"{inj_lift_s} |"
            )
        comp = bt.get("composite_readiness_oof")
        if comp:
            comp_inj_lift_s = f"{comp['top20_injury_lift']:.2f}×" if comp.get("top20_injury_lift") is not None else "—"
            md_lines.append(
                f"| **E25_Composite_Readiness (0-100)** | — | — | {comp['spearman_ic']:+.4f} | "
                f"{comp['drop_auroc'] if comp['drop_auroc'] is not None else '—'} | {comp['top20_drop_lift']:.2f}× | "
                f"{comp['injury_onset_auroc'] if comp['injury_onset_auroc'] is not None else '—'} | "
                f"{comp_inj_lift_s} |"
            )
    md_lines.extend(["", "## 2. 重点球员赛前逐轮盲测回放（严格仅用开球前数据）", ""])
    for pname, rows in replays.items():
        if not rows:
            continue
        md_lines.extend([
            f"### {pname}",
            "| 日期 | 对手 | 角色 | 分钟 | 原始/等效14d | ATL / ACWR | 充沛度 | 机能趋势 | 赛前就绪分 | 象限 | 当场实测 y_ath | 伤退 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ])
        for x in rows:
            md_lines.append(
                f"| {x['date']} | {x['opponent']} | {x['role']} | {x['mins']}m | "
                f"{x['raw_mins_14d']}m / {x['eq_mins_14d']:.0f}m | {x['atl_eq']:.0f} / {x['acwr']:.2f} | "
                f"{x['freshness']:.1f} | {x['trend_score']:.1f} | **{x['pre_match_readiness']:.1f}** | "
                f"{x['quadrant']} | {x['observed_y_ath']:+.2f} | {'⚠️ 是' if x['injured_sub_out_in_match'] else '否'} |"
            )
        md_lines.append("")

    out_md = target_out / f"{cfg['team_key']}_fatigue_backtest.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"✅ ML 体能 Walk-Forward 回测报告已生成：{out_json} & {out_md}")
    return payload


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
) -> Dict[str, Any]:
    """Dedicated Pre-Match Preview (本场期望值 + 引擎2.5) or Post-Match Review (实际值 + 修正值 + 体能审计) output."""
    conn = get_conn(db_path)
    corpus_conn = None
    if corpus_db_path is not None and Path(corpus_db_path).exists():
        corpus_conn = get_conn(Path(corpus_db_path))
    elif db_path is None:
        default_corpus = get_corpus_db_path()
        if default_corpus.exists():
            corpus_conn = get_conn(default_corpus)

    target_out = Path(out_dir) if out_dir is not None else get_output_dir()
    target_out.mkdir(parents=True, exist_ok=True)
    charts_dir = target_out / "charts" if out_dir is not None else get_charts_dir()
    charts_dir.mkdir(parents=True, exist_ok=True)

    team_key = cfg["team_key"]
    team_name = cfg["team_name"]

    if mode == "preview":
        engine2 = run_engine2(conn, cfg)
        engine2_ml = run_engine2_ml_readiness(conn, cfg, corpus_conn=corpus_conn, include_backtest=False)
        payload = build_pre_match_preview(
            conn,
            cfg,
            engine2,
            opponent_name_override=opponent,
            is_home_override=is_home,
            engine2_ml=engine2_ml,
        )
        payload["engine2_ml_readiness"] = engine2_ml
        stem = f"{team_key}_match_preview"
        svg_radar = ""
        svg_quadrant = ""
        chart_files: Dict[str, Optional[str]] = {}
        if payload.get("available") and render_charts:
            fx = payload["fixture"]
            hl = payload["match_expected"]["headline"]
            title = f"{team_name} 赛前预测雷达图：本场期望值 vs 赛季基准"
            sub = f"{fx['competition']} | {fx['venue_label']} vs {fx['opponent']} | 期望NPxG {hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f}"
            svg_radar = render_radar_svg(title, sub, payload["axes"], payload["radar_series"])
            svg_path = charts_dir / f"{stem}_radar.svg"
            png_path = charts_dir / f"{stem}_radar.png"
            svg_path.write_text(svg_radar, encoding="utf-8")
            png_ok = save_radar_png(png_path, title, sub, payload["axes"], payload["radar_series"])
            chart_files["svg"] = f"charts/{svg_path.name}"
            chart_files["png"] = f"charts/{png_path.name}" if png_ok else None

            if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
                q_title = f"{team_name} 赛前引擎2.5：个体体能充沛度 vs 运动机能四象限图"
                q_sub = f"{fx['competition']} | {fx['venue_label']} vs {fx['opponent']} | 冠军模型: {engine2_ml.get('champion_model', '—')}"
                svg_quadrant = render_readiness_quadrant_svg(q_title, q_sub, engine2_ml["players"])
                q_svg_p = charts_dir / f"{stem}_readiness.svg"
                q_png_p = charts_dir / f"{stem}_readiness.png"
                q_svg_p.write_text(svg_quadrant, encoding="utf-8")
                q_png_ok = save_readiness_quadrant_png(q_png_p, q_title, q_sub, engine2_ml["players"])
                chart_files["readiness_svg"] = f"charts/{q_svg_p.name}"
                chart_files["readiness_png"] = f"charts/{q_png_p.name}" if q_png_ok else None

            payload["chart_files"] = chart_files

        out_json = target_out / f"{stem}.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✅ 赛前期望分析 JSON 已生成：{out_json}")
        if fmt in ("all", "md"):
            out_md = target_out / f"{stem}.md"
            out_md.write_text(render_match_preview_markdown(team_name, payload, engine2_ml, chart_files), encoding="utf-8")
            print(f"✅ 赛前预测简报 Markdown 已生成：{out_md}")
        if fmt in ("all", "html"):
            out_html = target_out / f"{stem}.html"
            out_html.write_text(
                render_match_preview_html(team_name, payload, engine2_ml, svg_radar=svg_radar, svg_quadrant=svg_quadrant),
                encoding="utf-8",
            )
            print(f"✅ 赛前预测简报 HTML 已生成：{out_html}")
        return payload

    # mode == "review"
    physical_audit = build_causal_match_physical_audit(conn, cfg, target_match_id=match_id, corpus_conn=corpus_conn)
    payload = build_post_match_review(conn, cfg, match_id=match_id, physical_audit=physical_audit)
    mid_tag = payload.get("match_info", {}).get("match_id", match_id or "latest")
    stem = f"{team_key}_match_review_{mid_tag}"
    svg_radar = ""
    chart_files = {}
    if payload.get("available") and render_charts:
        mi = payload["match_info"]
        hl = payload["headline"]
        title = f"{team_name} 赛后复盘雷达图：本场实际值 vs 赛后修正值"
        sub = (
            f"{mi['competition']} | {mi['venue_label']} vs {mi['opponent']} ({mi['score']}) | "
            f"实际NPxG {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}"
        )
        svg_radar = render_radar_svg(title, sub, payload["axes"], payload["radar_series"])
        svg_path = charts_dir / f"{stem}_radar.svg"
        png_path = charts_dir / f"{stem}_radar.png"
        svg_path.write_text(svg_radar, encoding="utf-8")
        png_ok = save_radar_png(png_path, title, sub, payload["axes"], payload["radar_series"])
        chart_files = {
            "svg": f"charts/{svg_path.name}",
            "png": f"charts/{png_path.name}" if png_ok else None,
        }
        payload["chart_files"] = chart_files

    out_json = target_out / f"{stem}.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 赛后复盘分析 JSON 已生成：{out_json}")
    if fmt in ("all", "md"):
        out_md = target_out / f"{stem}.md"
        out_md.write_text(render_match_review_markdown(team_name, payload, chart_files), encoding="utf-8")
        print(f"✅ 赛后复盘简报 Markdown 已生成：{out_md}")
    if fmt in ("all", "html"):
        out_html = target_out / f"{stem}.html"
        out_html.write_text(render_match_review_html(team_name, payload, svg_radar=svg_radar), encoding="utf-8")
        print(f"✅ 赛后复盘简报 HTML 已生成：{out_html}")
    return payload


def cmd_doctor(
    cfg: dict,
    db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Full-stack Engine + Application + Multi-IDE (Antigravity / Cursor / Claude / Codex) self-check command.
    Verifies runtime deps, DuckDB databases, Engine 1/2/2.5 contracts, Application renderers, and IDE rules sync.
    """
    root = get_project_root()
    issues: List[str] = []
    warnings: List[str] = []

    # 1. Runtime & Python dependencies
    required_pkgs = ["duckdb", "pandas", "numpy", "scipy", "sklearn", "matplotlib", "playwright"]
    pkg_status = {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in required_pkgs}
    missing_pkgs = [p for p, ok in pkg_status.items() if not ok]
    if missing_pkgs:
        issues.append(f"缺少依赖包: {', '.join(missing_pkgs)}")

    # 2. Data Engine (Main DB + Public League Corpus DB)
    conn = get_conn(db_path)
    tid = cfg["fotmob_team_id"]
    m_cnt = int(conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?", [tid]).fetchone()[0])
    p_cnt = int(conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE team_id = ?", [tid]).fetchone()[0])
    s_cnt = int(conn.execute("SELECT COUNT(*) FROM fact_shot_events WHERE team_id = ?", [tid]).fetchone()[0])
    if m_cnt == 0:
        warnings.append("主库尚未同步完赛记录，请运行 sync")

    corp_path = Path(corpus_db_path) if corpus_db_path is not None else get_corpus_db_path()
    corp_info: Dict[str, Any] = {"exists": corp_path.exists(), "path": str(corp_path)}
    if corp_path.exists():
        c_conn = get_conn(corp_path)
        corp_info["matches"] = int(c_conn.execute("SELECT COUNT(DISTINCT match_id) FROM fact_team_match_context").fetchone()[0])
        corp_info["player_rows"] = int(c_conn.execute("SELECT COUNT(*) FROM fact_player_match").fetchone()[0])
        corp_info["injured_sub_outs"] = int(c_conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE injured_sub_out = TRUE").fetchone()[0])
    else:
        warnings.append("尚未构建全联赛语料库 data/corpus.duckdb（可运行 sync-corpus 提升引擎 2.5 泛化力）")

    # 3. Engine <-> Application Contracts
    contracts_ok = all(
        callable(fn)
        for fn in (
            run_engine1,
            run_engine2,
            run_engine2_ml_readiness,
            build_causal_match_physical_audit,
            build_all_radar_outputs,
            render_markdown_report,
            render_html_report,
            render_match_preview_markdown,
            render_match_review_markdown,
        )
    )
    if not contracts_ok:
        issues.append("引擎或应用层契约函数缺失")

    # 4. Multi-IDE / Agent Instruction Sync (Antigravity / Cursor / Claude / Codex / Copilot / Windsurf / Cline)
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
        "engine_data": {
            "team_matches": m_cnt,
            "team_player_appearances": p_cnt,
            "team_shots": s_cnt,
            "public_corpus": corp_info,
        },
        "engine_app_contracts_ok": contracts_ok,
        "ide_agent_files": ide_status,
        "issues": issues,
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Football Quant Dual-Engine CLI (V2.5 Engine + MECE Application + Multi-IDE)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="从 FotMob 与 Transfermarkt 增量同步赛程、对手基准、比赛与伤病数据")
    p_sync.add_argument("--team", default="ac_milan")
    p_sync.add_argument("--limit", type=int, default=15)
    p_sync.add_argument("--headed", action="store_true")

    p_corp = sub.add_parser("sync-corpus", help="同步全联赛多队全赛事公开去重连贯语料至 data/corpus.duckdb（供 ML 体能模型训练与回测）")
    p_corp.add_argument("--team", default="ac_milan", help="主参考球队配置（用于确定联赛 league_id）")
    p_corp.add_argument("--teams", type=int, default=20, help="同步联赛内球队数量（默认 20 队全量）")
    p_corp.add_argument("--matches-per-team", type=int, default=30, help="每队拉取最近完赛场数上限")
    p_corp.add_argument("--headed", action="store_true")

    p_ver = sub.add_parser("verify", help="确定性数据完整性与字段映射自检闸门")
    p_ver.add_argument("--team", default="ac_milan")

    p_doc = sub.add_parser("doctor", help="全栈引擎 + 应用层 + Antigravity/Cursor 多 IDE 环境一键自检")
    p_doc.add_argument("--team", default="ac_milan")

    p_ana = sub.add_parser("analyze", help="运行双引擎 + 引擎 2.5 并输出 JSON + MECE雷达图 + 四象限图 + Markdown + HTML 完整报告")
    p_ana.add_argument("--team", default="ac_milan")
    p_ana.add_argument("--match-id", type=int, default=None, help="指定赛后复盘场次 match_id（默认最新完赛）")
    p_ana.add_argument("--opponent", type=str, default=None, help="覆盖赛前预测对手名称")
    p_ana.add_argument("--away", action="store_true", help="与 --opponent 配合指定客场")
    p_ana.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_ana.add_argument("--no-charts", action="store_true", help="仅输出纯文本/JSON，跳过图表渲染")

    p_match = sub.add_parser("match", help="单场专项分析：preview(本场期望值+引擎2.5) 或 review(本场实际值+赛后修正值+体能审计)")
    p_match.add_argument("--team", default="ac_milan")
    p_match.add_argument("--mode", choices=["preview", "review"], required=True)
    p_match.add_argument("--match-id", type=int, default=None, help="review 模式指定 match_id（默认最新完赛）")
    p_match.add_argument("--opponent", type=str, default=None, help="preview 模式手动指定对手名")
    p_match.add_argument("--away", action="store_true", help="preview 模式指定为客场")
    p_match.add_argument("--format", choices=["all", "json", "md", "html"], default="all")
    p_match.add_argument("--no-charts", action="store_true", help="跳过图表渲染")

    p_bt = sub.add_parser("backtest-fatigue", help="运行 Engine 2.5 ML 个体体能模型的严格 Walk-Forward 回测与重点球员逐轮回放")
    p_bt.add_argument("--team", default="ac_milan")
    p_bt.add_argument("--players", nargs="*", default=None, help="指定逐轮回放的球员姓名列表")

    args = ap.parse_args(argv)
    cfg = load_cfg(args.team)
    if args.cmd == "sync":
        cmd_sync(cfg, args.limit, args.headed)
    elif args.cmd == "sync-corpus":
        cmd_sync_corpus(cfg, teams_limit=args.teams, matches_per_team=args.matches_per_team, headed=args.headed)
    elif args.cmd == "verify":
        cmd_verify(cfg)
    elif args.cmd == "doctor":
        cmd_doctor(cfg)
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
            fmt=args.format,
            render_charts=not args.no_charts,
        )
    elif args.cmd == "backtest-fatigue":
        cmd_backtest_fatigue(cfg, replay_players=args.players)


if __name__ == "__main__":
    main()
