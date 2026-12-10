from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.app.rendering.charts_png import (
    save_player_delta_png,
    save_post_match_physical_png,
    save_radar_png,
    save_readiness_quadrant_png,
    save_scoreline_forecast_png,
    save_tempo_15m_png,
    save_workload_png,
)
from src.app.rendering.charts_svg import (
    render_player_delta_svg,
    render_post_match_physical_svg,
    render_radar_svg,
    render_readiness_quadrant_svg,
    render_scoreline_forecast_svg,
    render_tempo_15m_svg,
    render_workload_svg,
)


def generate_all_charts(report: Dict[str, Any], charts_dir: Path, team_key: str) -> Dict[str, Dict[str, Any]]:
    """Generate SVG + PNG charts for Team, Five Channels, Pre-Match (+Scoreline), Post-Match (+Player Delta), 4 Lines, Engine 2 & Engine 2.5."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, Dict[str, Any]] = {}
    team_name = report.get("team", team_key)
    radars = report.get("radar_profiles", {})

    def _emit_radar(key: str, filename_stem: str, title: str, subtitle: str, axes: List[Dict[str, Any]], series: List[Dict[str, Any]]):
        svg_str = render_radar_svg(title, subtitle, axes, series)
        svg_path = charts_dir / f"{filename_stem}.svg"
        png_path = charts_dir / f"{filename_stem}.png"
        svg_path.write_text(svg_str, encoding="utf-8")
        png_ok = save_radar_png(png_path, title, subtitle, axes, series)
        artifacts[key] = {
            "title": title,
            "svg_rel": f"charts/{svg_path.name}",
            "png_rel": f"charts/{png_path.name}" if png_ok else None,
            "svg_inline": svg_str,
        }

    tr = radars.get("team_radar")
    if tr:
        e1t = report.get("engine1", {}).get("team_engine1", {})
        sub = f"覆盖 {e1t.get('matches_total', 0)} 场 (含xG {e1t.get('matches_with_xg', 0)} 场) | 贝叶斯平滑NPxG {e1t.get('bayesian_smoothed_npxg_pm', 0)} vs NPxGA {e1t.get('bayesian_smoothed_npxga_pm', 0)}"
        _emit_radar("team_radar", f"{team_key}_team_radar", f"{team_name} 赛季技战术 7 维雷达图", sub, tr["axes"], tr["radar_series"])

    fcr = radars.get("five_channels_radar")
    if fcr:
        sub = f"11v11 非点球射门横向五通道切片 | 满标尺 = {fcr.get('scale_max_npxg', 1.0)} NPxG"
        _emit_radar("five_channels_radar", f"{team_key}_channels_radar", f"{team_name} 横向五通道攻防切片雷达图", sub, fcr["axes"], fcr["radar_series"])

    prev = report.get("match_preview", {})
    if prev.get("available"):
        fx = prev["fixture"]
        hl = prev["match_expected"]["headline"]
        sub = (
            f"{fx['competition']} | {fx['venue_label']} vs {fx['opponent']} | "
            f"期望NPxG {hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f} (净值 {hl['expected_net_npxg']:+.2f})"
        )
        _emit_radar("match_preview_radar", f"{team_key}_match_preview_radar", f"{team_name} 赛前预测雷达图：本场期望值 vs 赛季基准", sub, prev["axes"], prev["radar_series"])

        sf = prev.get("scoreline_forecast")
        if isinstance(sf, dict) and sf.get("matrix_5x5"):
            sc_title = f"{team_name} vs {fx['opponent']} 赛前比分概率矩阵与胜平负分布"
            sc_sub = f"{fx['competition']} | {fx['venue_label']} | 期望进球 λ {sf.get('lambda_goals_for', 0):.2f} - {sf.get('lambda_goals_against', 0):.2f}"
            sc_svg = render_scoreline_forecast_svg(sc_title, sc_sub, team_name, fx["opponent"], sf)
            sc_svg_p = charts_dir / f"{team_key}_match_preview_scoreline.svg"
            sc_png_p = charts_dir / f"{team_key}_match_preview_scoreline.png"
            sc_svg_p.write_text(sc_svg, encoding="utf-8")
            sc_png_ok = save_scoreline_forecast_png(sc_png_p, sc_title, sc_sub, team_name, fx["opponent"], sf)
            artifacts["match_preview_scoreline"] = {
                "title": sc_title,
                "svg_rel": f"charts/{sc_svg_p.name}",
                "png_rel": f"charts/{sc_png_p.name}" if sc_png_ok else None,
                "svg_inline": sc_svg,
            }

    rev = report.get("match_review", {})
    if rev.get("available"):
        mi = rev["match_info"]
        hl = rev["headline"]
        sub = (
            f"{mi['competition']} | {mi['venue_label']} vs {mi['opponent']} ({mi['score']}) | "
            f"实际NPxG {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 赛后修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}"
        )
        _emit_radar("match_review_radar", f"{team_key}_match_review_radar", f"{team_name} 赛后复盘雷达图：本场实际值 vs 赛后修正值", sub, rev["axes"], rev["radar_series"])

        pe = rev.get("player_evaluation")
        if isinstance(pe, dict) and pe.get("available") and pe.get("chart_rows"):
            pd_title = f"{team_name} vs {mi['opponent']} ({mi['score']}) 本场球员实测 vs 期望偏差图"
            pd_sub = "严格零泄露赛前基线按实出分钟折算｜绿柱向右=超预期 ↑ · 红柱向左=低于预期 ↓"
            pd_svg = render_player_delta_svg(pd_title, pd_sub, pe["chart_rows"])
            pd_svg_p = charts_dir / f"{team_key}_match_review_player_delta.svg"
            pd_png_p = charts_dir / f"{team_key}_match_review_player_delta.png"
            pd_svg_p.write_text(pd_svg, encoding="utf-8")
            pd_png_ok = save_player_delta_png(pd_png_p, pd_title, pd_sub, pe["chart_rows"])
            artifacts["match_review_player_delta"] = {
                "title": pd_title,
                "svg_rel": f"charts/{pd_svg_p.name}",
                "png_rel": f"charts/{pd_png_p.name}" if pd_png_ok else None,
                "svg_inline": pd_svg,
            }

    plines = radars.get("player_line_radars", {})
    for line in ("GK", "DEF", "MID", "FWD"):
        lobj = plines.get(line)
        if lobj and lobj.get("radar_series"):
            sub = f"核心主力 {lobj['core_count']} 人 (≥270m) | 小样本观察 {lobj['small_sample_count']} 人"
            if lobj.get("using_small_sample_fallback"):
                sub += " (当前展示小样本Top球员)"
            _emit_radar(
                f"line_{line.lower()}_radar",
                f"{team_key}_line_{line.lower()}_radar",
                f"{team_name} {lobj['title']} 量化画像雷达图",
                sub,
                lobj["axes"],
                lobj["radar_series"],
            )

    e2 = report.get("engine2", {})
    wl = e2.get("player_14d_workload_board", []) if isinstance(e2, dict) else []
    up = e2.get("upcoming_schedule", {}) if isinstance(e2, dict) else {}
    rest_h = up.get("rest_hours_before_next_match", up.get("rest_hours_since_last_match", "—"))
    sub_wl = f"休整时长: {rest_h}h | 7日客场航程: {e2.get('travel_km_last_7d', 0)} km | 红灯≥315m / 黄灯≥225m"
    wl_svg = render_workload_svg(f"{team_name} 引擎二：过去14天全赛事负荷红黄绿灯", sub_wl, wl)
    wl_svg_path = charts_dir / f"{team_key}_fatigue_workload.svg"
    wl_png_path = charts_dir / f"{team_key}_fatigue_workload.png"
    wl_svg_path.write_text(wl_svg, encoding="utf-8")
    wl_png_ok = save_workload_png(wl_png_path, f"{team_name} 引擎二：过去14天全赛事负荷红黄绿灯", sub_wl, wl)
    artifacts["fatigue_workload"] = {
        "title": f"{team_name} 引擎二：过去14天全赛事负荷红黄绿灯",
        "svg_rel": f"charts/{wl_svg_path.name}",
        "png_rel": f"charts/{wl_png_path.name}" if wl_png_ok else None,
        "svg_inline": wl_svg,
    }

    ml2 = report.get("engine2_ml_readiness", {})
    if isinstance(ml2, dict) and ml2.get("available") and ml2.get("players"):
        ml_title = f"{team_name} 引擎2.5：生理负荷充沛度 vs 个体运动机能四象限图"
        ml_sub = (
            f"冠军模型: {ml2.get('champion_model', '—')} | 训练样本: 外场 {ml2.get('train_outfield_rows', 0)} / 门将 {ml2.get('train_gk_rows', 0)} | "
            f"红灯 {ml2.get('summary_counts', {}).get('tiers', {}).get('RED_HIGH_RISK', 0)} / 黄灯 {ml2.get('summary_counts', {}).get('tiers', {}).get('AMBER_WATCH', 0)}"
        )
        q_svg = render_readiness_quadrant_svg(ml_title, ml_sub, ml2["players"])
        q_svg_path = charts_dir / f"{team_key}_ml_readiness_quadrant.svg"
        q_png_path = charts_dir / f"{team_key}_ml_readiness_quadrant.png"
        q_svg_path.write_text(q_svg, encoding="utf-8")
        q_png_ok = save_readiness_quadrant_png(q_png_path, ml_title, ml_sub, ml2["players"])
        artifacts["ml_readiness_quadrant"] = {
            "title": ml_title,
            "svg_rel": f"charts/{q_svg_path.name}",
            "png_rel": f"charts/{q_png_path.name}" if q_png_ok else None,
            "svg_inline": q_svg,
        }

    return artifacts


def generate_preview_charts(
    team_name: str,
    stem: str,
    preview: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]],
    charts_dir: Path,
) -> Tuple[Dict[str, Optional[str]], str, str]:
    """
    Generate standalone Pre-Match charts (SVG + PNG):
      1) 7-Axis Expected vs Baseline Radar
      2) Engine 2.5 Individual Readiness 4-Quadrant
      3) Scoreline Probability Matrix & W/D/L Distribution (stored in chart_files['scoreline_*'])
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_files: Dict[str, Optional[str]] = {}
    svg_radar, svg_quadrant = "", ""
    if not preview.get("available"):
        return chart_files, svg_radar, svg_quadrant

    fx = preview["fixture"]
    hl = preview["match_expected"]["headline"]
    title = f"{team_name} 赛前态势雷达：本场预期 vs 赛季常态"
    sub = f"{fx['competition']} ｜ {fx['venue_label']} vs {fx['opponent']} ｜ 预期净机会 {hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f}"
    svg_radar = render_radar_svg(title, sub, preview["axes"], preview["radar_series"])
    svg_path = charts_dir / f"{stem}_radar.svg"
    png_path = charts_dir / f"{stem}_radar.png"
    svg_path.write_text(svg_radar, encoding="utf-8")
    png_ok = save_radar_png(png_path, title, sub, preview["axes"], preview["radar_series"])
    chart_files["svg"] = f"charts/{svg_path.name}"
    chart_files["png"] = f"charts/{png_path.name}" if png_ok else None

    sf = preview.get("scoreline_forecast")
    if isinstance(sf, dict) and sf.get("matrix_5x5"):
        sc_title = f"{team_name}（{fx['venue_label']}）vs {fx['opponent']} — 比分概率分布"
        sc_sub = f"{fx['competition']} ｜ 预期进球 {sf.get('lambda_goals_for', 0):.2f} - {sf.get('lambda_goals_against', 0):.2f}"
        svg_sc = render_scoreline_forecast_svg(sc_title, sc_sub, team_name, fx["opponent"], sf)
        sc_svg_p = charts_dir / f"{stem}_scoreline.svg"
        sc_png_p = charts_dir / f"{stem}_scoreline.png"
        sc_svg_p.write_text(svg_sc, encoding="utf-8")
        sc_png_ok = save_scoreline_forecast_png(sc_png_p, sc_title, sc_sub, team_name, fx["opponent"], sf)
        chart_files["scoreline_svg"] = f"charts/{sc_svg_p.name}"
        chart_files["scoreline_png"] = f"charts/{sc_png_p.name}" if sc_png_ok else None
        chart_files["_scoreline_svg_inline"] = svg_sc

        mc_tl = sf.get("mc_timeline_15m") or ((preview.get("match_simulation") or {}).get("mc_timeline_15m"))
        if isinstance(mc_tl, dict) and mc_tl.get("segments_15m"):
            e3 = preview.get("engine3_tactical") or {}
            our_sub_m = ((e3.get("our_coach_profile") or {}).get("substitution_habits") or {}).get("avg_first_tactical_sub_min")
            opp_sub_m = ((e3.get("opp_coach_profile") or {}).get("substitution_habits") or {}).get("avg_first_tactical_sub_min")
            t15_title = f"{team_name} vs {fx['opponent']} — 15 分钟攻防节奏与换人时间窗"
            t15_sub = (
                f"我方火力峰值 {mc_tl.get('peak_our_window', '')}' ｜ 对手威胁峰值 {mc_tl.get('peak_opp_window', '')}' ｜ "
                f"76-90分钟绝杀/进球率 {(mc_tl.get('key_transition_probs_pct') or {}).get('late_goal_76_90m', 0):.0f}%"
            )
            svg_t15 = render_tempo_15m_svg(
                t15_title, t15_sub, team_name, fx["opponent"], mc_tl,
                our_first_sub_min=our_sub_m, opp_first_sub_min=opp_sub_m,
            )
            t15_svg_p = charts_dir / f"{stem}_tempo_15m.svg"
            t15_png_p = charts_dir / f"{stem}_tempo_15m.png"
            t15_svg_p.write_text(svg_t15, encoding="utf-8")
            t15_png_ok = save_tempo_15m_png(
                t15_png_p, t15_title, t15_sub, team_name, fx["opponent"], mc_tl,
                our_first_sub_min=our_sub_m, opp_first_sub_min=opp_sub_m,
            )
            chart_files["tempo_15m_svg"] = f"charts/{t15_svg_p.name}"
            chart_files["tempo_15m_png"] = f"charts/{t15_png_p.name}" if t15_png_ok else None
            chart_files["_tempo_15m_svg_inline"] = svg_t15

    if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
        q_title = f"{team_name} 赛前球员体能与竞技状态分布"
        q_sub = f"{fx['competition']} ｜ {fx['venue_label']} vs {fx['opponent']} ｜ 横轴体能储备 · 纵轴近期竞技活跃度"
        svg_quadrant = render_readiness_quadrant_svg(q_title, q_sub, engine2_ml["players"])
        q_svg_p = charts_dir / f"{stem}_readiness.svg"
        q_png_p = charts_dir / f"{stem}_readiness.png"
        q_svg_p.write_text(svg_quadrant, encoding="utf-8")
        q_png_ok = save_readiness_quadrant_png(q_png_p, q_title, q_sub, engine2_ml["players"])
        chart_files["readiness_svg"] = f"charts/{q_svg_p.name}"
        chart_files["readiness_png"] = f"charts/{q_png_p.name}" if q_png_ok else None

    return chart_files, svg_radar, svg_quadrant


def generate_review_charts(
    team_name: str,
    stem: str,
    review: Dict[str, Any],
    charts_dir: Path,
) -> Tuple[Dict[str, Optional[str]], str]:
    """
    Generate standalone Post-Match charts (SVG + PNG):
      1) 3-State Tactical Review Radar
      2) Player Actual vs Expected Performance Diverging Bar Chart (player_delta_*)
      3) Post-Match Physical State & Pre->Post Shift Dumbbell Chart (physical_shift_*)
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_files: Dict[str, Optional[str]] = {}
    svg_radar = ""
    if not review.get("available"):
        return chart_files, svg_radar

    mi = review["match_info"]
    hl = review["headline"]
    title = f"{team_name} 赛后技战术雷达：本场实况 vs 含金量修正"
    sub = (
        f"{mi['competition']} ｜ {mi['venue_label']} vs {mi['opponent']} ({mi['score']}) ｜ "
        f"实测机会 {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 含金量修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}"
    )
    svg_radar = render_radar_svg(title, sub, review["axes"], review["radar_series"])
    svg_path = charts_dir / f"{stem}_radar.svg"
    png_path = charts_dir / f"{stem}_radar.png"
    svg_path.write_text(svg_radar, encoding="utf-8")
    png_ok = save_radar_png(png_path, title, sub, review["axes"], review["radar_series"])
    chart_files = {
        "svg": f"charts/{svg_path.name}",
        "png": f"charts/{png_path.name}" if png_ok else None,
    }

    pe = review.get("player_evaluation")
    if isinstance(pe, dict) and pe.get("available") and pe.get("chart_rows"):
        pd_title = f"{team_name}（{mi['venue_label']}）{mi['score']} {mi['opponent']} — 球员实测 vs 预期表现"
        pd_sub = "对照赛前个人常态按出场时间折算 ｜ 绿柱向右 = 超出预期 · 红柱向左 = 低于预期"
        svg_pd = render_player_delta_svg(pd_title, pd_sub, pe["chart_rows"])
        pd_svg_p = charts_dir / f"{stem}_player_delta.svg"
        pd_png_p = charts_dir / f"{stem}_player_delta.png"
        pd_svg_p.write_text(svg_pd, encoding="utf-8")
        pd_png_ok = save_player_delta_png(pd_png_p, pd_title, pd_sub, pe["chart_rows"])
        chart_files["player_delta_svg"] = f"charts/{pd_svg_p.name}"
        chart_files["player_delta_png"] = f"charts/{pd_png_p.name}" if pd_png_ok else None
        chart_files["_player_delta_svg_inline"] = svg_pd

    pa = review.get("post_match_physical_audit")
    if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
        ph_title = f"{team_name}（{mi['venue_label']}）{mi['score']} {mi['opponent']} — 赛前→终场即时生理体能消耗"
        ph_sub = "空心点 = 赛前开球新鲜度 ｜ 实心点 = 终场哨即时新鲜度（全员出场均呈真实消耗，伤退单独标红）"
        svg_ph = render_post_match_physical_svg(ph_title, ph_sub, pa["player_audit_rows"])
        ph_svg_p = charts_dir / f"{stem}_physical_shift.svg"
        ph_png_p = charts_dir / f"{stem}_physical_shift.png"
        ph_svg_p.write_text(svg_ph, encoding="utf-8")
        ph_png_ok = save_post_match_physical_png(ph_png_p, ph_title, ph_sub, pa["player_audit_rows"])
        chart_files["physical_shift_svg"] = f"charts/{ph_svg_p.name}"
        chart_files["physical_shift_png"] = f"charts/{ph_png_p.name}" if ph_png_ok else None
        chart_files["_physical_shift_svg_inline"] = svg_ph

    return chart_files, svg_radar
