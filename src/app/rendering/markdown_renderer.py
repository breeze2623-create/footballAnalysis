from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.app.rendering.theme import (
    fmt_adaptation_role_zh,
    fmt_adherence_zh,
    fmt_axis_delta,
    fmt_axis_raw,
    fmt_baseline_source_zh,
    fmt_cap_zh,
    fmt_clash_code_zh,
    fmt_corridor_zh,
    fmt_driver_zh,
    fmt_environment_posture_zh,
    fmt_factor_contribution_zh,
    fmt_gate10_prompt_zh,
    fmt_kickoff_zh,
    fmt_load_light_zh,
    fmt_quadrant_shift_zh,
    fmt_quadrant_zh,
    fmt_role_zh,
    fmt_sandwich_zh,
    fmt_stakes_zh,
    fmt_status_zh,
    fmt_style_code_zh,
    fmt_val,
    fmt_what_if_title_zh,
)


def _chart_md_block(art: Optional[Dict[str, Any]], prefer_png: bool = True) -> str:
    if not art:
        return ""
    img_path = art["png_rel"] if (prefer_png and art.get("png_rel")) else art["svg_rel"]
    alt = art.get("title", "Radar Chart")
    links = [f"[SVG矢量图]({art['svg_rel']})"]
    if art.get("png_rel"):
        links.append(f"[PNG高清图]({art['png_rel']})")
    return f"![{alt}]({img_path})\n\n> 图表文件：{' | '.join(links)}\n"


def _fmt_ml_badge_md(p: Dict[str, Any], human: bool = False) -> str:
    sc = p.get("ml_readiness_score")
    if sc is None:
        return "—"
    tier = p.get("ml_risk_tier", "GREEN_READY")
    quad = p.get("ml_quadrant", "")
    icon = "🔴" if tier == "RED_HIGH_RISK" else ("🟡" if tier == "AMBER_WATCH" else "🟢")
    if human:
        return f"{sc:.1f} {icon}{fmt_quadrant_zh(quad)}"
    qtag = quad.split("_")[0] if quad else ""
    return f"{sc:.1f} {icon}{qtag}"


def _fmt_ath_activity_zh(y_ath: float) -> str:
    if y_ath >= 0.55:
        return f"活力极佳 ({y_ath:+.2f})"
    if y_ath >= 0.10:
        return f"充沛 ({y_ath:+.2f})"
    if y_ath <= -0.35:
        return f"明显下滑 ({y_ath:+.2f})"
    return f"平稳 ({y_ath:+.2f})"


def _build_audit_table_md(pa: Dict[str, Any], human: bool = False) -> List[str]:
    pas = pa.get("summary", {})
    inj_list = "、".join(pas.get("injured_sub_outs", [])) or "无"
    down_list = "、".join(pas.get("quadrant_downgrades", [])) or "无"
    if human:
        rows = [
            f"- 本场共出场 **{pas.get('players_appeared', 0)}** 人；伤退：**{inj_list}**；赛后体能降档：**{down_list}**。",
            "",
            "| 球员 | 位置 | 出场 | 赛前体能 | 赛后体能 (变化) | 状态变化 | 场内体能表现 | 伤退 |",
            "|---|---|---:|---:|---:|---|---|---|",
        ]
        for ar in pa["player_audit_rows"]:
            pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
            post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
            dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
            rows.append(
                f"| **{ar['player_name']}** | {fmt_role_zh(ar['tactical_role'])} | {ar['minutes_played']}m | "
                f"{pre_s} | **{post_s}**{dlt_s} | {fmt_quadrant_shift_zh(ar['quadrant_shift'])} | "
                f"{_fmt_ath_activity_zh(float(ar['observed_y_ath']))} | {'⚠️ 伤退' if ar['injured_sub_out'] else '正常'} |"
            )
        return rows

    rows = [
        f"- **审计摘要**：本场出场 `{pas.get('players_appeared', 0)}` 人 ｜ 伤退事件：`{inj_list}` ｜ 象限降级：`{down_list}` ｜ 外场≥30m 均态 `y_ath = {pas.get('avg_outfield_y_ath_30m', 0):+.3f}`",
        "",
        "| 球员 | 角色 | 分钟 | 等效负荷 | 当场 y_ath | 伤退 | 赛前就绪 | 赛后就绪 (Δ) | 象限迁移 |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for ar in pa["player_audit_rows"]:
        pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
        post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
        dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
        rows.append(
            f"| **{ar['player_name']}** | {ar['tactical_role']} | {ar['minutes_played']}m | {ar['eq_load_this_match']:.1f}m | "
            f"{ar['observed_y_ath']:+.2f} | {'⚠️ 是' if ar['injured_sub_out'] else '否'} | {pre_s} | **{post_s}**{dlt_s} | {ar['quadrant_shift']} |"
        )
    return rows


def render_markdown_report(report: Dict[str, Any], artifacts: Dict[str, Dict[str, Any]]) -> str:
    """Render comprehensive MECE Coach + Sporting Director Markdown report (Radar + Detailed Tables)."""
    team = report.get("team", "Unknown")
    meta = report.get("meta", {})
    e1 = report.get("engine1", {})
    t1 = e1.get("team_engine1", {}) if isinstance(e1, dict) else {}
    e2 = report.get("engine2", {})
    radars = report.get("radar_profiles", {})
    preview = report.get("match_preview", {})
    review = report.get("match_review", {})

    lines: List[str] = [
        f"# {team} 现代足球技战术与双引擎量化分析报告（MECE 雷达 + 明细版）",
        "",
        "## 1. 数据溯源与口径卡片（Data Provenance）",
        "",
        "| 维度 | 确定性口径与当前数值 |",
        "|---|---|",
        f"| 截至时间 (UTC) | `{e2.get('as_of_utc', meta.get('generated_utc', '—'))}` |",
        "| 数据源铁律 | FotMob 单源（含 xG/xGOT/Shotmap/Lineup） + Transfermarkt 伤病辅源 |",
        f"| 完赛覆盖 | 总完赛 **{t1.get('matches_total', 0)}** 场（含高级 xG 数据 **{t1.get('matches_with_xg', 0)}** 场；杯赛中位数填补 `imputed_cup_matches` = **{t1.get('imputed_cup_matches', 0)}** 场） |",
        f"| 球员核心门槛 | 滑动窗口 **{meta.get('sliding_window_minutes', 900)}** 分钟，主力核心区 `≥ {meta.get('min_player_minutes', 270)}` 分钟，小样本观察区 `< {meta.get('min_player_minutes', 270)}` 分钟 |",
        f"| 贝叶斯平滑先验 | `k = {meta.get('bayesian_k', 5)}`；联赛先验 NPxG = `{meta.get('league_prior_npxg', 1.32)}` / NPxGA = `{meta.get('league_prior_npxga', 1.32)}` |",
        "",
        "---",
        "",
        "## 2. 引擎一：球队技战术漏斗与五通道空间诊断",
        "",
        "### 2.1 球队技战术 7 维雷达图 + 漏斗净效明细表",
        "",
        _chart_md_block(artifacts.get("team_radar")),
        "| 漏斗层级 / 指标 | 确定性数值 | 战术含义（主帅 + 总监视角） |",
        "|---|---|---|",
        f"| 贝叶斯平滑场均 NPxG / NPxGA | `{t1.get('bayesian_smoothed_npxg_pm', 0):.2f}` / `{t1.get('bayesian_smoothed_npxga_pm', 0):.2f}` (净值 `{t1.get('bayesian_smoothed_npxg_pm', 0) - t1.get('bayesian_smoothed_npxga_pm', 0):+.2f}`) | 去小样本方差后的真实实力基准 |",
        f"| 对手修正超额进攻 / 超额防守 (场均) | `{t1.get('opp_adjusted_attack_excess_pm', 0):+.2f}` / `{t1.get('opp_adjusted_defense_excess_pm', 0):+.2f}` | 扣减对手赛季基准后的净压制能力（均正值为强队画像） |",
        f"| 运动战 xG 净差 (累计) | `{t1.get('open_play_xg_diff_total', 0):+.2f}` | 阵地战与转换进攻的可持续结构红利 |",
        f"| 定位球 xG 净差 (累计) | `{t1.get('set_play_xg_diff_total', 0):+.2f}` | 角球/任意球攻防专项得分与失分账本 |",
        f"| 纯射术转化 (`xGOT - xG` 累计) | `{t1.get('finishing_xgot_minus_xg', 0):+.2f}` | 射门脚法与门框范围质量（剥离机会创造） |",
        f"| 门将兜底 (`Goals Prevented` 累计) | `{t1.get('gk_goals_prevented_total', 0):+.2f}` | `对手xGOT - 实际失球`，正值表示门将超额救险 |",
        f"| 11v11 比分状态加权 NPxG 净差 | `{t1.get('gs_weighted_11v11_npxg_diff', 0):+.2f}` | 剔除红牌与垃圾时间（±1球=1.0 / ±2球=0.7 / ≥3球=0.3）后的硬仗净效 |",
        f"| 场均半场倾斜 (`Half_Pitch_Tilt`) | `{t1.get('avg_half_pitch_tilt', 0.5):.3f}` ({t1.get('avg_half_pitch_tilt', 0.5):.1%}) | >50% 表示将对手持续压制在对方半场 |",
        f"| 场均代理高位压迫 (`Proxy_PPDA`) | `{t1.get('avg_proxy_ppda', 0):.2f}` | 越低表示前场逼抢强度越高 |",
        "",
        "### 2.2 横向五通道攻防切片雷达图 + 空间明细表",
        "",
        _chart_md_block(artifacts.get("five_channels_radar")),
        "| 横向通道 (MECE) | 进攻 NPxG | 进攻射门 | 单射质量 | 防守失位 NPxG | 被射门 | 被射单质 | 通道净 NPxG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ch in radars.get("five_channels_radar", {}).get("table_rows", []):
        lines.append(
            f"| {ch['channel_zh']} ({ch['channel_en']}) | {ch['npxg_for']:.2f} | {ch['shots_for']} | {ch['npxg_per_shot_for']:.3f} | "
            f"{ch['npxg_against']:.2f} | {ch['shots_against']} | {ch['npxg_per_shot_against']:.3f} | **{ch['net_npxg']:+.2f}** |"
        )

    lines.extend(["", "---", "", "## 3. 比赛维度分析：赛前期望值 vs 赛后实际与修正值", ""])

    # 3.1 Pre-Match Preview
    lines.append("### 3.1 下轮赛前比赛分析（雷达图展示：本场期望值 vs 赛季基准）")
    lines.append("")
    if preview.get("available"):
        fx = preview["fixture"]
        exp = preview["match_expected"]
        hl = exp["headline"]
        opp_b = exp["opponent_baseline"]
        fat = exp["fatigue_adjustment"]
        pm_ctx = preview.get("pre_match_readiness_context")
        lines.append(_chart_md_block(artifacts.get("match_preview_radar")))
        lines.extend([
            f"- **对阵与赛事**：{fx['competition']} · **{team}（{fx['venue_label']}）vs {fx['opponent']}**（开球 UTC: `{fx.get('kickoff_utc') or '待定'}`）",
            f"- **本场期望核心指标**：期望 NPxG **`{hl['expected_npxg_for']:.2f}`** vs 期望 NPxGA **`{hl['expected_npxg_against']:.2f}`**（期望净 NPxG **`{hl['expected_net_npxg']:+.2f}`**）",
            f"- **对手平滑基准**：场均进攻 `{opp_b['opp_smoothed_xg_for']:.3f}` / 场均失防 `{opp_b['opp_smoothed_xg_against']:.3f}`（来源：`{opp_b['source']}`）",
        ])
        if fat.get("ml_bridge_applied"):
            v21m = fat.get("v21_multipliers", {})
            mlod = fat.get("ml_orthogonal_deltas", {})
            lines.append(
                f"- **双层正交体能乘数（V2.1 宏观 → 引擎 2.5 个体融合）**："
                f"进攻 `×{v21m.get('attack_multiplier', 1.0):.3f} → ×{fat['attack_multiplier']:.3f}` (`ML {mlod.get('ml_attack_delta', 0):+.1%}`) ｜ "
                f"防守受压 `×{v21m.get('defense_concede_multiplier', 1.0):.3f} → ×{fat['defense_concede_multiplier']:.3f}` (`ML {mlod.get('ml_defense_delta', 0):+.1%}`) ｜ "
                f"压迫PPDA `×{v21m.get('ppda_multiplier', 1.0):.3f} → ×{fat['ppda_multiplier']:.3f}` (`ML {mlod.get('ml_press_delta', 0):+.1%}`)"
            )
            lines.append(f"- **体能修正归因**：{'；'.join(fat['reasons'])}")
        else:
            lines.append(
                f"- **引擎二体能乘数**：进攻 `×{fat['attack_multiplier']:.3f}` / 防守受压 `×{fat['defense_concede_multiplier']:.3f}` / 压迫PPDA `×{fat['ppda_multiplier']:.3f}`（依据：{'；'.join(fat['reasons'])}）"
            )
        if isinstance(pm_ctx, dict) and pm_ctx.get("available"):
            lr = pm_ctx.get("line_readiness", {})
            line_str = " ｜ ".join(
                f"{ln} `{lr[ln]['weighted_readiness']:.1f}`(趋势 `{lr[ln]['weighted_trend']:.1f}`)"
                for ln in ("GK", "DEF", "MID", "FWD")
                if ln in lr and lr[ln].get("count", 0) > 0
            )
            lines.append(f"- **赛前四线 ML 就绪度**：{line_str}（外场核心均值 `{pm_ctx['core_outfield_readiness']:.1f}`）")
        lines.extend([
            "",
            "| MECE 雷达维度 | 单位 | 球队赛季基准 (实值 / 雷达分) | **本场期望值 (实值 / 雷达分)** | 相对基准变化 |",
            "|---|---|---:|---:|---:|",
        ])
        for r in preview.get("comparison_table", []):
            ak = r["axis_key"]
            lines.append(
                f"| {r['axis_zh']} ({r['axis_en']}) | {r['unit']} | "
                f"{fmt_axis_raw(ak, r['baseline_raw'])} / {r['baseline_score']:.1f} | "
                f"**{fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f}** | "
                f"{fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f}分) |"
            )
        sf_p = preview.get("scoreline_forecast")
        if isinstance(sf_p, dict) and sf_p.get("outcome_probs"):
            op_p = sf_p["outcome_probs"]
            t3_s = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in sf_p.get("top_scorelines", [])[:3])
            lines.append("")
            if artifacts.get("match_preview_scoreline"):
                lines.append(_chart_md_block(artifacts.get("match_preview_scoreline")))
            lines.append(
                f"- **赛前比分与赛况推演**：胜/平/负 `{op_p['win_pct']:.1f}% / {op_p['draw_pct']:.1f}% / {op_p['loss_pct']:.1f}%` ｜ "
                f"Top-3 比分 `{t3_s}` ｜ 比赛定调 `{(preview.get('tactical_matchup') or {}).get('match_tone_label', '—')}`"
            )
    else:
        lines.append(f"> {preview.get('reason', '暂无下轮赛程数据。')}")

    # 3.2 Post-Match Review
    lines.extend(["", "### 3.2 赛后比赛复盘（雷达图展示：本场实际值 + 赛后修正值 + 赛前期望参考）", ""])
    if review.get("available"):
        mi = review["match_info"]
        hl = review["headline"]
        bp = review["bayesian_posterior_update"]
        lines.append(_chart_md_block(artifacts.get("match_review_radar")))
        vb_r = review.get("verdict_banner") or {}
        if vb_r.get("headline_summary"):
            lines.append(f"- **解说台含金量定性**：{vb_r['headline_summary']}")
        lines.extend([
            f"- **复盘场次**：{mi['competition']} · **{team}（{mi['venue_label']}）{mi['score']} {mi['opponent']}**（`match_id={mi['match_id']}`，UTC: `{mi['kickoff_utc']}`）",
            f"- **三态核心总览**：赛前期望 NPxG `{hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f}` ｜ **本场实际** `{hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f}` (净 `{hl['actual_net_npxg']:+.2f}`) ｜ **赛后修正** `{hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}` (净 `{hl['adjusted_net_npxg']:+.2f}`)",
            f"- **去噪上下文**：关键比分（±1球）时长 `{mi['close_game_mins']}/{mi['total_mins']}` 分钟（`{mi['close_game_ratio']:.1%}`）｜ 红牌少打/多打 `{mi['red_card_mins_for']}m / {mi['red_card_mins_against']}m` ｜ 11v11 非点球射门 `{mi['s11_shots_analyzed']}` 次 ｜ 赛前休整 `{mi['pre_match_rest_hours'] if mi['pre_match_rest_hours'] is not None else '—'}h` ｜ `imputed_flag={mi['imputed_flag']}`",
            f"- **赛季贝叶斯后验更新**：平滑 NPxG `{bp['prior_smoothed_npxg_for']:.3f} → {bp['posterior_smoothed_npxg_for']:.3f}` (`{bp['delta_npxg_for']:+.3f}`) ｜ 平滑 NPxGA `{bp['prior_smoothed_npxg_against']:.3f} → {bp['posterior_smoothed_npxg_against']:.3f}` (`{bp['delta_npxg_against']:+.3f}`)",
            "",
            "| MECE 雷达维度 | 赛前期望 (实值/分) | **本场实际 (实值/分)** | **赛后修正 (实值/分)** | 实绩偏差 (实际-期望) | 去噪修正 (修正-实际) | 修正归因 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for r in review.get("comparison_table", []):
            ak = r["axis_key"]
            lines.append(
                f"| {r['axis_zh']} | {fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f} | "
                f"**{fmt_axis_raw(ak, r['actual_raw'])} / {r['actual_score']:.1f}** | "
                f"**{fmt_axis_raw(ak, r['adjusted_raw'])} / {r['adjusted_score']:.1f}** | "
                f"{fmt_axis_delta(ak, r['actual_vs_expected_raw'])} | {fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])} | {r['attribution']} |"
            )

        if artifacts.get("match_review_player_delta"):
            lines.extend(["", "#### 3.2.1 本场球员实测 vs 期望偏差（Overperformers ↑ & Underperformers ↓）", ""])
            lines.append(_chart_md_block(artifacts.get("match_review_player_delta")))

        pa = review.get("post_match_physical_audit")
        if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
            lines.extend(["", "#### 3.2.2 引擎 2.5 单场球员体能与运动机能迁移审计（赛前无泄露 → 场内消耗/实测 → 赛后更新）", ""])
            lines.extend(_build_audit_table_md(pa))
    else:
        lines.append(f"> {review.get('reason', '暂无完赛复盘数据。')}")

    # Section 4: Four-Line Player 9-Dim Radar + Complete MECE Tables
    lines.extend(["", "---", "", "## 4. 四线球员 9 维量化体检（雷达图 + 全员明细表）", ""])
    plines = radars.get("player_line_radars", {})
    for line in ("GK", "DEF", "MID", "FWD"):
        lobj = plines.get(line)
        if not lobj:
            continue
        lines.append(f"### 4.{('GK','DEF','MID','FWD').index(line)+1} {lobj['title']}")
        lines.append("")
        art = artifacts.get(f"line_{line.lower()}_radar")
        if art:
            lines.append(_chart_md_block(art))

        for tier_label, plist in (("主力核心区（≥270分钟）", lobj.get("core_players", [])), ("小样本观察区（<270分钟）", lobj.get("small_sample_players", []))):
            lines.append(f"#### {tier_label}（{len(plist)} 人）")
            lines.append("")
            if not plist:
                lines.append("> 当前样本期内暂无该层级球员。")
                lines.append("")
                continue
            if line == "GK":
                lines.extend([
                    "| 球员 | 窗口分钟 | 大名单出勤% | 15场评分 | 波动率CV | 门将拯救 | 传球成功% | 推进传/90 | On-Off/90 | 牌/90 | 实时ML就绪 | TM伤病(肌肉) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
                ])
                for p in plist:
                    inj = f"{p['current_tm_injury']} ({'肌肉' if p['is_muscle_injury'] else '非肌肉'})" if p["current_tm_injury"] != "None" else "健康"
                    lines.append(
                        f"| **{p['player_name']}** | {p['window_mins']} | {p['availability_squad_pct']:.1f}% | {p['rating_avg_15m']:.2f} | "
                        f"{fmt_val(p['consistency_cv'], '{:.4f}')} | {p['gk_goals_prevented']:+.2f} | {p['pass_acc_pct']:.1f}% | "
                        f"{p['progression_passes_p90']:.2f} | {fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')} | {p['cards_p90']:.2f} | {_fmt_ml_badge_md(p)} | {inj} |"
                    )
            else:
                lines.extend([
                    "| 球员 | 分钟 | 出勤% | 评分 | CV | On-Off | xG/90 | 射术 | xA/90 | 创机 | 传球% | 推进/90 | 过人/90 | 丢球/90 | 防守/90 | 被过/90 | 争顶/90 | 造犯/90 | 失误 | 体能(模式) | 实时ML就绪 | 伤病 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
                ])
                for p in plist:
                    phys = f"{p['distance_km_p90']:.1f}km" if p["physical_mode"] == "tracking" and p["distance_km_p90"] is not None else f"{p['high_intensity_events_p90']:.1f}事件"
                    inj = f"{p['current_tm_injury']}{'[肌]' if p['is_muscle_injury'] else ''}" if p["current_tm_injury"] != "None" else "健康"
                    lines.append(
                        f"| **{p['player_name']}** | {p['window_mins']} | {p['availability_squad_pct']:.0f}% | {p['rating_avg_15m']:.2f} | "
                        f"{fmt_val(p['consistency_cv'], '{:.3f}')} | {fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')} | "
                        f"{p['gs_weighted_xg_p90']:.2f} | {p['finishing_xgot_minus_xg']:+.2f} | {p['gs_weighted_xa_p90']:.2f} | {p['chances_created_p90']:.2f} | "
                        f"{p['pass_acc_pct']:.1f}% | {p['progression_passes_p90']:.2f} | {p['dribbles_succ_p90']:.2f} | {p['possession_lost_p90']:.2f} | "
                        f"{p['def_actions_p90']:.2f} | {p['dribbled_past_p90']:.2f} | {p['aerials_won_p90']:.2f} | {p['fouls_drawn_p90']:.2f} | "
                        f"{p['errors_led_shot']} | {phys} | {_fmt_ml_badge_md(p)} | {inj} |"
                    )
            lines.append("")

    # Section 5: Engine 2 & Engine 2.5
    lines.extend(["---", "", "## 5. 引擎二：体能疲劳红黄灯与赛前消耗预警", ""])
    lines.append(_chart_md_block(artifacts.get("fatigue_workload")))
    up = e2.get("upcoming_schedule", {}) if isinstance(e2, dict) else {}
    lm = e2.get("last_match", {}) if isinstance(e2, dict) else {}
    dr = e2.get("prev_match_drain", {}) if isinstance(e2, dict) else {}
    rest_h = up.get("rest_hours_before_next_match", up.get("rest_hours_since_last_match"))
    lines.extend([
        "### 5.1 赛程与上场物理消耗明细",
        "",
        "| 疲劳消耗指标 | 确定性数值 | 状态判断 |",
        "|---|---:|---|",
        f"| 上一场赛事与对手 | {lm.get('competition', '—')} vs {lm.get('opponent', '—')} (`{lm.get('kickoff_utc', '—')}`) | — |",
        f"| 下一场赛程 | {up.get('next_competition', '—')} vs {up.get('next_opponent', '—')} (`{'主场' if up.get('next_is_home') else '客场' if up.get('next_is_home') is not None else '—'}`) | — |",
        f"| 赛前休整小时数 | `{rest_h if rest_h is not None else '—'} h` | {'🔴 <72h 红区高危' if up.get('under_72h_red_zone') else '🟢 ≥72h 正常恢复'} |",
        f"| 相对对手休息差 (`Rest Diff`) | `{fmt_val(up.get('rest_diff_vs_opponent_hours'), '{:+.1f} h')}` | 正值我方占优，负值对手体能占优 |",
        f"| 过去7天客场往返航程 | `{e2.get('travel_km_last_7d', 0):.1f} km` | 远征折返累积疲劳参考 |",
        f"| 上场对手逼抢指数 (`prev_opp_proxy_ppda`) | `{dr.get('prev_opp_proxy_ppda', 0):.2f}` | 越低说明上场遭遇高压逼抢越猛烈 |",
        f"| 上场攻防对抗事件密度 | `{dr.get('prev_duel_event_density', 0)}` | 高密度身体对抗消耗 |",
        f"| 极端消耗触发器 | 加时120m: `{dr.get('extra_time_120m', False)}` / 少打一人: `{dr.get('played_down_a_man_mins', 0)}m` / 低控球(<38%): `{dr.get('low_possession_exhaustion', False)}` | 中位数填补: `{dr.get('imputed_from_10m_median', False)}` |",
        "",
        "### 5.2 过去14天全赛事个人分钟负荷明细表",
        "",
        "| 球员 | 位置线 | 14天累计分钟 | 出场次 | 红黄绿灯状态 | 轮换建议 |",
        "|---|---|---:|---:|---|---|",
    ])
    wl = e2.get("player_14d_workload_board", []) if isinstance(e2, dict) else []
    light_cn = {
        "RED_HIGH_RISK": ("🔴 红灯高危 (≥315m)", "优先轮休或限制至60分钟内保护性换下"),
        "AMBER_WATCH": ("🟡 黄灯观察 (225-314m)", "监控冲刺强度，第60-70分钟视比分换人"),
        "GREEN_OK": ("🟢 绿灯健康 (<225m)", "体能充沛，可承担高压逼抢与首发出战"),
    }
    for w in wl:
        badge, advice = light_cn.get(w["load_light"], ("🟢 绿灯", "正常使用"))
        lines.append(f"| **{w['player_name']}** | {w['line']} | {w['mins_14d']} | {w['games_14d']} | {badge} | {advice} |")

    ml2 = report.get("engine2_ml_readiness", {})
    gate10_triggers: List[str] = []
    if isinstance(ml2, dict) and ml2.get("available") and ml2.get("players"):
        lines.extend(["", "### 5.3 引擎 2.5：个体体能就绪度与运动机能衰减 ML 评估（100% 公开连贯数据）", ""])
        lines.append(_chart_md_block(artifacts.get("ml_readiness_quadrant")))
        bt = ml2.get("walk_forward_backtest", {})
        bt_line = ""
        if bt.get("available") and bt.get("models"):
            cm = bt["models"].get(ml2.get("champion_model", ""), {})
            bt_line = (
                f" ｜ Walk-Forward OOF（`n={bt.get('oof_samples', 0)}`）：`MAE={cm.get('mae', '—')}`、"
                f"`Spearman IC={cm.get('spearman_ic', '—')}`、`机能下滑AUROC={cm.get('drop_auroc', '—')}`"
            )
            if cm.get("top20_injury_lift") is not None:
                bt_line += f"、`公开伤退Top20%风险Lift={cm.get('top20_injury_lift')}×`"
        lines.extend([
            f"> **模型摘要**：训练语料 `{ml2.get('train_source', '—')}` ｜ 冠军模型 `{ml2.get('champion_model', '—')}` ｜ "
            f"80% 保形区间半宽 `{ml2.get('conformal_q80_sigma', 0):.2f}σ`{bt_line}",
            "",
            "| 球员 | 战术角色(系数) | 年龄(τ) | 原始/等效14d | ATL / ACWR | 生理充沛 | 机能趋势 | ML就绪分 (80% CI) | 状态 / 象限 | 核心量化归因 | 出场建议 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        tier_zh = {"RED_HIGH_RISK": "🔴 红危", "AMBER_WATCH": "🟡 预警", "GREEN_READY": "🟢 充沛"}
        quad_zh = {
            "Q1_FRESH_STRONG": "Q1充沛稳健",
            "Q2_OVERLOAD_RISK": "Q2负荷过载",
            "Q3_FATIGUE_COLLAPSE": "Q3疲劳崩盘",
            "Q4_NON_LOAD_DECLINE": "Q4非赛程滑坡",
        }
        for p in ml2["players"]:
            ci = p.get("readiness_ci80", [0, 100])
            drv = "；".join(p.get("top_drivers", [])[:2])
            lines.append(
                f"| **{p['player_name']}** | {p['tactical_role']} (`{p['role_metabolic_weight']:.2f}×`) | "
                f"{p['age']} (`{p['recovery_tau_days']:.1f}d`) | {p['raw_mins_14d']}m / {p['eq_mins_14d']:.0f}m | "
                f"{p['atl_eq']:.0f} / {p['acwr']:.2f} | {p['physiological_freshness']:.1f} | {p['athletic_trend_score']:.1f} | "
                f"**{p['readiness_score']:.1f}** (`[{ci[0]:.0f},{ci[1]:.0f}]`) | "
                f"{tier_zh.get(p['risk_tier'], p['risk_tier'])} · {quad_zh.get(p['quadrant'], p['quadrant'])} | "
                f"{drv} | {p['recommended_minutes_cap']} |"
            )

        bridge = ml2.get("squad_readiness_bridge", {})
        rot = bridge.get("rotation_plan", {}) if isinstance(bridge, dict) else {}
        if isinstance(rot, dict) and rot:
            red_str = "；".join(f"**{x['player_name']}**({x['role']}, `{x['readiness']:.1f}`, {x['reason']})" for x in rot.get("rest_or_medical_red", [])) or "无"
            q2_str = "；".join(f"**{x['player_name']}**({x['role']}, 充沛`{x['freshness']:.0f}`, ATL=`{x['atl_eq']:.0f}`)" for x in rot.get("sub_cap_60m_q2", [])) or "无"
            q4_str = "；".join(f"**{x['player_name']}**({x['role']}, 趋势`{x['trend_score']:.1f}`, {x['reason']})" for x in rot.get("manual_gate_10_q4", [])) or "无"
            gk_str = "；".join(f"**{x['player_name']}**(14d `{x['raw_mins_14d']}m` → 等效 `{x['eq_mins_14d']:.0f}m`, 充沛 `{x['freshness']:.0f}`, 就绪 `{x['readiness']:.1f}`)" for x in rot.get("gk_low_drain_exempt", [])) or "无"
            lines.extend([
                "",
                "### 5.4 引擎 2.5 确定性轮换与 60 分钟保护预案",
                "",
                "| 决策层级 | 触发名单与确定性依据 | 执行动作建议 |",
                "|---|---|---|",
                f"| 🔴 优先轮休 / 队医红线 (RED / Q3) | {red_str} | 先过第 10 项队医评估，优先轮休或仅限替补 20–30m |",
                f"| 🟠 60–65m 保护性换人预警 (Q2 过载) | {q2_str} | 可首发但锁定第 60–65 分钟保护性换下，防肌纤维过载拉伤 |",
                f"| 🟡 触发第 10 项线下核查 (Q4 非赛程滑坡) | {q4_str} | 赛程负荷不高却机能下滑，线下核查轻伤/心态/战术角色 |",
                f"| 🟢 门将低代谢豁免确认 (GK 0.25×) | {gk_str} | 门将代谢消耗远低于外场，无需按外场分钟门槛强制轮休 |",
            ])

        gate10_triggers = ml2.get("summary_counts", {}).get("manual_gate_10_triggers", [])
        if gate10_triggers:
            lines.extend([
                "",
                f"> ⚠️ **自动触发第 10 项人工核查名单（低负荷机能滑坡或上场伤退）**：`{', '.join(gate10_triggers)}`——请务必在赛前结合队医与更衣室渠道复核，严禁将主观猜测写入算法。",
            ])

    gate10_note = f"本期重点线下复核对象：`{', '.join(gate10_triggers)}`。" if gate10_triggers else "本期无新增 Q4/伤退自动触发对象，按常规流程核验。"
    lines.extend([
        "",
        "---",
        "",
        "## 6. 【必附】第 10 项人工一票否决核查清单（严禁入模）",
        "",
        f"> {report.get('manual_gate_reminder', '')} {gate10_note}",
        "",
        "| 核查项 | 算法盲区说明 | 体育总监 / 主帅线下尽调动作 |",
        "|---|---|---|",
        "| 1. 更衣室化学反应与领袖气场 | 公开事件流无法量化逆境沟通、训练态度与队友信任 | 核查近两周训练课分组对抗投入度与队长/老将反馈 |",
        "| 2. 合同年 / 转会流言心态波动 | 续约谈判或离队意向可能导致回避对抗或情绪失控 | 结合管理层合同节点，对比高波动率(CV)及 Q4 滑坡球员近期态度 |",
        "| 3. 主帅战术信任度与角色契合 | 换帅或变阵期的战术执行意愿难以仅由数据体现 | 核对训练演练站位与核心球员赛后公开表态 |",
        "| 4. 隐性伤病与国家队舟车劳顿 | 肌肉微拉伤、打封闭出战及洲际时差未完整进入公开伤病表 | 赛前48小时与队医核验肌酸激酶(CK)/RPE疲劳量表及上场伤退球员影像评估 |",
        "",
    ])
    return "\n".join(lines)


def render_match_preview_markdown(
    team_name: str,
    preview: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    chart_files: Optional[Dict[str, Any]] = None,
) -> str:
    """Render finished, human-readable Broadcaster Pre-Match Briefing Markdown (zero technical jargon)."""
    if not preview.get("available"):
        return f"# {team_name} 赛前前瞻报告\n\n> {preview.get('reason', '暂无下轮赛程数据。')}\n"

    fx = preview["fixture"]
    exp = preview["match_expected"]
    hl = exp["headline"]
    opp_b = exp["opponent_baseline"]
    fat = exp["fatigue_adjustment"]
    pm_ctx = preview.get("pre_match_readiness_context")
    cf = chart_files or {}
    cue = preview.get("broadcaster_cue_sheet") or {}
    opp_prof = preview.get("opponent_profile") or {}
    tact = preview.get("tactical_matchup") or {}
    sc = preview.get("scoreline_forecast") or {}
    pdos = preview.get("player_dossier") or {}
    e3 = preview.get("engine3_tactical") or {}
    what_ifs = preview.get("what_if_scenarios") or []
    factor_ledger = preview.get("factor_ledger") or []

    replay_info = preview.get("causal_replay") or {}
    replay_tag = (
        f" ｜ 🕰️ 历史赛前严格还原（数据截断于 {fmt_kickoff_zh(replay_info.get('cutoff_utc'))} 前）"
        if replay_info.get("enabled")
        else ""
    )
    lines = [
        f"# {team_name}（{fx['venue_label']}）vs {fx['opponent']} — 赛前深度前瞻",
        "",
        f"> **{fx['competition']}** ｜ 开球时间：{fmt_kickoff_zh(fx.get('kickoff_utc'))} ｜ 比赛基调：**{tact.get('match_tone_label', '赛前评估')}** ｜ {opp_prof.get('data_tier_label', '基于联赛攻防基准')}{replay_tag}",
        "",
    ]

    # =========================================================================
    # LAYER 1: 60-SECOND BROADCAST BRIEFING & SPOTLIGHTS
    # =========================================================================
    if cue:
        lines.extend([
            "## 🎙️ 解说台 60 秒播报提要",
            "",
            f"{cue.get('headline_pitch', '')}",
            "",
            f"- **胜平负走势**：{cue.get('win_draw_loss_str', '—')} ｜ **最可能比分**：{cue.get('top_scoreline_summary', '—')}",
            f"- **场面预期**：我方预期非点球机会 **{hl['expected_npxg_for']:.2f}** vs 对手 **{hl['expected_npxg_against']:.2f}**（净值 **{hl['expected_net_npxg']:+.2f}**）",
        ])
        if e3.get("available"):
            oc = e3.get("our_coach_profile") or {}
            ac = e3.get("opp_coach_profile") or {}
            tf = e3.get("tactical_field") or {}
            env = e3.get("environment") or {}
            o_env = env.get("our_environment") or {}
            a_env = env.get("opponent_environment") or {}
            o_cname = oc.get("coach_name") or "我方主帅"
            a_cname = ac.get("coach_name") or "对手主帅"
            o_form = tf.get("projected_our_formation") or oc.get("primary_formation") or "—"
            a_form = tf.get("projected_opp_formation") or ac.get("primary_formation") or "—"
            if a_form == "unknown":
                a_form = opp_prof.get("primary_formation") or "常规阵型"
            lines.append(
                f"- **主帅与环境态势**：**{o_cname}**（{o_form}）对位 **{a_cname}**（{a_form}），局势偏向「{fmt_clash_code_zh(tf.get('clash_code'))}」；"
                f"赛程战意方面我方属「**{fmt_environment_posture_zh(o_env.get('strategic_posture'))}**」，"
                f"对手属「**{fmt_environment_posture_zh(a_env.get('strategic_posture'))}**」"
            )
        lines.extend([
            f"- **赛前隐患提示**：{cue.get('key_risk_alert', '—')}",
            "",
            "### 三大直播核心看点",
        ])
        for st in cue.get("three_storylines", []):
            lines.append(f"- {st}")
        lines.extend(["", "### 比赛关键时间窗"])
        for ww in cue.get("watch_windows", []):
            lines.append(f"- {ww}")
        lines.append("")

    spotlights = pdos.get("spotlights") or []
    if spotlights:
        lines.extend(["### 焦点球员速览", "", "| 关注角色 | 球员 | 位置 | 本场看点与预期 | 近期底牌与状态 |", "|---|---|---|---|---|"])
        for sp in spotlights:
            lines.append(f"| **{sp['role_tag']}** | **{sp['player_name']}** | {fmt_role_zh(sp['line'])} | {sp['headline']} | {sp['detail']} |")
        lines.append("")

    lines.extend(["---", ""])

    # =========================================================================
    # LAYER 2: SCORELINE + TEMPO/NODES + WHAT-IF -> TACTICS + COACH + ENV -> RADAR + FACTORS -> PLAYERS -> FITNESS -> CHECKLIST
    # =========================================================================
    if sc.get("outcome_probs"):
        op = sc["outcome_probs"]
        mk = sc.get("markets") or {}
        lines.extend(["## 1. 赛况推理、比分概率分布与比赛剧本", ""])
        if cf.get("scoreline_png") or cf.get("scoreline_svg"):
            lines.extend([f"![{team_name} vs {fx['opponent']} 比分概率分布]({cf.get('scoreline_png') or cf.get('scoreline_svg')})", ""])
        lines.extend([
            f"- **胜平负概率**：{team_name} 胜 **{op['win_pct']:.1f}%** ｜ 平局 **{op['draw_pct']:.1f}%** ｜ {fx['opponent']} 胜 **{op['loss_pct']:.1f}%**（总预期进球 {sc.get('expected_total_goals', 0):.2f} 球）",
            f"- **进失球趋势**：总进球超 2.5 球 {mk.get('over_2_5_pct', 0):.1f}% ｜ 双方均有进球 {mk.get('btts_pct', 0):.1f}% ｜ {team_name} 零封 {mk.get('clean_sheet_for_pct', 0):.1f}% ｜ {fx['opponent']} 零封 {mk.get('clean_sheet_against_pct', 0):.1f}%",
            "",
            "| 排名 | 最可能比分 | 概率 | 赛果倾向 |",
            "|---:|---|---:|---|",
        ])
        out_zh = {"W": f"{team_name} 胜", "D": "平局", "L": f"{fx['opponent']} 胜"}
        for s in sc.get("top_scorelines", []):
            lines.append(f"| #{s['rank']} | **{s['score']}** | {s['prob_pct']:.1f}% | {out_zh.get(s['outcome'], s['outcome'])} |")
        lines.extend(["", "### 1.2 三种比赛走向推演", ""])
        for sc_p in sc.get("scenarios", []):
            lines.extend([
                f"#### {sc_p['title']}（{sc_p['probability_band']} ｜ 高频比分：{sc_p['likely_scores']}）",
                f"> {sc_p['summary']}",
            ])
            for ph in sc_p.get("phases", []):
                lines.append(f"- {ph}")
            lines.append(f"- *{sc_p.get('broadcast_cue', '')}*")
            lines.append("")

        # 1.3 15m Tempo & 46'/60'/75' Node Coaching Branches (Capability-Driven Fusion)
        mc15 = sc.get("mc_timeline_15m") or ((preview.get("match_simulation") or {}).get("mc_timeline_15m")) or {}
        segs15 = mc15.get("segments_15m") or []
        if segs15:
            lines.extend(["### 1.3 分时段攻防节奏与临场换人节点推演（46' / 60' / 75'）", ""])
            if cf.get("tempo_15m_png") or cf.get("tempo_15m_svg"):
                lines.extend([f"![{team_name} vs {fx['opponent']} 分时段进球节奏分布]({cf.get('tempo_15m_png') or cf.get('tempo_15m_svg')})", ""])
            ht_p = mc15.get("halftime_state_pct") or {}
            m60_p = mc15.get("minute_60_state_pct") or {}
            oc = (e3.get("our_coach_profile") or {}) if e3.get("available") else {}
            ac = (e3.get("opp_coach_profile") or {}) if e3.get("available") else {}
            o_subs = oc.get("substitution_habits") or {}
            a_subs = ac.get("substitution_habits") or {}
            o_trust = "、".join(x["player_name"] for x in (o_subs.get("trusted_impact_subs") or [])[:3]) or "替补席边路与中场生力军"
            a_trust = "、".join(x["player_name"] for x in (a_subs.get("trusted_impact_subs") or [])[:3]) or "对手常规轮换替补"
            rplan = (pm_ctx or {}).get("rotation_plan") or {} if isinstance(pm_ctx, dict) else {}
            rot_q2 = list(rplan.get("rest_or_medical_red", [])) + list(rplan.get("sub_cap_60m_q2", []))
            q2_str = "、".join(x["player_name"] for x in rot_q2[:3]) or "高负荷核心球员"
            o_first = o_subs.get("avg_first_tactical_sub_min")
            a_first = a_subs.get("avg_first_tactical_sub_min")
            o_first_txt = f"常态首换均在第 {o_first:.0f} 分钟" if o_first is not None else "视场面在第60分钟前后启动首换"
            a_first_txt = f"对手主帅常态首换均在第 {a_first:.0f} 分钟" if a_first is not None else "对手通常在60至70分钟集中调整"
            lines.extend([
                f"- **46' 半场休息节点**（半场我方领先 {ht_p.get('lead', 0):.0f}% / 平局 {ht_p.get('draw', 0):.0f}% / 落后 {ht_p.get('trail', 0):.0f}%）："
                f"若半场未能打开局面，重点观察双方是否调整边中主攻走廊（{oc.get('coach_name') or '我方主帅'}历史中场平均走廊调整幅度 {(oc.get('style_vector') or {}).get('mean_h1_to_h2_zone_shift', 0):.1f}%）。",
                f"- **60' 首个换人与体能拐点**（60分钟领先 {m60_p.get('lead', 0):.0f}% / 平局 {m60_p.get('draw', 0):.0f}% / 落后 {m60_p.get('trail', 0):.0f}%）："
                f"我方{o_first_txt}；领先或僵局下建议优先在 60–65 分钟保护换下 {q2_str}，头号信任后手为 **{o_trust}**；{a_first_txt}（核心后手：{a_trust}）。",
                f"- **75' 收官决胜阶段**（最后15分钟我方预期进球 {segs15[-1]['expected_goals_for']:.2f} vs 对手 {segs15[-1]['expected_goals_against']:.2f}）："
                f"领先局势下侧重中场控节奏与防反保护；若仍落后或平局，双方边翼卫体能下降将放大禁区二点球与定位球绝杀窗口。",
                "",
            ])

        # 1.4 What-If Tactical & Rotation Scenarios (Capability-Driven Fusion)
        if what_ifs:
            lines.extend([
                "### 1.4 赛前战术与轮换情景推演（What-If 对比）",
                "",
                "| 推演情景 | 预期进攻 | 预期失球 | 胜率（较基准） | 平局 | 负率 | 头号比分 |",
                "|---|---:|---:|---:|---:|---:|---|",
                f"| **当前基准预期** | {hl['expected_npxg_for']:.2f} | {hl['expected_npxg_against']:.2f} | **{op['win_pct']:.1f}%**（基准） | {op['draw_pct']:.1f}% | {op['loss_pct']:.1f}% | **{sc['top_scorelines'][0]['score'] if sc.get('top_scorelines') else '—'}** |",
            ])
            for wi in what_ifs:
                title_zh = fmt_what_if_title_zh(wi.get("scenario_code"), wi.get("meta"))
                dw = float(wi.get("delta_win_pct", 0.0))
                lines.append(
                    f"| {title_zh} | {wi['expected_npxg_for']:.2f}（{wi['delta_npxg_for']:+.2f}） | "
                    f"{wi['expected_npxg_against']:.2f}（{wi['delta_npxg_against']:+.2f}） | "
                    f"**{wi['win_pct']:.1f}%**（{dw:+.1f}%） | {wi['draw_pct']:.1f}% | {wi['loss_pct']:.1f}% | **{wi['top_scoreline']}** |"
                )
            lines.append("")

    if tact:
        lines.extend(["## 2. 双方双向战术分析", ""])
        lines.append(f"- **阵型对位**：{team_name} 预计 **{tact.get('our_formation', '—')}** vs {fx['opponent']} 常用 **{tact.get('opp_formation', '—')}**")
        if opp_prof.get("style_tags"):
            lines.append(f"- **对手球风特征**：{' · '.join(opp_prof['style_tags'])}")
        opp_m = opp_prof.get("tactical_metrics") or {}
        if opp_m:
            lines.append(
                f"- **对手近 {opp_m.get('sample_matches', 0)} 场实测画像**："
                f"场均创造 {opp_m.get('avg_npxg_for', 0):.2f} 球 / 被攻 {opp_m.get('avg_npxg_against', 0):.2f} 球，"
                f"控球率 {opp_m.get('avg_possession_pct', 0):.1f}%，前场压制占比 {opp_m.get('avg_half_pitch_tilt', 0.5):.1%}，"
                f"压迫强度 PPDA {opp_m.get('avg_proxy_ppda', 0):.1f}"
            )
        opp_un = opp_prof.get("unavailable_players") or []
        if opp_un:
            un_s = "、".join(f"{u['player_name']}" for u in opp_un[:8])
            lines.append(f"- **对手公开缺阵名单**：{un_s}")
        lines.extend(["", "### 2.1 五维攻防博弈对照", "", "| 博弈维度 | 我方底牌与预期 | 对手打法与底牌 | 双向研判 |", "|---|---|---|---|"])
        for ax_r in tact.get("axes_matrix", []):
            lines.append(f"| **{ax_r['dimension']}** | {ax_r['our_side']} | {ax_r['opp_side']} | {ax_r['verdict']} |")

        if tact.get("key_1v1_battles"):
            lines.extend(["", "### 2.2 关键 1v1 胜负手对位", ""])
            for b in tact["key_1v1_battles"]:
                lines.append(f"- **{b['matchup']}**：{b['focus']}")

        lines.extend(["", "### 2.3 我方破局钥匙 vs 必须盯防的对手威胁", ""])
        for k in tact.get("our_tactical_keys", []):
            lines.append(f"- ✅ **我方钥匙**：{k}")
        for k in tact.get("opponent_threat_keys", []):
            lines.append(f"- ⚠️ **对手威胁**：{k}")

        opp_kp = opp_prof.get("key_players") or {}
        if opp_kp.get("available"):
            lines.extend(["", f"### 2.4 {fx['opponent']} 关键球员档案", "", "| 定位 | 球员 | 位置 | 近场出场 | 场均评分 | 进/助 | 场均xG | 场均xA | 场均创机 | 场均防守 |", "|---|---|---|---:|---:|---|---:|---:|---:|---:|"])
            seen_ok = set()
            for cat, plist in (
                ("头号射手", opp_kp.get("top_attackers", [])[:3]),
                ("组织发动", opp_kp.get("top_creators", [])[:2]),
                ("防线中枢", opp_kp.get("defensive_anchors", [])[:2]),
            ):
                for op_p in plist:
                    if op_p["player_id"] in seen_ok:
                        continue
                    seen_ok.add(op_p["player_id"])
                    lines.append(
                        f"| {cat} | **{op_p['player_name']}** | {fmt_role_zh(op_p['tactical_role'] or op_p['line'])} | {op_p['mins']}m | "
                        f"{op_p['avg_rating']:.2f} | {op_p['goals']}球{op_p['assists']}助 | {op_p['xg_p90']:.2f} | "
                        f"{op_p['xa_p90']:.2f} | {op_p['chances_created_p90']:.1f} | {op_p['def_actions_p90']:.1f} |"
                    )
            if opp_kp.get("goalkeeper"):
                ogk = opp_kp["goalkeeper"]
                lines.append(
                    f"| 主力门将 | **{ogk['player_name']}** | 门将 | {ogk['mins']}m | {ogk['avg_rating']:.2f} | "
                    f"{ogk['saves']}扑救 / 超额救{ogk['goals_prevented']:+.2f}球 | — | — | — | — |"
                )

        if opp_prof.get("recent_matches"):
            lines.extend(["", f"### 2.5 {fx['opponent']} 近期比赛走势", "", "| 日期 | 赛事 | 对手 | 主客 | 比分 | 预期进球 | 预期失球 | 控球率 |", "|---|---|---|---|---|---:|---:|---:|"])
            for rm in opp_prof["recent_matches"][-6:]:
                lines.append(f"| {rm['date']} | {rm['competition']} | {rm['opponent']} | {rm['venue']} | **{rm['score']}** ({rm['result']}) | {rm['npxg_for']:.2f} | {rm['npxg_against']:.2f} | {rm['possession_pct']:.1f}% |")

        # 2.6 Coach Analytics & Bidirectional Cross-Matchup (Engine 3 Capability Fusion)
        if e3.get("available"):
            oc = e3.get("our_coach_profile") or {}
            ac = e3.get("opp_coach_profile") or {}
            tf = e3.get("tactical_field") or {}
            if oc.get("available") or ac.get("available"):
                lines.extend(["", "### 2.6 双方主帅画像、核心部署与双向体系交叉博弈", ""])
                lines.extend([
                    "| 维度 | 我方主帅画像 | 对手主帅画像 |",
                    "|---|---|---|",
                ])

                def _fmt_coach_cells(cp: Dict[str, Any]) -> Dict[str, str]:
                    if not cp.get("available"):
                        return {k: "样本暂缺" for k in ("name", "form", "style", "zones", "subs", "trusted")}
                    cname = str(cp.get("coach_name") or "—")
                    sn = int(cp.get("sample_matches", 0))
                    pf = str(cp.get("primary_formation") or "—")
                    sf = cp.get("secondary_formation")
                    form_s = f"**{pf}** / 备选 {sf}" if sf else f"**{pf}**（阵型高度固定）"
                    style_s = " · ".join(fmt_style_code_zh(s) for s in cp.get("style_codes", [])[:3]) or "攻守均衡"
                    az = (cp.get("style_vector") or {}).get("attacking_zones_pct") or {}
                    zones_s = f"{az.get('left', 33):.0f}% / {az.get('center', 34):.0f}% / {az.get('right', 33):.0f}%"
                    sh = cp.get("substitution_habits") or {}
                    fmin = sh.get("avg_first_tactical_sub_min")
                    if fmin is not None:
                        subs_s = f"第 {fmin:.0f} 分钟（65分前 {float(sh.get('pre_65m_first_sub_rate', 0))*100:.0f}%）"
                    else:
                        subs_s = "样本不足"
                    trust_s = "、".join(
                        f"{x['player_name']}({x['sub_appearances']}次)"
                        for x in (sh.get("trusted_impact_subs") or [])[:3]
                    ) or "—"
                    return {
                        "name": f"{cname}（近 {sn} 场）",
                        "form": form_s,
                        "style": style_s,
                        "zones": zones_s,
                        "subs": subs_s,
                        "trusted": trust_s,
                    }

                oc_c = _fmt_coach_cells(oc)
                ac_c = _fmt_coach_cells(ac)
                lines.extend([
                    f"| **主帅与样本** | {oc_c['name']} | {ac_c['name']} |",
                    f"| **主打阵型 / 备选** | {oc_c['form']} | {ac_c['form']} |",
                    f"| **球风标签** | {oc_c['style']} | {ac_c['style']} |",
                    f"| **三路进攻占比（左/中/右）** | {oc_c['zones']} | {ac_c['zones']} |",
                    f"| **换人习惯（首换均分 / 65'前）** | {oc_c['subs']} | {ac_c['subs']} |",
                    f"| **头号信任替补** | {oc_c['trusted']} | {ac_c['trusted']} |",
                    "",
                ])

                # "Who does what" special role deployments
                our_roles = oc.get("role_deployments") or []
                opp_roles = ac.get("role_deployments") or []
                if our_roles:
                    r_txt = "；".join(
                        f"**{rd['player_name']}**（{fmt_adaptation_role_zh(rd['adaptation_code'])}，近 {rd['starts_in_role']}/{rd['total_starts']} 场首发）"
                        for rd in our_roles[:4]
                    )
                    lines.append(f"- **我方主帅专项角色部署（让谁干什么）**：{r_txt}")
                if opp_roles:
                    r_txt = "；".join(
                        f"**{rd['player_name']}**（{fmt_adaptation_role_zh(rd['adaptation_code'])}，近 {rd['starts_in_role']}/{rd['total_starts']} 场首发）"
                        for rd in opp_roles[:3]
                    )
                    lines.append(f"- **对手主帅专项角色部署**：{r_txt}")
                if tf.get("available"):
                    oa = tf.get("our_cross_adaptation") or {}
                    aa = tf.get("opp_cross_adaptation") or {}
                    o_fam = oa.get("vs_formation_family") or {}
                    a_fam = aa.get("vs_formation_family") or {}
                    lines.append(
                        f"- **双向体系交叉研判**：本场博弈定性「**{fmt_clash_code_zh(tf.get('clash_code'))}**」。"
                        + (
                            f"我方近 {o_fam['sample_n']} 场面对对手同类型防线体系时，场均进攻残差 {float(o_fam.get('raw_res_att', o_fam.get('mean_att_residual', 0))):+.2f}、防守残差 {float(o_fam.get('raw_res_def', o_fam.get('mean_def_residual', 0))):+.2f}；"
                            if o_fam.get("sample_n", 0) >= 3
                            else "我方与对手同类型体系样本仍在积累中，采用温和体系先验修正；"
                        )
                        + (
                            f"对手近 {a_fam['sample_n']} 场面对我方体系时场均进攻残差 {float(a_fam.get('raw_res_att', a_fam.get('mean_att_residual', 0))):+.2f}。"
                            if a_fam.get("sample_n", 0) >= 3
                            else "对手面对我方体系暂缺大样本历史。"
                        )
                    )
                    gks = tf.get("starting_goalkeepers") or {}
                    if gks.get("our_gk_name") or gks.get("opp_gk_name"):
                        ogk_s = f"{gks['our_gk_name']}（场均超额扑救 {gks['our_gk_goals_prevented_p90']:+.2f}球）" if gks.get("our_gk_goals_prevented_p90") is not None else "常规基准"
                        agk_s = f"{gks['opp_gk_name']}（场均超额扑救 {gks['opp_gk_goals_prevented_p90']:+.2f}球）" if gks.get("opp_gk_goals_prevented_p90") is not None else "常规基准"
                        lines.append(f"- **双方主力门将兜底对比**：我方 {ogk_s} vs 对手 {agk_s}")

            # 2.7 Environment Factors, Standings Stakes & Sandwich Schedule
            env = e3.get("environment") or {}
            if env.get("available"):
                o_env = env.get("our_environment") or {}
                a_env = env.get("opponent_environment") or {}

                def _fmt_env_side(side_name: str, se: Dict[str, Any]) -> str:
                    if not se or not se.get("available"):
                        return f"- **{side_name}**：暂缺积分榜与赛程前瞻记录。"
                    parts = [f"战略态势判断为「**{fmt_environment_posture_zh(se.get('strategic_posture'))}**」（预估轮换倾向 {float(se.get('rotation_propensity', 0))*100:.0f}%）"]
                    cs = se.get("current_stakes_detail") or {}
                    ds = se.get("domestic_stakes_detail") or {}
                    c_rank = cs.get("rank_idx") or cs.get("rank")
                    c_pts = cs.get("pts") if cs.get("pts") is not None else cs.get("points", 0)
                    d_rank = ds.get("rank_idx") or ds.get("rank")
                    d_pts = ds.get("pts") if ds.get("pts") is not None else ds.get("points", 0)
                    if c_rank:
                        c_name = cs.get("competition_name") or "本赛事"
                        parts.append(f"{c_name}排名第 **{c_rank}**（{c_pts}分，{fmt_stakes_zh(se.get('current_stakes_code'))}）")
                    if d_rank and ds.get("competition_id") != cs.get("competition_id"):
                        d_name = ds.get("competition_name") or "国内联赛"
                        parts.append(f"{d_name}排名第 **{d_rank}**（{d_pts}分，{fmt_stakes_zh(se.get('domestic_stakes_code'))}）")
                    nf = se.get("next_fixture_7d")
                    if nf:
                        vn = "主场" if nf.get("is_home") else "客场"
                        parts.append(f"赛后仅隔 **{nf['hours_after_target']:.0f} 小时**将{vn}迎战 **{nf['opponent_name']}**（{nf['competition_name']}，{fmt_sandwich_zh(se.get('sandwich_code'))}）")
                    hr = se.get("historical_cup_rotation") or {}
                    if hr.get("available") and hr.get("cup_matches", 0) >= 2:
                        parts.append(f"该主帅历史杯赛较联赛额外轮换幅度约 **{float(hr.get('cup_rotation_delta', 0))*100:+.0f}%**")
                    return f"- **{side_name}**：" + "；".join(parts) + "。"

                lines.extend([
                    "",
                    "### 2.7 赛事环境、积分形势与多线赛程研判",
                    "",
                    _fmt_env_side(team_name, o_env),
                    _fmt_env_side(fx["opponent"], a_env),
                ])
        lines.append("")

    lines.extend(["## 3. 本场预期态势 vs 赛季常态（七维能力雷达）", ""])
    clean_fat_reasons = [r for r in fat.get("reasons", []) if "门将低代谢" not in r and "引擎2.5" not in r]
    if clean_fat_reasons:
        lines.append(f"- **赛程与体能影响**：{'；'.join(clean_fat_reasons)}")
    lines.append(f"- **对手联赛攻防基准**：场均进攻 {opp_b['opp_smoothed_xg_for']:.2f} 球 / 场均失防 {opp_b['opp_smoothed_xg_against']:.2f} 球")
    lines.append("")
    if cf.get("png") or cf.get("svg"):
        lines.extend([f"![{team_name} 赛前态势雷达]({cf.get('png') or cf.get('svg')})", ""])

    lines.extend([
        "| 技战术维度 | 赛季常态 | **本场预期** | 较常态变化 |",
        "|---|---:|---:|---:|",
    ])
    for r in preview.get("comparison_table", []):
        ak = r["axis_key"]
        lines.append(
            f"| **{r['axis_zh']}** | {fmt_axis_raw(ak, r['baseline_raw'])}（{r['baseline_score']:.0f}分） | "
            f"**{fmt_axis_raw(ak, r['expected_raw'])}**（{r['expected_score']:.0f}分） | "
            f"{fmt_axis_delta(ak, r['delta_raw'])}（{r['delta_score']:+.1f}分） |"
        )

    # 3.1 Auto-discovered Factor Ledger Breakdown (Zero Raw Codes)
    if factor_ledger:
        lines.extend([
            "",
            "### 3.1 赛前预期核心修正因素拆解",
            "",
            "| 影响维度 | 具体因素 | 作用方向 | 修正幅度 |",
            "|---|---|---|---:|",
        ])
        for fc in factor_ledger:
            fzh = fmt_factor_contribution_zh(fc)
            lines.append(f"| {fzh['domain_zh']} | {fzh['label_zh']} | {fzh['target_zh']} | **{fzh['impact_zh']}** |")

    if pdos.get("available"):
        lines.extend([
            "",
            f"## 4. 详细球员技术数据与本场个人预期（预计阵型 {pdos.get('projected_formation', '—')}）",
            "",
            f"> {pdos.get('projection_disclaimer', '')}",
            "",
            "### 4.1 预计首发 11 人与本场预期表现",
            "",
            "| 位置 | 球员 | 预计出场 | 近期评分 → **预期评分** | 场均xG → **预期xG** | 场均xA → **预期xA** | 射术转化 | 场均推进 | 场均防守 → **预期防守** | 场均争顶 | 门将预期 | 体能状态 | 角色与看点 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for p in pdos.get("projected_xi", []):
            gk_col = f"面对射正 {p['exp_xgot_faced']:.2f} / 救{p['exp_goals_prevented']:+.2f}" if p["line"] == "GK" else "—"
            xg_col = "—" if p["line"] == "GK" else f"{p['gs_weighted_xg_p90']:.2f} → **{p['exp_xg']:.2f}**"
            xa_col = "—" if p["line"] == "GK" else f"{p['gs_weighted_xa_p90']:.2f} → **{p['exp_xa']:.2f}**"
            def_col = "—" if p["line"] == "GK" else f"{p['def_actions_p90']:.1f} → **{p['exp_def_actions']:.1f}**"
            lines.append(
                f"| {fmt_role_zh(p['line'])} | **{p['player_name']}** | {p['projected_role_status']}（{p['expected_mins']}m） | "
                f"{p['rating_avg_15m']:.2f} → **{fmt_val(p['exp_rating'])}** | {xg_col} | {xa_col} | "
                f"{p['finishing_xgot_minus_xg']:+.2f} | {p['progression_passes_p90']:.1f} | {def_col} | "
                f"{p['aerials_won_p90']:.1f} | {gk_col} | {_fmt_ml_badge_md(p, human=True)} | {p['projection_note']} |"
            )

        if pdos.get("projected_bench") or pdos.get("unavailable_watch"):
            lines.extend([
                "",
                "### 4.2 关键替补后手与伤停名单",
                "",
                "| 状态 | 球员 | 位置 | 近期出场 | 评分 | 场均xG | 场均xA | 场均过人 | 替补预期参与进球 | 体能状态 | 备注 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
            ])
            for p in pdos.get("projected_bench", []):
                lines.append(
                    f"| 替补后手 | **{p['player_name']}** | {fmt_role_zh(p['line'])} | {p['window_mins']}m | {p['rating_avg_15m']:.2f} | "
                    f"{p['gs_weighted_xg_p90']:.2f} | {p['gs_weighted_xa_p90']:.2f} | {p['dribbles_succ_p90']:.1f} | "
                    f"**{p['exp_goal_involvement']:.2f}**（{p['expected_mins']}m） | {_fmt_ml_badge_md(p, human=True)} | {p['projection_note']} |"
                )
            for p in pdos.get("unavailable_watch", []):
                lines.append(
                    f"| 伤停缺阵 | **{p['player_name']}** | {fmt_role_zh(p['line'])} | {p['window_mins']}m | {p['rating_avg_15m']:.2f} | "
                    f"{p['gs_weighted_xg_p90']:.2f} | {p['gs_weighted_xa_p90']:.2f} | {p['dribbles_succ_p90']:.1f} | "
                    f"缺阵 | {_fmt_ml_badge_md(p, human=True)} | {p['injury_status_label']} |"
                )

    triggers: List[str] = []
    if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
        lines.extend(["", "## 5. 赛前球员体能状态与轮换预案", ""])
        if cf.get("readiness_png") or cf.get("readiness_svg"):
            lines.extend([f"![{team_name} 赛前体能状态分布]({cf.get('readiness_png') or cf.get('readiness_svg')})", ""])
        if isinstance(pm_ctx, dict) and pm_ctx.get("available"):
            lr = pm_ctx.get("line_readiness", {})
            line_str = " ｜ ".join(
                f"{fmt_role_zh(ln)} **{lr[ln]['weighted_readiness']:.1f}**"
                for ln in ("GK", "DEF", "MID", "FWD")
                if ln in lr and lr[ln].get("count", 0) > 0
            )
            lines.append(f"- **四线平均体能分**：{line_str}（外场主力均值 **{pm_ctx['core_outfield_readiness']:.1f}**）")
            lines.append("")
        lines.extend([
            "| 球员 | 位置 | 年龄 | 近14天出场 | 体能储备 | 竞技活跃度 | 综合体能分 | 当前状态 | 主要表现特征 | 轮换建议 |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for p in engine2_ml["players"][:18]:
            drv = "；".join(fmt_driver_zh(d) for d in p.get("top_drivers", [])[:2])
            lines.append(
                f"| **{p['player_name']}** | {fmt_role_zh(p['tactical_role'])} | {p['age']}岁 | {p['raw_mins_14d']}分钟 | "
                f"{p['physiological_freshness']:.1f} | {p['athletic_trend_score']:.1f} | "
                f"**{p['readiness_score']:.1f}** | {fmt_quadrant_zh(p['quadrant'])} | {drv} | {fmt_cap_zh(p['recommended_minutes_cap'])} |"
            )
        triggers = engine2_ml.get("summary_counts", {}).get("manual_gate_10_triggers", [])

    env_gate10 = [
        fmt_gate10_prompt_zh(code)
        for code in ((e3.get("environment") or {}).get("gate10_prompts") or [])
    ]
    gate_note = f"本场重点线下核实名单：**{'、'.join(triggers)}**。" if triggers else "本场无新增异常预警，按赛前常规流程与队医核实即可。"
    lines.extend([
        "",
        "## 6. 赛前人工核查备忘（第 10 项人工一票否决核查清单）",
        "",
        f"> 赛前 48 小时请结合队医报告与更衣室动态，重点复核隐性轻伤、续约/转会心态波动及训练投入度。{gate_note}",
    ])
    for ep in env_gate10:
        lines.append(f"- **赛程战略核实**：{ep}")
    lines.append("")
    return "\n".join(lines)


def render_match_review_markdown(
    team_name: str,
    review: Dict[str, Any],
    chart_files: Optional[Dict[str, Any]] = None,
) -> str:
    """Render finished, human-readable Broadcaster Post-Match Review Markdown (with post-match physical chart & coach drift)."""
    if not review.get("available"):
        return f"# {team_name} 赛后复盘报告\n\n> {review.get('reason', '暂无完赛复盘数据。')}\n"

    mi = review["match_info"]
    hl = review["headline"]
    bp = review["bayesian_posterior_update"]
    cf = chart_files or {}
    vb = review.get("verdict_banner") or {}
    diff = review.get("pre_vs_post_diff") or {}
    pe = review.get("player_evaluation") or {}
    tr = review.get("tactical_review") or {}
    phf = review.get("player_highlights_and_flaws") or {}
    insights = review.get("key_insights") or []
    updates = review.get("key_data_updates") or {}
    drift = review.get("tactical_drift") or {}

    lines = [
        f"# {team_name}（{mi['venue_label']}）{mi['score']} {mi['opponent']} — 赛后深度复盘",
        "",
        f"> **{mi['competition']}** ｜ {fmt_kickoff_zh(mi.get('kickoff_utc'))} ｜ 含金量定性：**{vb.get('authenticity_tag', '赛后复盘')}**",
        "",
    ]

    # =========================================================================
    # LAYER 1: POST-MATCH VERDICT + INSIGHTS + HIGHLIGHTS/FLAWS
    # =========================================================================
    if vb:
        lines.extend([
            "## 🎙️ 解说台赛后复盘总览",
            "",
            f"{vb.get('headline_summary', '')}",
            "",
            f"- **🌟 全场最佳**：{vb.get('mvp_text', '—')}",
            f"- **📈 最大惊喜**：{vb.get('top_overperformer_text', '—')}",
            f"- **📉 最大落差**：{vb.get('top_underperformer_text', '—')}",
            f"- **🚑 伤退动态**：{vb.get('injury_alert_text', '—')}",
            "",
        ])

    if insights:
        lines.extend(["### 💡 核心 Insights", ""])
        for idx, ins in enumerate(insights, 1):
            lines.append(f"{idx}. **{ins['category']}｜{ins['title']}**：{ins['detail']}")
        lines.append("")

    if tr.get("tactical_highlights") or tr.get("tactical_flaws"):
        lines.extend(["### ⚡ 战术亮点与败笔", ""])
        for h in tr.get("tactical_highlights", []):
            lines.append(f"- ✅ **{h['tag']}**：{h['title']}（{h['evidence']}）")
        for f_item in tr.get("tactical_flaws", []):
            lines.append(f"- ❌ **{f_item['tag']}**：{f_item['title']}（{f_item['evidence']}）")
        lines.append("")

    if phf.get("highlights") or phf.get("flaws"):
        lines.extend(["### 🌟 球员亮点与败笔", ""])
        for h in phf.get("highlights", []):
            lines.append(f"- {h['badge']} **{h['player_name']}**（{fmt_role_zh(h['line'])}）：{h['stat_line']}。**归因**：{h['commentary']}。")
        for f_item in phf.get("flaws", []):
            lines.append(f"- {f_item['badge']} **{f_item['player_name']}**（{fmt_role_zh(f_item['line'])}）：{f_item['stat_line']}。**归因**：{f_item['commentary']}。")
        opp_sp = phf.get("opponent_spotlight") or {}
        if opp_sp.get("available") and opp_sp.get("top_performers"):
            o_top = "；".join(
                f"**{x['player_name']}**（{fmt_role_zh(x['line'])}，评分{x['rating']:.1f}）"
                for x in opp_sp["top_performers"][:3]
            )
            lines.append(f"- 🔎 **对手本场最活跃球员（{opp_sp.get('formation') or '—'}）**：{o_top}")
        lines.append("")

    lines.extend(["---", ""])

    # =========================================================================
    # LAYER 2: PRE-VS-POST DIFF -> PLAYER DELTA -> TACTICS + COACH DRIFT -> PHYSICAL SHIFT -> UPDATES -> CHECKLIST
    # =========================================================================
    lines.extend(["## 1. 赛前预测 vs 赛后实况对比", ""])
    if diff:
        lines.append(f"> {diff.get('snapshot_label', '—')}")
        lines.append("")
        for b in diff.get("narrative_diff_bullets", []):
            lines.append(f"- {b}")
    else:
        lines.append(
            f"- 赛前预期 {hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f} → "
            f"**本场实测** {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f}（净值 {hl['actual_net_npxg']:+.2f}）→ "
            f"**含金量修正** {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}（净值 {hl['adjusted_net_npxg']:+.2f}）"
        )
    lines.append("")
    if cf.get("png") or cf.get("svg"):
        lines.extend([f"![{team_name} 赛后技战术雷达]({cf.get('png') or cf.get('svg')})", ""])

    lines.extend([
        "| 技战术维度 | 赛前预期 | **本场实测** | **含金量修正** | 实测 vs 预期 | 修正幅度 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in review.get("comparison_table", []):
        ak = r["axis_key"]
        lines.append(
            f"| **{r['axis_zh']}** | {fmt_axis_raw(ak, r['expected_raw'])}（{r['expected_score']:.0f}分） | "
            f"**{fmt_axis_raw(ak, r['actual_raw'])}**（{r['actual_score']:.0f}分） | "
            f"**{fmt_axis_raw(ak, r['adjusted_raw'])}**（{r['adjusted_score']:.0f}分） | "
            f"{fmt_axis_delta(ak, r['actual_vs_expected_raw'])} | {fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])} |"
        )

    if tr.get("match_events_timeline"):
        lines.extend(["", "### 1.2 比赛关键节点回放", ""])
        for ev in tr["match_events_timeline"]:
            lines.append(f"- **`{ev['minute']}'`** {ev['text']}")

    if pe.get("available"):
        lines.extend(["", "## 2. 球员实测表现 vs 预期偏差与归因", ""])
        if cf.get("player_delta_png") or cf.get("player_delta_svg"):
            lines.extend([f"![{team_name} 球员实测 vs 预期表现]({cf.get('player_delta_png') or cf.get('player_delta_svg')})", ""])

        lines.extend(["### 2.1 📈 超出预期球员与原因归因", ""])
        if pe.get("overperformers"):
            lines.extend([
                "| 球员 | 位置 | 出场 | 评分（预期→实测） | xG / xA（预期→实测） | 进/助 | 偏差分 | 表现归因 |",
                "|---|---|---:|---:|---:|---|---:|---|",
            ])
            for p in pe["overperformers"]:
                xga_s = f"超额扑救 {p['actual_goals_prevented']:+.2f}球" if p["line"] == "GK" else f"{p['exp_xg']:.2f}/{p['exp_xa']:.2f} → **{p['actual_xg']:.2f}/{p['actual_xa']:.2f}**"
                lines.append(
                    f"| **{p['player_name']}** | {fmt_role_zh(p['tactical_role'] or p['line'])} | {p['minutes_played']}m | "
                    f"{p['exp_rating']:.1f} → **{p['actual_rating']:.1f}**（{p['delta_rating']:+.1f}） | {xga_s} | "
                    f"{p['goals']}球{p['assists']}助 | **{p['perf_vs_exp_score']:+.2f}** | {'；'.join(p['causes'])} |"
                )
        else:
            lines.append("> 本场无显著超出预期的球员。")

        lines.extend(["", "### 2.2 📉 低于预期球员与原因归因", ""])
        if pe.get("underperformers"):
            lines.extend([
                "| 球员 | 位置 | 出场 | 评分（预期→实测） | xG / xA（预期→实测） | 失误/错失/被过 | 赛前体能 | 偏差分 | 表现归因 |",
                "|---|---|---:|---:|---:|---|---:|---:|---|",
            ])
            for p in pe["underperformers"]:
                xga_s = f"超额扑救 {p['actual_goals_prevented']:+.2f}球" if p["line"] == "GK" else f"{p['exp_xg']:.2f}/{p['exp_xa']:.2f} → **{p['actual_xg']:.2f}/{p['actual_xa']:.2f}**"
                pre_s = f"{p['pre_readiness']:.1f}" if p["pre_readiness"] is not None else "—"
                lines.append(
                    f"| **{p['player_name']}** | {fmt_role_zh(p['tactical_role'] or p['line'])} | {p['minutes_played']}m | "
                    f"{p['exp_rating']:.1f} → **{p['actual_rating']:.1f}**（{p['delta_rating']:+.1f}） | {xga_s} | "
                    f"{p['errors_led_shot']}/{p['big_chances_missed']}/{p['dribbled_past']} | {pre_s} | "
                    f"**{p['perf_vs_exp_score']:+.2f}** | {'；'.join(p['causes'])} |"
                )
        else:
            lines.append("> 本场无显著低于预期的球员。")

        lines.extend([
            "",
            "### 2.3 全员出场数据对照",
            "",
            "| 球员 | 身份 | 出场 | 评分（实/期） | 进/助 | 预期进球（实/期） | 预期助攻（实/期） | 防守（实/期） | 对抗胜率（实/常） | 传球% | 偏差分 | 评价 | 参考样本 |",
            "|---|---|---:|---|---:|---|---|---|---|---:|---:|---|---|",
        ])
        for p in pe.get("all_players", []):
            du_s = f"{p['actual_duel_pct']:.0f}% / {p['base_duel_pct']:.0f}%" if p["actual_duel_pct"] is not None else "—"
            pa_s = f"{p['actual_pass_acc']:.0f}%" if p["actual_pass_acc"] is not None else "—"
            lines.append(
                f"| **{p['player_name']}** | {'首发' if p['is_starter'] else '替补'} | {p['minutes_played']}m | "
                f"**{p['actual_rating']:.1f}** / {p['exp_rating']:.1f} | {p['goals']}球{p['assists']}助 | "
                f"{p['actual_xg']:.2f} / {p['exp_xg']:.2f} | {p['actual_xa']:.2f} / {p['exp_xa']:.2f} | "
                f"{p['actual_def_actions']} / {p['exp_def_actions']:.1f} | {du_s} | {pa_s} | "
                f"{p['perf_vs_exp_score']:+.2f} | {fmt_status_zh(p['status'])} | {fmt_baseline_source_zh(p['baseline_source'])} |"
            )

    if tr:
        bm = tr.get("both_teams_mirror") or {}
        lines.extend([
            "",
            "## 3. 双向战术复盘与进攻通道拆解",
            "",
            f"- **全场场面镜像**：{bm.get('our_team', team_name)}（{bm.get('our_formation', '—')}，控球 {bm.get('our_possession_pct', '—')}%，非点球机会 {bm.get('our_npxg', '—')}，禁区触球 {bm.get('our_box_touches', '—')} 次）"
            f" vs {bm.get('opp_team', mi['opponent'])}（{bm.get('opp_formation', '—')}，控球 {bm.get('opp_possession_pct', '—')}%，非点球机会 {bm.get('opp_npxg', '—')}，禁区触球 {bm.get('opp_box_touches', '—')} 次）",
            "",
            "### 3.1 战术执行与赛前预期的核心偏离",
            "",
            "| 战术环节 | 赛前预期 | 本场实况 | 原因归因 |",
            "|---|---|---|---|",
        ])
        for dv in tr.get("tactical_deviations", []):
            lines.append(f"| **{dv['area']}** | {dv['expected']} | {dv['actual']} | {dv['reason']} |")

        lines.extend([
            "",
            "### 3.2 五条进攻通道实测 vs 赛季场均",
            "",
            "| 通道 | 本场进攻机会（射门） | 赛季场均 | 进攻偏差 | 本场被攻机会（被射） | 赛季场均失 | 防守偏差 | 通道净值 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ch in tr.get("channel_comparison", []):
            lines.append(
                f"| **{ch['channel_zh']}** | {ch['match_npxg_for']:.2f}（{ch['match_shots_for']}射） | {ch['season_avg_npxg_for']:.2f} | "
                f"{ch['delta_attack_vs_avg']:+.2f} | {ch['match_npxg_against']:.2f}（{ch['match_shots_against']}射） | "
                f"{ch['season_avg_npxg_against']:.2f} | {ch['delta_defense_vs_avg']:+.2f} | **{ch['match_net_npxg']:+.2f}** |"
            )

        # 3.3 Both Coaches' Halftime Pivot & Substitution Execution Audit (Engine 3 Capability Fusion)
        if drift.get("available"):
            oc_ex = drift.get("our_coach_execution") or {}
            ac_ex = drift.get("opp_coach_execution") or {}
            ch_dr = drift.get("channel_drift") or {}

            def _fmt_coach_exec(side: str, ex: Dict[str, Any]) -> str:
                if not ex.get("available"):
                    return f"- **{side}**：本场暂缺主帅换人与半场通道细粒度记录。"
                cname = ex.get("coach_name") or side
                f_str = (
                    f"主动变阵（常态 {ex['expected_formation']} → 本场 **{ex['actual_formation']}**）"
                    if ex.get("formation_changed")
                    else f"沿用 **{ex.get('actual_formation') or '既定阵型'}**"
                )
                z_str = ""
                if ex.get("has_halftime_zone_data"):
                    h1, h2 = ex["attacking_zones_h1"], ex["attacking_zones_h2"]
                    dom_key = ex.get("dominant_h2_shift_corridor")
                    sh_dir = fmt_corridor_zh(dom_key)
                    dom_delta = float((ex.get("h1_to_h2_shift_pct") or {}).get(dom_key, ex.get("max_abs_h2_shift_pct", 0.0)))
                    z_str = f"；半场进攻走廊转移（左/中/右 {h1['left']:.0f}/{h1['center']:.0f}/{h1['right']:.0f}% → {h2['left']:.0f}/{h2['center']:.0f}/{h2['right']:.0f}%，下半场向{sh_dir}倾斜 {dom_delta:+.1f}%）"
                s_str = ""
                if ex.get("first_tactical_sub_min") is not None:
                    h_min = ex.get("coach_hist_first_sub_min")
                    delta_txt = f"（较常态 {h_min:.0f}' {'提前' if ex['first_sub_vs_habit_delta'] < 0 else '延后'} {abs(ex['first_sub_vs_habit_delta']):.0f} 分钟）" if (h_min is not None and ex.get("first_sub_vs_habit_delta") is not None) else ""
                    s_str = f"；第 **{ex['first_tactical_sub_min']}'** 启动首次战术换人{delta_txt}，全场共 {ex['tactical_subs_count']} 次战术调整"
                return f"- **{side}（{cname}）**：{f_str}{z_str}{s_str}。"

            lines.extend([
                "",
                f"### 3.3 双方主帅临场指挥与战术偏离复盘（{fmt_adherence_zh(drift.get('adherence_code'))}）",
                "",
                _fmt_coach_exec(team_name, oc_ex),
                _fmt_coach_exec(mi["opponent"], ac_ex),
            ])
            if ch_dr.get("available"):
                lines.append(
                    f"- **通道落点一致性**：本场五通道进攻分布与赛季常态相似度 **{ch_dr['cosine_similarity']*100:.0f}%**（整体偏移度 {ch_dr['l1_share_drift']*100:.0f}%）。"
                )

    # Section 4: Post-Match Physical State & Change Chart + Table
    triggers: List[str] = []
    pa = review.get("post_match_physical_audit")
    if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
        triggers = pa.get("summary", {}).get("manual_gate_10_triggers", [])
        lines.extend(["", "## 4. 赛后体能状态与本场消耗变化", ""])
        if cf.get("physical_shift_png") or cf.get("physical_shift_svg"):
            lines.extend([f"![{team_name} 赛后球员体能状态与消耗变化]({cf.get('physical_shift_png') or cf.get('physical_shift_svg')})", ""])
        lines.extend(_build_audit_table_md(pa, human=True))

    # Section 5: Key Data Updates Ledger
    lines.extend(["", "## 5. 重要数据更新账本", ""])
    if updates.get("team_posterior_updates"):
        lines.extend([
            "### 5.1 球队赛季攻防底盘更新",
            "",
            "| 核心基准 | 赛前 | **赛后更新** | 变动 | 走势解读 |",
            "|---|---:|---:|---:|---|",
        ])
        for u in updates["team_posterior_updates"]:
            lines.append(f"| **{u['metric']}** | {u['before']} | **{u['after']}** | {u['delta']} | {u['meaning']} |")
    else:
        lines.append(
            f"- 赛季攻防基准更新：场均进攻 {bp['prior_smoothed_npxg_for']:.3f} → {bp['posterior_smoothed_npxg_for']:.3f}（{bp['delta_npxg_for']:+.3f}）；"
            f"场均防守失位 {bp['prior_smoothed_npxg_against']:.3f} → {bp['posterior_smoothed_npxg_against']:.3f}（{bp['delta_npxg_against']:+.3f}）。"
        )

    if updates.get("quadrant_migrations"):
        lines.extend(["", "### 5.2 球员体能显著波动与伤退记录", "", "| 球员 | 位置 | 赛前体能 | 赛后体能（变化） | 状态变化 | 伤退 |", "|---|---|---:|---:|---|---|"])
        for qm in updates["quadrant_migrations"]:
            pre_s = f"{qm['pre_readiness']:.1f}" if qm["pre_readiness"] is not None else "—"
            post_s = f"{qm['post_readiness']:.1f}" if qm["post_readiness"] is not None else "—"
            d_s = f"（{qm['delta_readiness']:+.1f}）" if qm["delta_readiness"] is not None else ""
            lines.append(f"| **{qm['player_name']}** | {fmt_role_zh(qm['tactical_role'])} | {pre_s} | **{post_s}**{d_s} | {fmt_quadrant_shift_zh(qm['quadrant_shift'])} | {'⚠️ 伤退' if qm['injured_sub_out'] else '正常'} |")

    if updates.get("core_threshold_crossings"):
        lines.extend(["", "### 5.3 进入主力常规评估区间（出勤跨过 270 分钟）", ""])
        for tc in updates["core_threshold_crossings"]:
            lines.append(f"- **{tc['player_name']}**（{fmt_role_zh(tc['line'])}）：{tc['prior_mins']}分钟 → {tc['new_mins']}分钟（{tc['note']}）")

    if updates.get("workload_alerts_14d"):
        w_s = "；".join(f"**{w['player_name']}**（{fmt_role_zh(w['line'])}，近14天 {w['mins_14d']}分钟/{w['games_14d']}场，{fmt_load_light_zh(w['load_light'])}）" for w in updates["workload_alerts_14d"])
        lines.extend(["", f"- **近 14 天高负荷预警**：{w_s}"])

    gate_note = f"赛后重点跟进名单：**{'、'.join(triggers)}**。" if triggers else "赛后按常规恢复流程跟进即可。"
    lines.extend([
        "",
        "## 6. 赛后人工核查备忘（第 10 项人工一票否决核查清单）",
        "",
        f"> 请结合队医伤情复诊、训练恢复监测与更衣室沟通，最终敲定下一轮首发与轮换安排。{gate_note}",
        "",
    ])
    return "\n".join(lines)


def render_fatigue_backtest_markdown(team_name: str, payload: Dict[str, Any]) -> str:
    """Render Engine 2.5 Walk-Forward Backtest & Player Trajectory Replay Markdown (moved out of CLI)."""
    bt = payload.get("walk_forward_backtest") or {}
    md_lines = [
        f"# {team_name} 引擎 2.5 ML 个体体能模型 Walk-Forward 回测报告",
        "",
        f"- **训练语料**：`{payload.get('train_source')}`（外场 `{payload.get('train_outfield_rows')}` / 门将 `{payload.get('train_gk_rows')}` 条有效出场）",
        f"- **自动胜出冠军模型**：`{payload.get('champion_model')}` ｜ 80% 保形区间半宽 `{payload.get('conformal_q80_sigma')}σ`",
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
                f"{m['injury_onset_auroc'] if m['injury_onset_auroc'] is not None else '—'} | {inj_lift_s} |"
            )
        comp = bt.get("composite_readiness_oof")
        if comp:
            comp_inj_lift_s = f"{comp['top20_injury_lift']:.2f}×" if comp.get("top20_injury_lift") is not None else "—"
            md_lines.append(
                f"| **E25_Composite_Readiness (0-100)** | — | — | {comp['spearman_ic']:+.4f} | "
                f"{comp['drop_auroc'] if comp.get('drop_auroc') is not None else '—'} | {comp['top20_drop_lift']:.2f}× | "
                f"{comp['injury_onset_auroc'] if comp.get('injury_onset_auroc') is not None else '—'} | {comp_inj_lift_s} |"
            )

    md_lines.extend(["", "## 2. 重点球员赛前逐轮盲测回放（严格仅用开球前数据）", ""])
    for pname, rows in (payload.get("player_replays") or {}).items():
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

    md_lines.extend([
        "## 3. 【必附】第 10 项人工一票否决核查清单（严禁入模）",
        "",
        "> 模型回测仅使用 100% 公开连贯数据；更衣室化学反应、合同心态、主帅信任度与隐性微伤绝不入模，须在赛前线下核查。",
        "",
    ])
    return "\n".join(md_lines)


def render_tactical_backtest_markdown(team_name: str, payload: Dict[str, Any]) -> str:
    """Render Engine 3 Tactical & Cross-Matchup Walk-Forward Ablation Backtest Markdown."""
    md_lines = [
        f"# {team_name} 引擎 3 战术对位模型 Walk-Forward 消融回测报告",
        "",
        f"- **评测数据源**：`{payload.get('source_mode', 'unknown')}` ｜ 严格零泄露滚动评测场次：**{payload.get('n_eval_matches', 0)}** 场",
        f"- **统计功效分级**：`{payload.get('statistical_power_tier', 'N/A')}` ｜ 样本内零未来泄露（全部基线按 `< cutoff_utc` 滚动重建）",
        "",
    ]
    if payload.get("available"):
        base = payload.get("base_metrics") or {}
        tact = payload.get("full_engine3_metrics") or {}
        dlt = payload.get("lift_vs_base") or {}
        acc_delta = float(tact.get("outcome_accuracy_pct", 0.0)) - float(base.get("outcome_accuracy_pct", 0.0))
        md_lines.extend([
            "## 1. 严格时间前向滚动消融对比（Baseline vs Baseline + Engine 3 战术对位）",
            "",
            "| 评测方案 | 非点球 xG MAE (↓优) | 胜平负 RPS (↓优) | 胜平负 LogLoss (↓优) | 胜平负方向命中率 (↑优) |",
            "|---|---:|---:|---:|---:|",
            f"| **Baseline（滚动攻防基准 + 主客场）** | {base.get('npxg_mae', 0):.4f} | {base.get('rps', 0):.4f} | {base.get('logloss', 0):.4f} | {base.get('outcome_accuracy_pct', 0):.1f}% |",
            f"| **Baseline + Engine 3（主帅画像 + 1D 残差对位）** | {tact.get('npxg_mae', 0):.4f} | {tact.get('rps', 0):.4f} | {tact.get('logloss', 0):.4f} | {tact.get('outcome_accuracy_pct', 0):.1f}% |",
            f"| **净变化（Engine 3 − Baseline）** | {dlt.get('npxg_mae_delta', 0):+.4f} | {dlt.get('rps_delta', 0):+.4f} | {dlt.get('logloss_delta', 0):+.4f} | {acc_delta:+.1f}% |",
            "",
        ])
    else:
        md_lines.append(f"> 回测未满足最低滚动样本门槛：{payload.get('reason', '样本不足')}")
        md_lines.append("")

    md_lines.extend([
        "## 2. 【必附】第 10 项人工一票否决核查清单（严禁入模）",
        "",
        "> 战术对位回测严格基于公开历史赛事与阵型/事件语料，严禁将俱乐部高层非公开战略意图、更衣室关系或主帅私下轮换承诺写入模型，赛前仍需线下人工核实。",
        "",
    ])
    return "\n".join(md_lines)
