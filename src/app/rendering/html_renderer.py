from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Optional

from src.app.rendering.theme import (
    build_base_html_css,
    fmt_adaptation_role_zh,
    fmt_adherence_zh,
    fmt_avail_status_zh,
    fmt_axis_delta,
    fmt_axis_raw,
    fmt_baseline_source_zh,
    fmt_cap_zh,
    fmt_clash_code_zh,
    fmt_corridor_zh,
    fmt_driver_zh,
    fmt_environment_posture_zh,
    fmt_expected_return_zh,
    fmt_factor_contribution_zh,
    fmt_gate10_prompt_zh,
    fmt_injury_label_zh,
    fmt_kickoff_zh,
    fmt_load_light_zh,
    fmt_quadrant_shift_zh,
    fmt_quadrant_zh,
    fmt_role_zh,
    fmt_rotation_reasons_zh,
    fmt_sandwich_zh,
    fmt_stakes_zh,
    fmt_status_zh,
    fmt_style_code_zh,
    fmt_tactical_role_zh,
    fmt_val,
    fmt_what_if_title_zh,
)


def _tier_badge_cls(tier: Any) -> str:
    t = str(tier or "")
    if t in ("RED_HIGH_RISK", "UNAVAILABLE_OUT"):
        return "badge-red"
    if t == "AMBER_WATCH":
        return "badge-amber"
    return "badge-green"


def _fmt_ml_badge_html(p: Dict[str, Any], human: bool = False) -> str:
    tier = p.get("ml_risk_tier", "GREEN_READY")
    if tier == "UNAVAILABLE_OUT" or p.get("is_injured_or_unavail"):
        return "<span class='badge badge-red'>🏥 伤停缺阵</span>"
    sc = p.get("ml_readiness_score")
    if sc is None:
        return "<span class='muted'>—</span>"
    cls = _tier_badge_cls(tier)
    if human:
        return f"<span class='badge {cls}'>{sc:.1f} {escape(fmt_quadrant_zh(p.get('ml_quadrant', '')))}</span>"
    quad = str(p.get("ml_quadrant", "")).split("_")[0]
    return f"<span class='badge {cls}'>{sc:.1f} {escape(quad)}</span>"


def _fmt_ath_zh_html(y_ath: float) -> str:
    if y_ath >= 0.55:
        return f"活力极佳 ({y_ath:+.2f})"
    if y_ath >= 0.10:
        return f"充沛 ({y_ath:+.2f})"
    if y_ath <= -0.35:
        return f"明显下滑 ({y_ath:+.2f})"
    return f"平稳 ({y_ath:+.2f})"


def _render_audit_table_rows_html(audit_rows: List[Dict[str, Any]], human: bool = False) -> str:
    arows = []
    for ar in audit_rows:
        pf = ar.get("pre_freshness")
        imf = ar.get("immediate_post_freshness")
        drn = ar.get("acute_freshness_drain")
        if pf is not None and imf is not None:
            drn_v = float(drn) if drn is not None else (float(imf) - float(pf))
            imm_html = f"{float(pf):.1f} → <strong>{float(imf):.1f}</strong> <span class='muted'>({drn_v:+.1f})</span>"
        else:
            pre_s = f"{ar['pre_readiness']:.1f}" if ar.get("pre_readiness") is not None else "—"
            post_s = f"{ar['post_readiness']:.1f}" if ar.get("post_readiness") is not None else "—"
            imm_html = f"{pre_s} → <strong>{post_s}</strong>"

        nf = ar.get("next_match_freshness")
        rh = ar.get("next_match_recovery_hours")
        next_html = f"{float(nf):.1f}" + (f" <span class='muted'>(+{float(rh):.0f}h)</span>" if rh is not None else "") if nf is not None else "—"
        dt_tr = ar.get("delta_trend")
        tr_tail = f" / 趋势{float(dt_tr):+.1f}" if dt_tr is not None else ""
        cls = _tier_badge_cls(ar.get("post_risk_tier"))
        inj_badge = "<span class='badge badge-red'>🚑 伤退入伤停池</span>" if ar.get("injured_sub_out") else "正常"

        if human:
            arows.append(
                f"<tr><td><strong>{escape(ar['player_name'])}</strong></td><td>{escape(fmt_tactical_role_zh(ar.get('tactical_role')))}</td>"
                f"<td>{ar['minutes_played']}m</td><td>{imm_html}</td><td>{next_html}</td>"
                f"<td>{escape(_fmt_ath_zh_html(float(ar['observed_y_ath'])) + tr_tail)}</td>"
                f"<td><span class='badge {cls}'>{escape(fmt_quadrant_shift_zh(ar['quadrant_shift']))}</span></td>"
                f"<td>{inj_badge}</td></tr>"
            )
        else:
            y_col = f"{ar['observed_y_ath']:+.2f}" + (f" ({float(dt_tr):+.1f})" if dt_tr is not None else "")
            arows.append(
                f"<tr><td><strong>{escape(ar['player_name'])}</strong></td><td>{escape(fmt_tactical_role_zh(ar.get('tactical_role')))}</td>"
                f"<td>{ar['minutes_played']}m</td><td>{ar['eq_load_this_match']:.1f}m</td>"
                f"<td>{imm_html}</td><td>{next_html}</td>"
                f"<td>{escape(y_col)}</td>"
                f"<td><span class='badge {cls}'>{escape(fmt_quadrant_shift_zh(ar['quadrant_shift']))}</span></td>"
                f"<td>{inj_badge}</td></tr>"
            )
    return "".join(arows)


def render_html_report(report: Dict[str, Any], artifacts: Dict[str, Dict[str, Any]]) -> str:
    """Render standalone, zero-CDN executive HTML dashboard with inline SVG radars & MECE tables."""
    team = escape(str(report.get("team", "Unknown")))
    meta = report.get("meta", {})
    e1 = report.get("engine1", {})
    t1 = e1.get("team_engine1", {}) if isinstance(e1, dict) else {}
    e2 = report.get("engine2", {})
    radars = report.get("radar_profiles", {})
    preview = report.get("match_preview", {})
    review = report.get("match_review", {})

    def _svg(key: str) -> str:
        art = artifacts.get(key)
        return art["svg_inline"] if art else '<div class="empty">暂无图表数据</div>'

    if preview.get("available"):
        fx = preview["fixture"]
        exp = preview["match_expected"]
        hl = exp["headline"]
        fat = exp["fatigue_adjustment"]
        pm_ctx = preview.get("pre_match_readiness_context")
        prev_rows = []
        for r in preview.get("comparison_table", []):
            ak = r["axis_key"]
            prev_rows.append(
                f"<tr><td><strong>{escape(r['axis_zh'])}</strong><br><span class='muted'>{escape(r['axis_en'])}</span></td>"
                f"<td>{fmt_axis_raw(ak, r['baseline_raw'])} <span class='score-pill'>{r['baseline_score']:.1f}</span></td>"
                f"<td class='highlight-blue'><strong>{fmt_axis_raw(ak, r['expected_raw'])}</strong> <span class='score-pill blue'>{r['expected_score']:.1f}</span></td>"
                f"<td>{fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f})</td></tr>"
            )
        line_pills = ""
        if isinstance(pm_ctx, dict) and pm_ctx.get("available"):
            lr = pm_ctx.get("line_readiness", {})
            pills = [
                f"<span class='score-pill blue'>{ln}: {lr[ln]['weighted_readiness']:.1f}</span>"
                for ln in ("GK", "DEF", "MID", "FWD")
                if ln in lr and lr[ln].get("count", 0) > 0
            ]
            line_pills = f"<p class='note'><strong>赛前四线 ML 就绪度</strong>：{' '.join(pills)}（外场核心均值 <strong>{pm_ctx['core_outfield_readiness']:.1f}</strong>）</p>"
        mult_summary = (
            f"攻×{fat['attack_multiplier']:.2f} / 防×{fat['defense_concede_multiplier']:.2f} / 压迫×{fat['ppda_multiplier']:.2f}"
            + (" (V2.1+引擎2.5)" if fat.get("ml_bridge_applied") else " (V2.1)")
        )
        sc_extra = (
            f"<div class='chart-card' style='margin-top:16px'>{_svg('match_preview_scoreline')}</div>"
            if artifacts.get("match_preview_scoreline")
            else ""
        )
        preview_html = f"""
        <div class="match-banner blue-banner">
          <div><strong>下轮赛前预测</strong>：{escape(fx['competition'])} · {team}（{escape(fx['venue_label'])}）vs <strong>{escape(fx['opponent'])}</strong></div>
          <div>期望 NPxG <strong>{hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f}</strong>（净值 {hl['expected_net_npxg']:+.2f}）｜ 体能乘数 {escape(mult_summary)}</div>
        </div>
        <div class="grid-2">
          <div class="chart-card">{_svg('match_preview_radar')}</div>
          <div class="table-card">
            <h3>赛前期望值 7 维拆解明细</h3>
            <table>
              <thead><tr><th>MECE 维度</th><th>赛季基准 (实值/分)</th><th>本场期望值 (实值/分)</th><th>相对变化</th></tr></thead>
              <tbody>{''.join(prev_rows)}</tbody>
            </table>
            {line_pills}
            <p class="note">对手平滑基准：{exp['opponent_baseline']['opp_smoothed_xg_for']:.2f} xGF / {exp['opponent_baseline']['opp_smoothed_xg_against']:.2f} xGA（{escape(exp['opponent_baseline']['source'])}）。体能依据：{escape('；'.join(fat['reasons']))}。</p>
          </div>
        </div>
        {sc_extra}
        """
    else:
        preview_html = f"<div class='empty'>{escape(preview.get('reason', '暂无下轮赛程'))}</div>"

    if review.get("available"):
        mi = review["match_info"]
        hl = review["headline"]
        bp = review["bayesian_posterior_update"]
        rev_rows = []
        for r in review.get("comparison_table", []):
            ak = r["axis_key"]
            rev_rows.append(
                f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
                f"<td>{fmt_axis_raw(ak, r['expected_raw'])} <span class='score-pill'>{r['expected_score']:.1f}</span></td>"
                f"<td class='highlight-red'><strong>{fmt_axis_raw(ak, r['actual_raw'])}</strong> <span class='score-pill red'>{r['actual_score']:.1f}</span></td>"
                f"<td class='highlight-teal'><strong>{fmt_axis_raw(ak, r['adjusted_raw'])}</strong> <span class='score-pill teal'>{r['adjusted_score']:.1f}</span></td>"
                f"<td>{fmt_axis_delta(ak, r['actual_vs_expected_raw'])}</td>"
                f"<td>{fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])}</td>"
                f"<td class='muted-sm'>{escape(r['attribution'])}</td></tr>"
            )
        pd_extra = (
            f"<div class='chart-card' style='margin-top:16px'>{_svg('match_review_player_delta')}</div>"
            if artifacts.get("match_review_player_delta")
            else ""
        )
        audit_html = ""
        pa = review.get("post_match_physical_audit")
        if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
            rec_h_p = (pa.get("summary") or {}).get("next_match_recovery_hours")
            rec_lbl_p = f"下轮预计(+{float(rec_h_p):.0f}h)" if rec_h_p is not None else "下轮预计"
            audit_html = f"""
            <div class="table-card" style="margin-top:16px">
              <h3>引擎 2.5 单场球员体能与运动机能迁移审计（赛前无泄露 → 终场即时消耗 → 下轮恢复）</h3>
              <div class="table-scroll">
                <table>
                  <thead><tr><th>球员</th><th>角色</th><th>分钟</th><th>等效负荷</th><th>赛前→终场即时体能（消耗）</th><th>{rec_lbl_p}</th><th>当场 y_ath (Kalman)</th><th>象限迁移</th><th>伤退</th></tr></thead>
                  <tbody>{_render_audit_table_rows_html(pa['player_audit_rows'])}</tbody>
                </table>
              </div>
            </div>
            """
        review_html = f"""
        <div class="match-banner red-banner">
          <div><strong>赛后复盘</strong>：{escape(mi['competition'])} · {team}（{escape(mi['venue_label'])}）<strong>{escape(mi['score'])}</strong> {escape(mi['opponent'])}（match_id={mi['match_id']}）</div>
          <div>期望 {hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f} ｜ <strong>实际 {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f}</strong> ｜ <strong>赛后修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}</strong></div>
        </div>
        <div class="grid-2">
          <div class="chart-card">{_svg('match_review_radar')}</div>
          <div class="table-card">
            <h3>赛后三态明细（期望 vs 实际 vs 赛后修正）</h3>
            <div class="table-scroll">
            <table>
              <thead><tr><th>维度</th><th>赛前期望</th><th>本场实际</th><th>赛后修正</th><th>实-期</th><th>修-实</th><th>修正归因</th></tr></thead>
              <tbody>{''.join(rev_rows)}</tbody>
            </table>
            </div>
            <p class="note">关键比分占比 {mi['close_game_ratio']:.1%} ({mi['close_game_mins']}/{mi['total_mins']}m)｜红牌(我/敌) {mi['red_card_mins_for']}m/{mi['red_card_mins_against']}m｜赛季贝叶斯后验更新：NPxG {bp['prior_smoothed_npxg_for']:.3f}→{bp['posterior_smoothed_npxg_for']:.3f} ({bp['delta_npxg_for']:+.3f})，NPxGA {bp['prior_smoothed_npxg_against']:.3f}→{bp['posterior_smoothed_npxg_against']:.3f} ({bp['delta_npxg_against']:+.3f})。</p>
          </div>
        </div>
        {pd_extra}
        {audit_html}
        """
    else:
        review_html = f"<div class='empty'>{escape(review.get('reason', '暂无赛后复盘数据'))}</div>"

    ch_rows = []
    for ch in radars.get("five_channels_radar", {}).get("table_rows", []):
        net_cls = "pos" if ch["net_npxg"] >= 0 else "neg"
        ch_rows.append(
            f"<tr><td><strong>{escape(ch['channel_zh'])}</strong> ({escape(ch['channel_en'])})</td>"
            f"<td>{ch['npxg_for']:.2f}</td><td>{ch['shots_for']}</td><td>{ch['npxg_per_shot_for']:.3f}</td>"
            f"<td>{ch['npxg_against']:.2f}</td><td>{ch['shots_against']}</td>"
            f"<td class='{net_cls}'><strong>{ch['net_npxg']:+.2f}</strong></td></tr>"
        )

    line_blocks = []
    plines = radars.get("player_line_radars", {})
    _ml_unavail_html_map: Dict[str, str] = {}
    _ml_block_h = report.get("engine2_ml_readiness") or {}
    if isinstance(_ml_block_h, dict):
        for _u in (_ml_block_h.get("unavailable_ledger") or []):
            _kn = str(_u.get("player_name") or "").strip().lower()
            if _kn:
                _ret_zh = fmt_expected_return_zh(_u.get("expected_return"))
                _st_zh = fmt_avail_status_zh(_u.get("status"))
                _ml_unavail_html_map[_kn] = f"{_st_zh}（{_ret_zh}）" if _ret_zh else _st_zh
        for _mp in (_ml_block_h.get("players") or []):
            if str(_mp.get("risk_tier") or "") == "UNAVAILABLE_OUT" or not _mp.get("is_available_for_selection", True):
                _kn = str(_mp.get("player_name") or "").strip().lower()
                if _kn and _kn not in _ml_unavail_html_map:
                    _ret_zh = fmt_expected_return_zh(_mp.get("expected_return"))
                    _st_zh = fmt_avail_status_zh(_mp.get("availability_status"))
                    _ml_unavail_html_map[_kn] = f"{_st_zh}（{_ret_zh}）" if _ret_zh else _st_zh

    for line in ("GK", "DEF", "MID", "FWD"):
        lobj = plines.get(line)
        if not lobj:
            continue
        tiers_html = []
        for tname, plist in (("主力核心区 (≥270m)", lobj.get("core_players", [])), ("小样本观察区 (<270m)", lobj.get("small_sample_players", []))):
            if not plist:
                tiers_html.append(f"<h4>{tname} (0人)</h4><p class='muted'>暂无该层级球员</p>")
                continue
            p_rows = []
            for p in plist:
                _kn_p = str(p.get("player_name") or "").strip().lower()
                if _kn_p in _ml_unavail_html_map:
                    inj = f"<span class='badge badge-red'>🏥 {escape(_ml_unavail_html_map[_kn_p])}</span>"
                elif p.get("ml_risk_tier") == "UNAVAILABLE_OUT" or p.get("is_injured_or_unavail"):
                    inj = "<span class='badge badge-red'>🏥 伤停缺阵</span>"
                elif p["current_tm_injury"] != "None":
                    inj = f"<span class='badge badge-red'>{escape(str(p['current_tm_injury']))}</span>"
                else:
                    inj = "健康"
                r_disp = f"{p['rating_avg_15m']:.2f}" if float(p.get("rating_avg_15m") or 0.0) > 0.1 else "—"
                if line == "GK":
                    p_rows.append(
                        f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{p['window_mins']}</td><td>{p['availability_squad_pct']:.1f}%</td>"
                        f"<td>{r_disp}</td><td>{fmt_val(p['consistency_cv'], '{:.4f}')}</td><td>{p['gk_goals_prevented']:+.2f}</td>"
                        f"<td>{p['pass_acc_pct']:.1f}%</td><td>{p['progression_passes_p90']:.2f}</td><td>{fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')}</td>"
                        f"<td>{_fmt_ml_badge_html(p)}</td><td>{inj}</td></tr>"
                    )
                else:
                    phys = f"{p['distance_km_p90']:.1f}km" if p["physical_mode"] == "tracking" and p["distance_km_p90"] is not None else f"{p['high_intensity_events_p90']:.1f}事件"
                    p_rows.append(
                        f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{p['window_mins']}</td><td>{p['availability_squad_pct']:.0f}%</td>"
                        f"<td>{r_disp}</td><td>{fmt_val(p['consistency_cv'], '{:.3f}')}</td><td>{fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')}</td>"
                        f"<td>{p['gs_weighted_xg_p90']:.2f}</td><td>{p['finishing_xgot_minus_xg']:+.2f}</td><td>{p['gs_weighted_xa_p90']:.2f}</td>"
                        f"<td>{p['pass_acc_pct']:.1f}%</td><td>{p['progression_passes_p90']:.2f}</td><td>{p['dribbles_succ_p90']:.2f}/{p['possession_lost_p90']:.1f}</td>"
                        f"<td>{p['def_actions_p90']:.2f}/{p['dribbled_past_p90']:.2f}</td><td>{p['aerials_won_p90']:.2f}</td><td>{phys}</td>"
                        f"<td>{_fmt_ml_badge_html(p)}</td><td>{inj}</td></tr>"
                    )
            thead = (
                "<tr><th>球员</th><th>分钟</th><th>出勤%</th><th>评分</th><th>CV</th><th>拯救</th><th>传球%</th><th>推进</th><th>On-Off</th><th>ML就绪</th><th>伤停状态</th></tr>"
                if line == "GK"
                else "<tr><th>球员</th><th>分钟</th><th>出勤%</th><th>评分</th><th>CV</th><th>On-Off</th><th>xG/90</th><th>射术</th><th>xA/90</th><th>传球%</th><th>推进</th><th>过人/丢球</th><th>防守/被过</th><th>争顶</th><th>体能</th><th>ML就绪</th><th>伤停状态</th></tr>"
            )
            tiers_html.append(f"<h4>{tname} ({len(plist)}人)</h4><div class='table-scroll'><table><thead>{thead}</thead><tbody>{''.join(p_rows)}</tbody></table></div>")

        line_blocks.append(f"""
        <div class="line-section">
          <h3>{escape(lobj['title'])}</h3>
          <div class="grid-2-wide">
            <div class="chart-card">{_svg(f'line_{line.lower()}_radar')}</div>
            <div class="table-card">{''.join(tiers_html)}</div>
          </div>
        </div>
        """)

    wl_rows = []
    for w in e2.get("player_14d_workload_board", []) if isinstance(e2, dict) else []:
        _kn_w = str(w.get("player_name") or "").strip().lower()
        if _kn_w in _ml_unavail_html_map:
            badge_html = f"<span class='badge badge-red'>🏥 伤停缺阵（{escape(_ml_unavail_html_map[_kn_w])}）</span>"
        else:
            cls = "badge-red" if w["load_light"] == "RED_HIGH_RISK" else ("badge-amber" if w["load_light"] == "AMBER_WATCH" else "badge-green")
            badge_html = f"<span class='badge {cls}'>{escape(fmt_load_light_zh(w['load_light']))}</span>"
        wl_rows.append(
            f"<tr><td><strong>{escape(w['player_name'])}</strong></td><td>{escape(fmt_role_zh(w['line']))}</td>"
            f"<td>{w['mins_14d']}</td><td>{w['games_14d']}</td><td>{badge_html}</td></tr>"
        )

    ml2 = report.get("engine2_ml_readiness", {})
    ml_kpi_html = ""
    gate10_triggers: List[str] = []
    if isinstance(ml2, dict) and ml2.get("available") and ml2.get("players"):
        bridge = ml2.get("squad_readiness_bridge", {})
        tiers_c = ml2.get("summary_counts", {}).get("tiers", {})
        gate10_triggers = ml2.get("summary_counts", {}).get("manual_gate_10_triggers", [])
        core_rd = bridge.get("core_outfield_readiness", 0.0) if isinstance(bridge, dict) else 0.0
        ml_kpi_html = (
            f"<div class='kpi'><div class='lbl'>引擎2.5 外场核心就绪 / 红·黄灯</div>"
            f"<div class='val'>{core_rd:.1f} <span class='muted'>(🔴{tiers_c.get('RED_HIGH_RISK', 0)} / 🟡{tiers_c.get('AMBER_WATCH', 0)} / 第10项:{len(gate10_triggers)})</span></div></div>"
        )
        ml_rows = []
        for p in ml2["players"]:
            cls = _tier_badge_cls(p.get("risk_tier"))
            ci = p.get("readiness_ci80", [0, 100])
            drv = escape("；".join(fmt_injury_label_zh(d) for d in p.get("top_drivers", [])[:2]))
            cap_disp = escape(fmt_injury_label_zh(p.get("recommended_minutes_cap", "")))
            ml_rows.append(
                f"<tr><td><strong>{escape(p['player_name'])}</strong></td>"
                f"<td>{escape(p['tactical_role'])} ({p['role_metabolic_weight']:.2f}×)</td>"
                f"<td>{p['age']}</td>"
                f"<td>{p['raw_mins_14d']}m / {p['eq_mins_14d']:.0f}m</td>"
                f"<td>{p['atl_eq']:.0f} / {p['acwr']:.2f}</td>"
                f"<td>{p['physiological_freshness']:.1f}</td>"
                f"<td>{p['athletic_trend_score']:.1f}</td>"
                f"<td><strong>{p['readiness_score']:.1f}</strong> <span class='muted'>[{ci[0]:.0f},{ci[1]:.0f}]</span></td>"
                f"<td><span class='badge {cls}'>{escape(fmt_quadrant_zh(p['quadrant']))}</span></td>"
                f"<td class='muted-sm'>{drv}</td>"
                f"<td class='muted-sm'>{cap_disp}</td></tr>"
            )
        rot = bridge.get("rotation_plan", {}) if isinstance(bridge, dict) else {}
        rot_html = ""
        if isinstance(rot, dict) and rot:
            red_s = escape("、".join(f"{x['player_name']}({x['readiness']:.1f})" for x in rot.get("rest_or_medical_red", [])) or "无")
            q2_s = escape("、".join(f"{x['player_name']}(充沛{x['freshness']:.0f})" for x in rot.get("sub_cap_60m_q2", [])) or "无")
            q4_s = escape("、".join(f"{x['player_name']}(趋势{x['trend_score']:.0f})" for x in rot.get("manual_gate_10_q4", [])) or "无")
            gk_s = escape("、".join(f"{x['player_name']}(14d {x['raw_mins_14d']}m→等效{x['eq_mins_14d']:.0f}m)" for x in rot.get("gk_low_drain_exempt", [])) or "无")
            rot_html = f"""
            <div class="table-card" style="margin-top:16px">
              <h3>5.4 引擎 2.5 确定性轮换与 60 分钟保护预案</h3>
              <table>
                <thead><tr><th>决策层级</th><th>触发名单</th><th>建议动作</th></tr></thead>
                <tbody>
                  <tr><td><span class="badge badge-red">🔴 优先轮休 / 队医红线</span></td><td>{red_s}</td><td class="muted-sm">先过第 10 项队医核查，优先轮休或替补 20–30m</td></tr>
                  <tr><td><span class="badge badge-amber">🟠 60–65m 保护性换人 (Q2)</span></td><td>{q2_s}</td><td class="muted-sm">锁定 60–65 分钟保护性换下，预防肌纤维过载</td></tr>
                  <tr><td><span class="badge badge-amber">🟡 第 10 项线下核查 (Q4)</span></td><td>{q4_s}</td><td class="muted-sm">低负荷却机能下滑，核查隐性轻伤 / 心态 / 角色</td></tr>
                  <tr><td><span class="badge badge-green">🟢 门将低代谢豁免 (0.25×)</span></td><td>{gk_s}</td><td class="muted-sm">门将生理消耗低，无需按外场分钟门槛轮休</td></tr>
                </tbody>
              </table>
            </div>
            """
        ml_readiness_html = f"""
        <div class="grid-2-wide" style="margin-top:18px">
          <div class="chart-card">{_svg('ml_readiness_quadrant')}</div>
          <div class="table-card">
            <h3>引擎 2.5：个体体能就绪度与运动机能衰减 ML 体检表（{escape(str(ml2.get('champion_model', '')))}）</h3>
            <div class="table-scroll">
              <table>
                <thead><tr><th>球员</th><th>角色</th><th>龄</th><th>原/等效14d</th><th>ATL/ACWR</th><th>充沛度</th><th>机能趋势</th><th>ML就绪(80%CI)</th><th>象限</th><th>核心归因</th><th>建议</th></tr></thead>
                <tbody>{''.join(ml_rows)}</tbody>
              </table>
            </div>
            <p class="note">训练语料：{escape(str(ml2.get('train_source', '—')))}（外场 {ml2.get('train_outfield_rows', 0)} / 门将 {ml2.get('train_gk_rows', 0)} 条）。</p>
          </div>
        </div>
        {rot_html}
        """
    else:
        ml_readiness_html = ""

    gate10_trigger_html = (
        f"<p><strong>⚠️ 引擎 2.5 自动触发线下重点复核名单</strong>：{escape(', '.join(gate10_triggers))}</p>"
        if gate10_triggers
        else ""
    )

    css = build_base_html_css(accent_hex="#C8102E")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{team} 现代足球技战术与双引擎量化分析报告</title>
<style>{css}</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{team} 现代足球技战术与双引擎量化分析报告</h1>
    <div class="sub">MECE 雷达图 + 引擎2.5 ML体能 + 明细全景版 ｜ 截至 UTC: {escape(str(e2.get('as_of_utc', meta.get('generated_utc', '—'))))} ｜ 完赛 {t1.get('matches_total', 0)} 场 (含xG {t1.get('matches_with_xg', 0)} 场 / 杯赛填补 {t1.get('imputed_cup_matches', 0)} 场)</div>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">贝叶斯平滑 NPxG / NPxGA</div><div class="val">{t1.get('bayesian_smoothed_npxg_pm', 0):.2f} / {t1.get('bayesian_smoothed_npxga_pm', 0):.2f}</div></div>
    <div class="kpi"><div class="lbl">对手修正超额攻 / 防</div><div class="val">{t1.get('opp_adjusted_attack_excess_pm', 0):+.2f} / {t1.get('opp_adjusted_defense_excess_pm', 0):+.2f}</div></div>
    <div class="kpi"><div class="lbl">11v11 比分加权净 NPxG</div><div class="val">{t1.get('gs_weighted_11v11_npxg_diff', 0):+.2f}</div></div>
    <div class="kpi"><div class="lbl">纯射术 (xGOT-xG) / 门将拯救</div><div class="val">{t1.get('finishing_xgot_minus_xg', 0):+.2f} / {t1.get('gk_goals_prevented_total', 0):+.2f}</div></div>
    <div class="kpi"><div class="lbl">半场倾斜 / 代理 PPDA</div><div class="val">{t1.get('avg_half_pitch_tilt', 0.5):.1%} / {t1.get('avg_proxy_ppda', 0):.2f}</div></div>
    {ml_kpi_html}
  </div>

  <section>
    <h2>1. 球队技战术 7 维雷达 &amp; 横向五通道攻防切片</h2>
    <div class="grid-2">
      <div class="chart-card">{_svg('team_radar')}</div>
      <div class="chart-card">{_svg('five_channels_radar')}</div>
    </div>
    <div class="table-card" style="margin-top:16px">
      <h3>横向五通道攻防明细（MECE 空间切片）</h3>
      <div class="table-scroll">
        <table>
          <thead><tr><th>横向通道</th><th>进攻 NPxG</th><th>进攻射门</th><th>单射质量</th><th>防守失位 NPxG</th><th>被射门</th><th>净 NPxG</th></tr></thead>
          <tbody>{''.join(ch_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section>
    <h2>2. 赛前比赛分析：本场期望值（雷达图 + 明细）</h2>
    {preview_html}
  </section>

  <section>
    <h2>3. 赛后比赛复盘：本场实际值 + 赛后修正值（雷达图 + 明细）</h2>
    {review_html}
  </section>

  <section>
    <h2>4. 四线球员 9 维量化体检（GK / DEF / MID / FWD）</h2>
    {''.join(line_blocks)}
  </section>

  <section>
    <h2>5. 引擎二 &amp; 引擎 2.5：体能疲劳红黄灯与个体 ML 就绪度</h2>
    <div class="grid-2">
      <div class="chart-card">{_svg('fatigue_workload')}</div>
      <div class="table-card">
        <h3>过去 14 天全赛事个人分钟榜（V2.1 基准）</h3>
        <div class="table-scroll">
          <table>
            <thead><tr><th>球员</th><th>位置线</th><th>14天分钟</th><th>场次</th><th>状态灯</th></tr></thead>
            <tbody>{''.join(wl_rows)}</tbody>
          </table>
        </div>
      </div>
    </div>
    {ml_readiness_html}
  </section>

  <section>
    <div class="gate-card">
      <h2>6. 【必附】第 10 项人工一票否决核查清单（严禁入模）</h2>
      <p>{escape(str(report.get('manual_gate_reminder', '')))}</p>
      {gate10_trigger_html}
      <ul>
        <li><strong>更衣室化学反应与逆境情绪</strong>：核查训练分组投入度、队长/核心球员反馈与场上肢体语言。</li>
        <li><strong>合同年 / 转会心态波动</strong>：排查续约博弈期及 Q4 滑坡球员回避身体对抗或决策情绪化风险。</li>
        <li><strong>主帅战术信任度与角色契合</strong>：核对阵型微调后的战术执行意愿。</li>
        <li><strong>隐性伤病与国家队舟车劳顿</strong>：赛前 48 小时核验队医肌肉微伤预警、上场伤退评估与洲际时差恢复。</li>
      </ul>
    </div>
  </section>
</div>
</body>
</html>
"""


def render_match_preview_html(
    team_name: str,
    preview: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    svg_radar: str = "",
    svg_quadrant: str = "",
    svg_scoreline: str = "",
    svg_tempo: str = "",
) -> str:
    """Render finished, human-readable Zero-CDN HTML Pre-Match Dashboard (V3.2 capability-driven)."""
    team = escape(team_name)
    if not preview.get("available"):
        return f"<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>{escape(str(preview.get('reason', '暂无赛程')))}</p></body></html>"

    fx = preview["fixture"]
    exp = preview["match_expected"]
    hl = exp["headline"]
    fat = exp["fatigue_adjustment"]
    opp_b = exp.get("opponent_baseline") or {}
    cue = preview.get("broadcaster_cue_sheet") or {}
    opp_prof = preview.get("opponent_profile") or {}
    tact = preview.get("tactical_matchup") or {}
    sc = preview.get("scoreline_forecast") or {}
    pdos = preview.get("player_dossier") or {}
    e3 = preview.get("engine3_tactical") or {}
    what_ifs = preview.get("what_if_scenarios") or []
    factor_ledger = preview.get("factor_ledger") or []
    pm_ctx = preview.get("pre_match_readiness_context") or {}

    cue_html = ""
    if cue:
        story_lis = "".join(f"<li>{escape(str(s))}</li>" for s in cue.get("three_storylines", []))
        win_lis = "".join(f"<li>{escape(str(w))}</li>" for w in cue.get("watch_windows", []))
        env_banner_html = ""
        if e3.get("available"):
            oc = e3.get("our_coach_profile") or {}
            ac = e3.get("opp_coach_profile") or {}
            tf = e3.get("tactical_field") or {}
            o_env = (e3.get("environment") or {}).get("our_environment") or {}
            a_env = (e3.get("environment") or {}).get("opponent_environment") or {}
            o_form = tf.get("projected_our_formation") or oc.get("primary_formation") or "—"
            a_form = tf.get("projected_opp_formation") or ac.get("primary_formation") or "—"
            if a_form == "unknown":
                a_form = opp_prof.get("primary_formation") or "常规阵型"
            env_banner_html = (
                f"<div class='match-banner blue-banner'>"
                f"<span><strong>主帅博弈：</strong>{escape(str(oc.get('coach_name') or '我方主帅'))}（{escape(str(o_form))}） vs "
                f"{escape(str(ac.get('coach_name') or '对手主帅'))}（{escape(str(a_form))}）· {escape(fmt_clash_code_zh(tf.get('clash_code')))}</span>"
                f"<span><strong>战意态势：</strong>{escape(fmt_environment_posture_zh(o_env.get('strategic_posture')))} vs "
                f"{escape(fmt_environment_posture_zh(a_env.get('strategic_posture')))}</span></div>"
            )
        cue_html = f"""
        <div class="cue-desk">
          <h2>🎙️ 解说台 60 秒播报提要</h2>
          <p class="pitch">{escape(str(cue.get('headline_pitch', '')))}</p>
          {env_banner_html}
          <div class="kpi-grid" style="margin-bottom:14px">
            <div class="kpi"><div class="lbl">比赛基调</div><div class="val" style="font-size:16px">{escape(str(cue.get('match_tone_label', '—')))}</div></div>
            <div class="kpi"><div class="lbl">胜平负概率</div><div class="val" style="font-size:16px">{escape(str(cue.get('win_draw_loss_str', '—')))}</div></div>
            <div class="kpi"><div class="lbl">最可能比分</div><div class="val" style="font-size:16px">{escape(str(cue.get('top_scoreline_summary', '—')))}</div></div>
            <div class="kpi"><div class="lbl">预期非点球机会</div><div class="val" style="font-size:16px">{hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f} ({hl['expected_net_npxg']:+.2f})</div></div>
          </div>
          <div class="grid-2">
            <div class="panel-info"><h3>三大直播看点</h3><ul>{story_lis}</ul></div>
            <div class="card"><h3>关键时间窗与风险提示</h3><ul>{win_lis}</ul><p class="note"><strong>⚠️ 赛前隐患：</strong>{escape(str(cue.get('key_risk_alert', '—')))}</p></div>
          </div>
        </div>
        """

    spot_html = ""
    spotlights = pdos.get("spotlights") or []
    if spotlights:
        cards = []
        for sp in spotlights:
            cards.append(
                f"<div class='spot-card'><div class='tag'>{escape(str(sp['role_tag']))} · {escape(fmt_tactical_role_zh(sp.get('ml_tactical_role'), sp['line']))}</div>"
                f"<div class='name'>{escape(str(sp['player_name']))}</div>"
                f"<div class='hl'>{escape(str(sp['headline']))}</div>"
                f"<div class='dt'>{escape(str(sp['detail']))}</div></div>"
            )
        spot_html = f"<section><h2>焦点球员速览</h2><div class='grid-3'>{''.join(cards)}</div></section>"

    scoreline_html = ""
    if sc.get("outcome_probs"):
        op = sc["outcome_probs"]
        sc_cards = []
        for idx, scp in enumerate(sc.get("scenarios", [])):
            cls = "fast" if idx == 1 else ("risk" if idx == 2 else "")
            ph_lis = "".join(f"<li>{escape(str(ph))}</li>" for ph in scp.get("phases", []))
            sc_cards.append(
                f"<div class='scenario-card {cls}'>"
                f"<div class='muted'>{escape(str(scp['probability_band']))} ｜ 高频比分：{escape(str(scp['likely_scores']))}</div>"
                f"<h3 style='margin-top:4px'>{escape(str(scp['title']))}</h3>"
                f"<p style='font-size:12.5px;margin:4px 0 8px'>{escape(str(scp['summary']))}</p>"
                f"<ul>{ph_lis}</ul>"
                f"<p class='note'><em>{escape(str(scp.get('broadcast_cue', '')))}</em></p></div>"
            )

        # 1.3 15m Tempo SVG + 46'/60'/75' Node Branches
        tempo_block = ""
        mc15 = sc.get("mc_timeline_15m") or ((preview.get("match_simulation") or {}).get("mc_timeline_15m")) or {}
        segs15 = mc15.get("segments_15m") or []
        if segs15:
            ht_p = mc15.get("halftime_state_pct") or {}
            m60_p = mc15.get("minute_60_state_pct") or {}
            oc = (e3.get("our_coach_profile") or {}) if e3.get("available") else {}
            ac = (e3.get("opp_coach_profile") or {}) if e3.get("available") else {}
            o_subs = oc.get("substitution_habits") or {}
            a_subs = ac.get("substitution_habits") or {}
            _xi_names_h = {str(x.get("player_name", "")).strip().lower() for x in (pdos.get("projected_xi") or [])}
            _unav_our_h = {str(x.get("player_name", "")).strip().lower() for x in (pdos.get("unavailable_watch") or [])}
            _unav_opp_h = {str(x.get("player_name", "")).strip().lower() for x in (opp_prof.get("unavailable_players") or [])}
            _o_trust_h = [
                x["player_name"]
                for x in (pdos.get("impact_sub_pool") or [])
                if str(x.get("player_name", "")).strip().lower() not in (_xi_names_h | _unav_our_h)
            ]
            if not _o_trust_h:
                _o_trust_h = [
                    x["player_name"]
                    for x in (o_subs.get("trusted_impact_subs") or [])
                    if str(x.get("player_name", "")).strip().lower() not in (_xi_names_h | _unav_our_h)
                ]
            if not _o_trust_h:
                _o_trust_h = [
                    x["player_name"]
                    for x in (pdos.get("projected_bench") or [])
                    if str(x.get("line", "")) != "GK"
                ]
            _opp_lp_h = (e3.get("opp_projected_lineup") or {}) if e3.get("available") else {}
            _opp_xi_names_h = {str(x.get("player_name", "")).strip().lower() for x in (_opp_lp_h.get("projected_xi") or [])}
            _a_trust_h = [
                x["player_name"]
                for x in (a_subs.get("trusted_impact_subs") or [])
                if str(x.get("player_name", "")).strip().lower() not in (_opp_xi_names_h | _unav_opp_h)
            ]
            if len(_a_trust_h) < 2:
                _seen_ah = {nm.strip().lower() for nm in _a_trust_h}
                for bx in (_opp_lp_h.get("projected_bench") or []):
                    bnm = str(bx.get("player_name", "")).strip()
                    if (
                        bnm
                        and str(bx.get("position_line", "")).upper() != "GK"
                        and str(bx.get("tactical_role", "")).upper() != "GK"
                        and bnm.lower() not in (_seen_ah | _opp_xi_names_h | _unav_opp_h)
                    ):
                        _a_trust_h.append(bnm)
                        _seen_ah.add(bnm.lower())
                        if len(_a_trust_h) >= 3:
                            break
            o_trust = "、".join(_o_trust_h[:3]) or "替补席生力军"
            a_trust = "、".join(_a_trust_h[:3]) or "对手常规替补"
            rplan = (pm_ctx.get("rotation_plan") or {}) if isinstance(pm_ctx, dict) else {}
            rot_q2 = list(rplan.get("rest_or_medical_red", [])) + list(rplan.get("sub_cap_60m_q2", []))
            q2_names_h = [x["player_name"] for x in rot_q2[:3]]
            rot_out_h = [str(x.get("player_name") or "") for x in (pdos.get("rotated_out_healthy_starters") or [])[:3] if x.get("player_name")]
            rot_tail_h = f"（替补席保留有战略轮休主力：{escape('、'.join(rot_out_h))}）" if rot_out_h else ""
            q2_clause_h = f"优先保护换下 {escape('、'.join(q2_names_h))}，" if q2_names_h else "视场上消耗及时对位换人，"
            o_first = o_subs.get("avg_first_tactical_sub_min")
            a_first = a_subs.get("avg_first_tactical_sub_min")
            o_first_txt = f"常态首换均在第 {o_first:.0f} 分钟" if o_first is not None else "视场面在60分钟前后启动首换"
            a_first_txt = f"对手主帅常态首换均在第 {a_first:.0f} 分钟" if a_first is not None else "对手通常在60至70分钟集中调整"
            tempo_chart_card = f"<div class='card'>{svg_tempo}</div>" if svg_tempo else ""
            node_card = f"""
            <div class="card">
              <h3>临场换人与节奏决策节点（46' / 60' / 75'）</h3>
              <ul class="timeline-list">
                <li><strong>46' 半场休整</strong>（领先 {ht_p.get('lead', 0):.0f}% / 平局 {ht_p.get('draw', 0):.0f}% / 落后 {ht_p.get('trail', 0):.0f}%）：若陷入僵局，重点观察双方是否主动切换主攻走廊（{escape(str(oc.get('coach_name') or '我方主帅'))}历史中场走廊调整均幅 {(oc.get('style_vector') or {}).get('mean_h1_to_h2_zone_shift', 0):.1f}%）。</li>
                <li class="ev-goal"><strong>60' 首换拐点</strong>（领先 {m60_p.get('lead', 0):.0f}% / 平局 {m60_p.get('draw', 0):.0f}% / 落后 {m60_p.get('trail', 0):.0f}%）：我方{escape(o_first_txt)}，{q2_clause_h}头号后手 <strong>{escape(o_trust)}</strong>{rot_tail_h}；{escape(a_first_txt)}（重点盯防 {escape(a_trust)}）。</li>
                <li class="ev-warn"><strong>75' 决胜窗口</strong>（末段15分钟预期进球 {segs15[-1]['expected_goals_for']:.2f} vs {segs15[-1]['expected_goals_against']:.2f}）：边路与防线体能下降将显著放大定位球与反击绝杀空间。</li>
              </ul>
            </div>
            """
            tempo_block = (
                f"<div class='grid-2' style='margin-top:14px'>{tempo_chart_card}{node_card}</div>"
                if tempo_chart_card
                else f"<div style='margin-top:14px'>{node_card}</div>"
            )

        # 1.4 What-If Table
        what_if_block = ""
        if what_ifs:
            top0 = sc["top_scorelines"][0]["score"] if sc.get("top_scorelines") else "—"
            wi_rows = [
                f"<tr><td><strong>当前基准预期</strong></td><td>{hl['expected_npxg_for']:.2f}</td><td>{hl['expected_npxg_against']:.2f}</td>"
                f"<td><strong>{op['win_pct']:.1f}%</strong> <span class='muted'>(基准)</span></td><td>{op['draw_pct']:.1f}%</td><td>{op['loss_pct']:.1f}%</td><td><strong>{escape(str(top0))}</strong></td></tr>"
            ]
            for wi in what_ifs:
                tzh = fmt_what_if_title_zh(wi.get("scenario_code"), wi.get("meta"))
                dw = float(wi.get("delta_win_pct", 0.0))
                dcls = "pos" if dw > 0 else ("neg" if dw < 0 else "")
                wi_rows.append(
                    f"<tr><td>{escape(tzh)}</td>"
                    f"<td>{wi['expected_npxg_for']:.2f} <span class='muted'>({wi['delta_npxg_for']:+.2f})</span></td>"
                    f"<td>{wi['expected_npxg_against']:.2f} <span class='muted'>({wi['delta_npxg_against']:+.2f})</span></td>"
                    f"<td><strong>{wi['win_pct']:.1f}%</strong> <span class='{dcls}'>({dw:+.1f}%)</span></td>"
                    f"<td>{wi['draw_pct']:.1f}%</td><td>{wi['loss_pct']:.1f}%</td><td><strong>{escape(str(wi['top_scoreline']))}</strong></td></tr>"
                )
            what_if_block = f"""
            <div class="card table-scroll" style="margin-top:14px">
              <h3>赛前战术与轮换情景推演（What-If 对比）</h3>
              <table>
                <thead><tr><th>推演情景</th><th>预期进攻</th><th>预期失球</th><th>胜率（较基准）</th><th>平局</th><th>负率</th><th>头号比分</th></tr></thead>
                <tbody>{''.join(wi_rows)}</tbody>
              </table>
            </div>
            """

        scoreline_html = f"""
        <section>
          <h2>1. 赛况推理、比分概率分布与比赛剧本</h2>
          <div class="card" style="margin-bottom:14px">{svg_scoreline or '<div class="empty">暂无比分概率图</div>'}</div>
          <div class="grid-3">{''.join(sc_cards)}</div>
          {tempo_block}
          {what_if_block}
        </section>
        """

    tactical_html = ""
    if tact:
        ax_rows = []
        for ax_r in tact.get("axes_matrix", []):
            ax_rows.append(
                f"<tr><td><strong>{escape(str(ax_r['dimension']))}</strong></td>"
                f"<td class='wrap-cell'>{escape(str(ax_r['our_side']))}</td>"
                f"<td class='wrap-cell'>{escape(str(ax_r['opp_side']))}</td>"
                f"<td class='wrap-cell'>{escape(str(ax_r['verdict']))}</td></tr>"
            )
        our_k_lis = "".join(f"<li>{escape(str(k))}</li>" for k in tact.get("our_tactical_keys", []))
        opp_k_lis = "".join(f"<li>{escape(str(k))}</li>" for k in tact.get("opponent_threat_keys", []))
        battle_lis = "".join(f"<li><strong>{escape(str(b['matchup']))}</strong>：{escape(str(b['focus']))}</li>" for b in tact.get("key_1v1_battles", []))

        opp_kp_html = ""
        opp_kp = opp_prof.get("key_players") or {}
        if opp_kp.get("available"):
            ok_rows = []
            seen_ok = set()
            for grp_code, plist in (
                ("ATT", opp_kp.get("top_attackers", [])[:3]),
                ("CRE", opp_kp.get("top_creators", [])[:2]),
                ("DEF", opp_kp.get("defensive_anchors", [])[:2]),
            ):
                for idx_p, op_p in enumerate(plist):
                    if op_p["player_id"] in seen_ok:
                        continue
                    seen_ok.add(op_p["player_id"])
                    if grp_code == "ATT":
                        if idx_p == 0 and (int(op_p.get("goals", 0)) >= 1 or float(op_p.get("xg_p90", 0.0)) >= 0.15):
                            cat_lbl = "头号射手"
                        elif int(op_p.get("goals", 0)) == 0 and float(op_p.get("xg_p90", 0.0)) < 0.15 and (float(op_p.get("xa_p90", 0.0)) >= 0.12 or float(op_p.get("chances_created_p90", 0.0)) >= 1.5):
                            cat_lbl = "组织发动点"
                        elif idx_p == 0:
                            cat_lbl = "锋线主攻点"
                        else:
                            cat_lbl = "锋线进攻点"
                    elif grp_code == "CRE":
                        cat_lbl = "组织发动点"
                    else:
                        cat_lbl = "防线中枢"
                    un_badge = " <span class='badge badge-red'>🏥伤停</span>" if op_p.get("is_unavailable") else ""
                    ok_rows.append(
                        f"<tr><td>{cat_lbl}</td><td><strong>{escape(str(op_p['player_name']))}</strong>{un_badge}</td>"
                        f"<td>{escape(fmt_tactical_role_zh(op_p.get('tactical_role'), op_p.get('line')))}</td>"
                        f"<td>{op_p['mins']}m</td><td>{op_p['avg_rating']:.2f}</td><td>{op_p['goals']}球{op_p['assists']}助</td>"
                        f"<td>{op_p['xg_p90']:.2f}</td><td>{op_p['xa_p90']:.2f}</td><td>{op_p['def_actions_p90']:.1f}</td></tr>"
                    )
            if opp_kp.get("goalkeeper"):
                ogk = opp_kp["goalkeeper"]
                un_badge = " <span class='badge badge-red'>🏥伤停</span>" if ogk.get("is_unavailable") else ""
                ok_rows.append(
                    f"<tr><td>主力门将</td><td><strong>{escape(str(ogk['player_name']))}</strong>{un_badge}</td>"
                    f"<td>门将</td><td>{ogk['mins']}m</td><td>{ogk['avg_rating']:.2f}</td>"
                    f"<td>{ogk['saves']}扑 / 救{ogk['goals_prevented']:+.2f}</td><td>—</td><td>—</td><td>—</td></tr>"
                )
            opp_kp_html = f"""
            <div class="card table-scroll" style="margin-top:14px">
              <h3>{escape(str(fx['opponent']))} 关键球员档案（常用阵型 {escape(str(opp_prof.get('primary_formation') or '—'))}）</h3>
              <table>
                <thead><tr><th>定位</th><th>球员</th><th>位置</th><th>近场出场</th><th>评分</th><th>进/助</th><th>场均xG</th><th>场均xA</th><th>场均防守</th></tr></thead>
                <tbody>{''.join(ok_rows)}</tbody>
              </table>
            </div>
            """

        # 2.6 + 2.7 Coach Analytics, Role Deployments, Cross-Matchup & Environment Cards
        coach_env_html = ""
        if e3.get("available"):
            oc = e3.get("our_coach_profile") or {}
            ac = e3.get("opp_coach_profile") or {}
            tf = e3.get("tactical_field") or {}
            env = e3.get("environment") or {}

            def _fmt_coach_cells_html(cp: Dict[str, Any]) -> Dict[str, str]:
                if not cp.get("available"):
                    return {k: "<span class='muted'>样本暂缺</span>" for k in ("name", "form", "style", "zones", "subs", "trusted")}
                cname = str(cp.get("coach_name") or "—")
                sn = int(cp.get("sample_matches", 0))
                pf = str(cp.get("primary_formation") or "—")
                sf = cp.get("secondary_formation")
                form_s = f"{pf} / 备选 {sf}" if sf else f"{pf}（高度固定）"
                style_s = " · ".join(fmt_style_code_zh(s) for s in cp.get("style_codes", [])[:3]) or "攻守均衡"
                az = (cp.get("style_vector") or {}).get("attacking_zones_pct") or {}
                zones_s = f"{az.get('left', 33):.0f}% / {az.get('center', 34):.0f}% / {az.get('right', 33):.0f}%"
                sh = cp.get("substitution_habits") or {}
                fmin = sh.get("avg_first_tactical_sub_min")
                subs_s = f"第 {fmin:.0f} 分钟" if fmin is not None else "样本不足"
                trust_s = "、".join(
                    f"{x['player_name']}({x['sub_appearances']}次)"
                    for x in (sh.get("trusted_impact_subs") or [])[:3]
                ) or "—"
                return {
                    "name": escape(f"{cname}（近 {sn} 场）"),
                    "form": escape(form_s),
                    "style": escape(style_s),
                    "zones": escape(zones_s),
                    "subs": escape(subs_s),
                    "trusted": escape(trust_s),
                }

            oc_h = _fmt_coach_cells_html(oc)
            ac_h = _fmt_coach_cells_html(ac)
            coach_rows_h = [
                f"<tr><td><strong>主帅与执教样本</strong></td><td>{oc_h['name']}</td><td>{ac_h['name']}</td></tr>",
                f"<tr><td><strong>主打阵型 / 备选</strong></td><td>{oc_h['form']}</td><td>{ac_h['form']}</td></tr>",
                f"<tr><td><strong>球风特征</strong></td><td>{oc_h['style']}</td><td>{ac_h['style']}</td></tr>",
                f"<tr><td><strong>进攻走廊（左/中/右）</strong></td><td>{oc_h['zones']}</td><td>{ac_h['zones']}</td></tr>",
                f"<tr><td><strong>换人习惯（首换均分）</strong></td><td>{oc_h['subs']}</td><td>{ac_h['subs']}</td></tr>",
                f"<tr><td><strong>头号信任替补</strong></td><td>{oc_h['trusted']}</td><td>{ac_h['trusted']}</td></tr>",
            ]
            our_roles_lis = "".join(
                f"<li><strong>{escape(str(rd['player_name']))}</strong>{' <span class=\"badge badge-red\">🏥本场伤停</span>' if rd.get('is_available') is False else ''}：{escape(fmt_adaptation_role_zh(rd['adaptation_code']))}（近 {rd['starts_in_role']}/{rd['total_starts']} 场首发）</li>"
                for rd in (oc.get("role_deployments") or [])[:4]
            )
            opp_roles_lis = "".join(
                f"<li><strong>{escape(str(rd['player_name']))}</strong>{' <span class=\"badge badge-red\">🏥伤停</span>' if rd.get('is_available') is False else ''}：{escape(fmt_adaptation_role_zh(rd['adaptation_code']))}（近 {rd['starts_in_role']}/{rd['total_starts']} 场首发）</li>"
                for rd in (ac.get("role_deployments") or [])[:3]
            )

            def _env_li_html(label: str, se: Dict[str, Any]) -> str:
                if not se or not se.get("available"):
                    return f"<li><strong>{escape(label)}</strong>：暂缺积分榜与赛程前瞻记录。</li>"
                parts = [f"态势判断「<strong>{escape(fmt_environment_posture_zh(se.get('strategic_posture')))}</strong>」（轮换倾向 {float(se.get('rotation_propensity', 0))*100:.0f}%）"]
                cs = se.get("current_stakes_detail") or {}
                ds = se.get("domestic_stakes_detail") or {}
                c_rank = cs.get("rank_idx") or cs.get("rank")
                c_pts = cs.get("pts") if cs.get("pts") is not None else cs.get("points", 0)
                d_rank = ds.get("rank_idx") or ds.get("rank")
                d_pts = ds.get("pts") if ds.get("pts") is not None else ds.get("points", 0)
                if c_rank:
                    c_name = cs.get("competition_name") or "本赛事"
                    parts.append(f"{escape(str(c_name))}第 <strong>{c_rank}</strong>（{c_pts}分，{escape(fmt_stakes_zh(se.get('current_stakes_code')))}）")
                if d_rank and ds.get("competition_id") != cs.get("competition_id"):
                    d_name = ds.get("competition_name") or "国内联赛"
                    parts.append(f"{escape(str(d_name))}第 <strong>{d_rank}</strong>（{d_pts}分，{escape(fmt_stakes_zh(se.get('domestic_stakes_code')))}）")
                nf = se.get("next_fixture_7d")
                if nf:
                    vn = "主场" if nf.get("is_home") else "客场"
                    parts.append(f"赛后 {nf['hours_after_target']:.0f}h {vn}战 <strong>{escape(str(nf['opponent_name']))}</strong>（{escape(fmt_sandwich_zh(se.get('sandwich_code')))}）")
                return f"<li><strong>{escape(label)}</strong>：{'；'.join(parts)}。</li>"

            env_card_html = ""
            if env.get("available"):
                env_card_html = f"""
                <div class="panel-info">
                  <h3>赛事环境、积分形势与多线赛程研判</h3>
                  <ul>
                    {_env_li_html(team_name, env.get('our_environment') or {})}
                    {_env_li_html(str(fx['opponent']), env.get('opponent_environment') or {})}
                  </ul>
                  {f"<h4>我方主帅专项角色部署（让谁干什么）</h4><ul>{our_roles_lis}</ul>" if our_roles_lis else ""}
                  {f"<h4>对手主帅专项角色部署</h4><ul>{opp_roles_lis}</ul>" if opp_roles_lis else ""}
                </div>
                """

            coach_env_html = f"""
            <div class="grid-2" style="margin-top:14px">
              <div class="card table-scroll">
                <h3>双方主帅画像与换人习惯对照（{escape(fmt_clash_code_zh(tf.get('clash_code')))}）</h3>
                <table>
                  <thead><tr><th>维度</th><th>我方主帅</th><th>对手主帅</th></tr></thead>
                  <tbody>{''.join(coach_rows_h)}</tbody>
                </table>
              </div>
              {env_card_html}
            </div>
            """

        opp_un_h = opp_prof.get("unavailable_players") or []
        opp_un_p = ""
        if opp_un_h:
            opp_un_s = "、".join(
                f"{u['player_name']}" + (f"（{fmt_expected_return_zh(u['expected_return'])}）" if u.get("expected_return") else "")
                for u in opp_un_h[:8]
            ) + (f"等{len(opp_un_h)}人" if len(opp_un_h) > 8 else "")
            opp_un_p = f"<p class='note' style='margin-bottom:10px'><strong>🏥 对手公开缺阵名单（共 {len(opp_un_h)} 人）</strong>：{escape(opp_un_s)}</p>"

        tactical_html = f"""
        <section>
          <h2>2. 双方双向战术分析（{escape(str(tact.get('our_formation', '—')))} vs {escape(str(tact.get('opp_formation', '—')))}）</h2>
          <p class="note" style="margin-bottom:8px">{escape(str(opp_prof.get('data_tier_label', '—')))} ｜ 对手球风：{escape(' · '.join(opp_prof.get('style_tags') or []))}</p>
          {opp_un_p}
          <div class="card table-scroll" style="margin-bottom:14px">
            <table>
              <thead><tr><th>博弈维度</th><th>我方底牌与预期</th><th>对手打法与底牌</th><th>双向研判</th></tr></thead>
              <tbody>{''.join(ax_rows)}</tbody>
            </table>
          </div>
          <div class="grid-2">
            <div class="panel-pos"><h3>✅ 我方破局钥匙</h3><ul>{our_k_lis}</ul><h4>🔑 关键 1v1 对位</h4><ul>{battle_lis}</ul></div>
            <div class="panel-neg"><h3>⚠️ 必须盯防的对手威胁</h3><ul>{opp_k_lis}</ul></div>
          </div>
          {coach_env_html}
          {opp_kp_html}
        </section>
        """

    rows_html = []
    for r in preview.get("comparison_table", []):
        ak = r["axis_key"]
        rows_html.append(
            f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
            f"<td>{fmt_axis_raw(ak, r['baseline_raw'])}（{r['baseline_score']:.0f}分）</td>"
            f"<td><strong>{fmt_axis_raw(ak, r['expected_raw'])}</strong>（{r['expected_score']:.0f}分）</td>"
            f"<td>{fmt_axis_delta(ak, r['delta_raw'])}（{r['delta_score']:+.1f}分）</td></tr>"
        )

    factor_ledger_html = ""
    if factor_ledger:
        fl_rows = []
        for fc in factor_ledger:
            fzh = fmt_factor_contribution_zh(fc)
            fl_rows.append(
                f"<tr><td><span class='badge badge-blue'>{escape(fzh['domain_zh'])}</span></td>"
                f"<td>{escape(fzh['label_zh'])}</td><td>{escape(fzh['target_zh'])}</td>"
                f"<td><strong>{escape(fzh['impact_zh'])}</strong></td></tr>"
            )
        factor_ledger_html = f"""
        <div class="card table-scroll" style="margin-top:14px">
          <h3>本场预期核心修正因素拆解</h3>
          <table>
            <thead><tr><th>影响维度</th><th>具体因素</th><th>作用方向</th><th>修正幅度</th></tr></thead>
            <tbody>{''.join(fl_rows)}</tbody>
          </table>
        </div>
        """

    dossier_html = ""
    if pdos.get("available"):
        bc = pdos.get("budget_conservation") or {}
        bc_html = (
            f"（预计出场总时长 <strong>{bc.get('total_expected_mins', 990)}m</strong> / 预计换人 <strong>{bc.get('active_sub_count', 0)}</strong> 次 / "
            f"全员个人预期非点球 xG 总和 <strong>{bc.get('sum_exp_xg', 0):.2f}</strong> 对齐球队期望 <strong>{bc.get('target_team_npxg_for', 0):.2f}</strong>）"
            if bc
            else ""
        )
        xi_rows = []
        for p in pdos.get("projected_xi", []):
            gk_s = (
                f"面对射正 {p['exp_xgot_faced']:.2f} / 本场预计救{p['exp_goals_prevented']:+.2f}（900m累计{p['gk_goals_prevented']:+.2f}）"
                if p["line"] == "GK"
                else "—"
            )
            eb_xg90 = float(p.get("eb_npxg_p90", p.get("gs_weighted_xg_p90", 0.0)))
            eb_xa90 = float(p.get("eb_xa_p90", p.get("gs_weighted_xa_p90", 0.0)))
            xg_s = "—" if p["line"] == "GK" else f"{eb_xg90:.2f} → <strong>{p['exp_xg']:.2f}</strong>"
            xa_s = "—" if p["line"] == "GK" else f"{eb_xa90:.2f} → <strong>{p['exp_xa']:.2f}</strong>"
            def_s = "—" if p["line"] == "GK" else f"{p['def_actions_p90']:.1f} → <strong>{p['exp_def_actions']:.1f}</strong>"
            r_cur = f"{p['rating_avg_15m']:.2f}" if float(p.get("rating_avg_15m") or 0.0) > 0.1 else "—"
            xi_rows.append(
                f"<tr><td>{escape(fmt_tactical_role_zh(p.get('ml_tactical_role'), p['line']))}</td><td><strong>{escape(str(p['player_name']))}</strong></td>"
                f"<td>{escape(str(p['projected_role_status']))}（{p['expected_mins']}m）</td>"
                f"<td>{r_cur} → <strong>{escape(fmt_val(p['exp_rating']))}</strong></td>"
                f"<td>{xg_s}</td><td>{xa_s}</td><td>{p['finishing_xgot_minus_xg']:+.2f}</td>"
                f"<td>{p['progression_passes_p90']:.1f}</td><td>{def_s}</td><td>{gk_s}</td>"
                f"<td>{_fmt_ml_badge_html(p, human=True)}</td><td class='muted-sm'>{escape(str(p['projection_note']))}</td></tr>"
            )
        bench_rows = []
        for p in pdos.get("projected_bench", []):
            if p.get("is_strategic_rotated_starter"):
                st_badge_h = "<span class='badge badge-amber'>🛡️ 战略轮休主力</span>"
            elif int(p.get("expected_mins", 0)) > 0:
                st_badge_h = "<span class='badge badge-blue'>替补后手</span>"
            else:
                st_badge_h = "<span class='badge'>替补待命</span>"
            r_b = f"{p['rating_avg_15m']:.2f}" if float(p.get("rating_avg_15m") or 0.0) > 0.1 else "—"
            eb_xg90 = float(p.get("eb_npxg_p90", p.get("gs_weighted_xg_p90", 0.0)))
            eb_xa90 = float(p.get("eb_xa_p90", p.get("gs_weighted_xa_p90", 0.0)))
            bench_rows.append(
                f"<tr><td>{st_badge_h}</td><td><strong>{escape(str(p['player_name']))}</strong></td>"
                f"<td>{escape(fmt_tactical_role_zh(p.get('ml_tactical_role'), p['line']))}</td><td>{p['window_mins']}m</td><td>{r_b}</td>"
                f"<td>{eb_xg90:.2f} / {eb_xa90:.2f}</td>"
                f"<td><strong>{p['exp_goal_involvement']:.2f}</strong>（{p['expected_mins']}m）</td>"
                f"<td>{_fmt_ml_badge_html(p, human=True)}</td><td class='muted-sm'>{escape(str(p['projection_note']))}</td></tr>"
            )
        for p in pdos.get("unavailable_watch", []):
            r_15 = float(p.get("rating_avg_15m") or 0.0)
            r_str = f"{r_15:.2f}" if r_15 > 0.1 else "—"
            xg_v = float(p.get("gs_weighted_xg_p90") or 0.0)
            xa_v = float(p.get("gs_weighted_xa_p90") or 0.0)
            xga_str = f"{xg_v:.2f} / {xa_v:.2f}" if (int(p.get("window_mins") or 0) > 0) else "—"
            bench_rows.append(
                f"<tr><td><span class='badge badge-red'>伤停缺阵</span></td><td><strong>{escape(str(p['player_name']))}</strong></td>"
                f"<td>{escape(fmt_tactical_role_zh(p.get('ml_tactical_role'), p.get('line', '—')))}</td><td>{int(p.get('window_mins') or 0)}m</td><td>{r_str}</td>"
                f"<td>{xga_str}</td><td>缺阵</td>"
                f"<td>{_fmt_ml_badge_html(p, human=True)}</td><td class='muted-sm'>{escape(fmt_injury_label_zh(p.get('injury_status_label', '伤停缺阵')))}</td></tr>"
            )
        missing_st = pdos.get("missing_first_choice_starters") or []
        pi_note = ""
        if missing_st:
            ms_items = "；".join(
                f"<strong>[{escape(str(m['slot_code']))}] {escape(str(m['missing_player_name']))}</strong> 缺阵 → {escape(str(m['replacement_player_name']))} 顶替（{m['estimated_impact_pct']:+.1f}%）"
                for m in missing_st
            )
            pi_note += f"<p class='note' style='margin-top:8px'><strong>主力伤缺与对位顶替评估</strong>：{ms_items}</p>"
        rot_st = pdos.get("rotated_out_healthy_starters") or []
        if rot_st:
            rs_items = "；".join(
                f"<strong>[{escape(str(r.get('slot_code', '—')))}] {escape(str(r['player_name']))}</strong>（{escape(fmt_rotation_reasons_zh(r.get('reason_codes')))}，由 {escape(str(r.get('replacement_name') or r.get('replaced_by') or '轮换球员'))} 首发）"
                for r in rot_st
            )
            pi_note += f"<p class='note' style='margin-top:6px'><strong>多线夹心赛战略轮休主力</strong>：{rs_items}</p>"
        bench_block = (
            f"<div class='card table-scroll' style='margin-top:14px'><h3>关键替补后手、战略轮休主力与官方伤停名单</h3>{pi_note}"
            f"<table><thead><tr><th>状态</th><th>球员</th><th>位置</th><th>近期出场</th><th>评分</th><th>EB场均npxG/xA</th><th>预期参与进球</th><th>体能状态</th><th>备注</th></tr></thead>"
            f"<tbody>{''.join(bench_rows)}</tbody></table></div>"
            if bench_rows
            else ""
        )
        dossier_html = f"""
        <section>
          <h2>4. 详细球员技术数据与本场个人预期（预计阵型 {escape(str(pdos.get('projected_formation', '—')))}）</h2>
          <p class="note" style="margin-bottom:10px">{escape(str(pdos.get('projection_disclaimer', '')))}{bc_html}</p>
          <div class="card table-scroll">
            <h3>预计首发 11 人技术底牌与本场预期</h3>
            <table>
              <thead><tr><th>位置</th><th>球员</th><th>预计出场</th><th>评分→预期</th><th>EB场均npxG→预期</th><th>EB场均xA→预期</th><th>射术转化</th><th>场均推进</th><th>防守→预期</th><th>门将预期</th><th>体能状态</th><th>角色看点</th></tr></thead>
              <tbody>{''.join(xi_rows)}</tbody>
            </table>
          </div>
          {bench_block}
        </section>
        """

    ml_section = ""
    triggers: List[str] = []
    if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
        triggers = engine2_ml.get("summary_counts", {}).get("manual_gate_10_triggers", [])
        avail_ml_h = [p for p in engine2_ml["players"] if p.get("is_available_for_selection", True) and p.get("risk_tier") != "UNAVAILABLE_OUT"]
        unavail_led_h = list(engine2_ml.get("unavailable_ledger") or [])
        mrows = []
        for p in avail_ml_h[:18]:
            cls = _tier_badge_cls(p.get("risk_tier"))
            mrows.append(
                f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{escape(fmt_role_zh(p['tactical_role']))}</td>"
                f"<td>{p['raw_mins_14d']}分钟</td><td>{p['physiological_freshness']:.1f}</td>"
                f"<td>{p['athletic_trend_score']:.1f}</td><td><strong>{p['readiness_score']:.1f}</strong></td>"
                f"<td><span class='badge {cls}'>{escape(fmt_quadrant_zh(p['quadrant']))}</span></td>"
                f"<td class='muted-sm'>{escape(fmt_cap_zh(p['recommended_minutes_cap']))}</td></tr>"
            )
        unavail_pool_html = ""
        if unavail_led_h:
            u_items = "；".join(
                f"<strong>{escape(str(u['player_name']))}</strong>（{escape(fmt_avail_status_zh(u.get('status', 'UNAVAILABLE_INJURED')))}"
                + (f"，预计复出: {escape(fmt_expected_return_zh(u['expected_return']))}" if u.get("expected_return") else "")
                + "）"
                for u in unavail_led_h
            )
            unavail_pool_html = (
                f"<div class='panel-neg' style='margin-top:12px'>"
                f"<strong>🏥 官方伤停/缺阵池（已从健康体能均值与首发候选池硬性剥离，共 {len(unavail_led_h)} 人）</strong>：{u_items}"
                f"</div>"
            )
        ml_section = f"""
        <section>
          <h2>5. 赛前球员体能状态与轮换预案</h2>
          <div class="grid-2">
            <div class="card">{svg_quadrant or '<div class="muted">暂无体能状态分布图</div>'}</div>
            <div class="card table-scroll">
              <table>
                <thead><tr><th>球员</th><th>位置</th><th>近14天</th><th>体能储备</th><th>竞技活跃</th><th>综合分</th><th>状态</th><th>轮换建议</th></tr></thead>
                <tbody>{''.join(mrows)}</tbody>
              </table>
            </div>
          </div>
          {unavail_pool_html}
        </section>
        """

    env_gate10_lis = "".join(
        f"<li><strong>赛程战略核实</strong>：{escape(fmt_gate10_prompt_zh(code))}</li>"
        for code in ((e3.get("environment") or {}).get("gate10_prompts") or [])
    )
    env_gate10_ul = f"<ul>{env_gate10_lis}</ul>" if env_gate10_lis else ""
    trig_p = f"<p><strong>⚠️ 重点核实名单</strong>：{escape('、'.join(triggers))}</p>" if triggers else ""
    clean_fat_reasons = [r for r in fat.get("reasons", []) if "门将低代谢" not in r and "引擎2.5" not in r]
    fat_note = f"赛程体能影响：{escape('；'.join(clean_fat_reasons))}。" if clean_fat_reasons else ""
    css = build_base_html_css(accent_hex="#2563EB", header_gradient="linear-gradient(135deg,#0F172A,#1E3A8A)")
    replay_info = preview.get("causal_replay") or {}
    replay_html_tag = (
        f" ｜ 🕰️ 历史赛前严格还原（截断于 {escape(fmt_kickoff_zh(replay_info.get('cutoff_utc')))} 前）"
        if replay_info.get("enabled")
        else ""
    )
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{team} vs {escape(fx['opponent'])} 赛前深度前瞻</title>
<style>{css}</style></head><body><div class="container">
<header>
  <h1>{team}（{escape(fx['venue_label'])}）vs {escape(fx['opponent'])} — 赛前深度前瞻</h1>
  <div class="sub">{escape(fx['competition'])} ｜ 开球时间：{escape(fmt_kickoff_zh(fx.get('kickoff_utc')))} ｜ 预期非点球机会 <strong>{hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f}</strong>（净值 {hl['expected_net_npxg']:+.2f}）{replay_html_tag}</div>
</header>
{cue_html}
{spot_html}
{scoreline_html}
{tactical_html}
<section>
  <h2>3. 本场预期态势 vs 赛季常态（七维能力雷达）</h2>
  <div class="grid-2">
    <div class="card">{svg_radar}</div>
    <div class="card table-scroll">
      <table><thead><tr><th>技战术维度</th><th>赛季常态</th><th>本场预期</th><th>较常态变化</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>
      <p class="note">对手联赛攻防基准：场均进攻 {opp_b.get('opp_smoothed_xg_for', 0):.2f} / 失防 {opp_b.get('opp_smoothed_xg_against', 0):.2f}。{fat_note}</p>
    </div>
  </div>
  {factor_ledger_html}
</section>
{dossier_html}
{ml_section}
<div class="gate-card">
  <h2>6. 赛前人工核查备忘（第 10 项人工一票否决核查清单）</h2>
  {trig_p}
  {env_gate10_ul}
  <p class="note">赛前 48 小时请结合队医报告与更衣室动态，复核隐性轻伤、心态波动及训练投入度。</p>
</div>
</div></body></html>"""


def render_match_review_html(
    team_name: str,
    review: Dict[str, Any],
    svg_radar: str = "",
    svg_player_delta: str = "",
    svg_physical_shift: str = "",
) -> str:
    """Render finished, human-readable Zero-CDN HTML Post-Match Review Dashboard (with physical shift & coach drift)."""
    team = escape(team_name)
    if not review.get("available"):
        return f"<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>{escape(str(review.get('reason', '暂无复盘数据')))}</p></body></html>"

    mi = review["match_info"]
    hl = review["headline"]
    bp = review["bayesian_posterior_update"]
    vb = review.get("verdict_banner") or {}
    diff = review.get("pre_vs_post_diff") or {}
    pe = review.get("player_evaluation") or {}
    tr = review.get("tactical_review") or {}
    phf = review.get("player_highlights_and_flaws") or {}
    insights = review.get("key_insights") or []
    updates = review.get("key_data_updates") or {}
    drift = review.get("tactical_drift") or {}

    desk_html = ""
    if vb or insights:
        tone_cls = f"badge-{escape(str(vb.get('authenticity_tone', 'blue')))}"
        ins_cards = "".join(
            f"<div class='insight-card'><div class='cat'>{escape(str(i['category']))}</div>"
            f"<div class='ttl'>{escape(str(i['title']))}</div><p>{escape(str(i['detail']))}</p></div>"
            for i in insights
        )
        t_hi_lis = "".join(f"<li><strong>{escape(str(h['tag']))}</strong>：{escape(str(h['title']))} <span class='muted'>（{escape(str(h['evidence']).rstrip('。'))}）</span></li>" for h in tr.get("tactical_highlights", []))
        t_fl_lis = "".join(f"<li><strong>{escape(str(f['tag']))}</strong>：{escape(str(f['title']))} <span class='muted'>（{escape(str(f['evidence']).rstrip('。'))}）</span></li>" for f in tr.get("tactical_flaws", []))
        p_hi_lis = "".join(f"<li>{escape(str(h['badge']))} <strong>{escape(str(h['player_name']))}</strong>（{escape(fmt_tactical_role_zh(h.get('tactical_role'), h['line']))}）：{escape(str(h['stat_line']))}<br><span class='muted'>归因：{escape(str(h['commentary']))}</span></li>" for h in phf.get("highlights", []))
        p_fl_lis = "".join(f"<li>{escape(str(f['badge']))} <strong>{escape(str(f['player_name']))}</strong>（{escape(fmt_tactical_role_zh(f.get('tactical_role'), f['line']))}）：{escape(str(f['stat_line']))}<br><span class='muted'>归因：{escape(str(f['commentary']))}</span></li>" for f in phf.get("flaws", []))
        opp_sp = phf.get("opponent_spotlight") or {}
        opp_sp_html = ""
        if opp_sp.get("available") and opp_sp.get("top_performers"):
            o_str = "；".join(f"{x['player_name']}（{fmt_tactical_role_zh(x.get('tactical_role'), x['line'])}，评分{x['rating']:.1f}）" for x in opp_sp["top_performers"][:3])
            opp_sp_html = f"<p class='note'><strong>🔎 对手最活跃球员（{escape(str(opp_sp.get('formation') or '—'))}）：</strong>{escape(o_str)}</p>"

        desk_html = f"""
        <div class="cue-desk">
          <h2>🎙️ 解说台赛后复盘总览 <span class="badge {tone_cls}" style="margin-left:8px">{escape(str(vb.get('authenticity_tag', '赛后复盘')))}</span></h2>
          <p class="pitch">{escape(str(vb.get('headline_summary', '')))}</p>
          <div class="kpi-grid" style="margin-bottom:14px">
            <div class="kpi"><div class="lbl">🌟 全场最佳</div><div class="val" style="font-size:13.5px">{escape(str(vb.get('mvp_text', '—')))}</div></div>
            <div class="kpi"><div class="lbl">📈 最大惊喜</div><div class="val" style="font-size:13.5px;color:var(--green)">{escape(str(vb.get('top_overperformer_text', '—')))}</div></div>
            <div class="kpi"><div class="lbl">📉 最大落差</div><div class="val" style="font-size:13.5px;color:var(--red)">{escape(str(vb.get('top_underperformer_text', '—')))}</div></div>
            <div class="kpi"><div class="lbl">🚑 伤退动态</div><div class="val" style="font-size:13.5px">{escape(str(vb.get('injury_alert_text', '—')))}</div></div>
          </div>
          <h3>💡 核心 Insights</h3>
          <div class="grid-3" style="margin-bottom:14px">{ins_cards}</div>
          <div class="grid-2" style="margin-bottom:14px">
            <div class="panel-pos"><h3>✅ 战术亮点</h3><ul>{t_hi_lis}</ul></div>
            <div class="panel-neg"><h3>❌ 战术败笔与短板</h3><ul>{t_fl_lis}</ul></div>
          </div>
          <div class="grid-2">
            <div class="panel-pos"><h3>🌟 球员亮点</h3><ul>{p_hi_lis}</ul></div>
            <div class="panel-neg"><h3>⚠️ 球员败笔与低迷警示</h3><ul>{p_fl_lis}</ul>{opp_sp_html}</div>
          </div>
        </div>
        """

    rows_html = []
    for r in review.get("comparison_table", []):
        ak = r["axis_key"]
        rows_html.append(
            f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
            f"<td>{fmt_axis_raw(ak, r['expected_raw'])}（{r['expected_score']:.0f}分）</td>"
            f"<td><strong>{fmt_axis_raw(ak, r['actual_raw'])}</strong>（{r['actual_score']:.0f}分）</td>"
            f"<td><strong>{fmt_axis_raw(ak, r['adjusted_raw'])}</strong>（{r['adjusted_score']:.0f}分）</td>"
            f"<td>{fmt_axis_delta(ak, r['actual_vs_expected_raw'])}</td>"
            f"<td>{fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])}</td></tr>"
        )

    diff_box = ""
    if diff:
        d_lis = "".join(f"<li>{escape(str(b))}</li>" for b in diff.get("narrative_diff_bullets", []))
        diff_box = f"<div class='panel-info' style='margin-bottom:14px'><strong>{escape(str(diff.get('snapshot_label', '—')))}</strong><ul style='margin:6px 0 0'>{d_lis}</ul></div>"

    timeline_html = ""
    if tr.get("match_events_timeline"):
        ev_lis = []
        for ev in tr["match_events_timeline"]:
            ec = "ev-goal" if ev["type"] == "GOAL" else ("ev-warn" if ev["type"] in ("RED_CARD", "INJURY_SUB") else "")
            ev_lis.append(f"<li class='{ec}'><strong>{ev['minute']}'</strong> {escape(str(ev['text']))}</li>")
        timeline_html = f"<div class='card' style='margin-top:14px'><h3>比赛关键节点回放</h3><ul class='timeline-list'>{''.join(ev_lis)}</ul></div>"

    player_eval_html = ""
    if pe.get("available"):
        def _build_delta_rows(plist: List[Dict[str, Any]], is_pos: bool) -> str:
            out_r = []
            for p in plist:
                badge_cls = "badge-green" if is_pos else "badge-red"
                xga_s = f"超额扑救 {p['actual_goals_prevented']:+.2f}球" if p["line"] == "GK" else f"{p['exp_xg']:.2f}/{p['exp_xa']:.2f} → <strong>{p['actual_xg']:.2f}/{p['actual_xa']:.2f}</strong>"
                out_r.append(
                    f"<tr><td><strong>{escape(str(p['player_name']))}</strong> <span class='muted'>（{escape(fmt_tactical_role_zh(p.get('tactical_role'), p['line']))}，{p['minutes_played']}m）</span></td>"
                    f"<td>{p['exp_rating']:.1f} → <strong>{p['actual_rating']:.1f}</strong>（{p['delta_rating']:+.1f}）</td>"
                    f"<td>{xga_s}</td><td><span class='badge {badge_cls}'>{p['perf_vs_exp_score']:+.2f}</span></td>"
                    f"<td class='wrap-cell'>{escape('；'.join(p['causes']))}</td></tr>"
                )
            return "".join(out_r) or "<tr><td colspan='5' class='muted'>本场暂无该分类显著偏离球员</td></tr>"

        all_p_rows = []
        for p in pe.get("all_players", []):
            st_cls = "badge-green" if p["status"] == "OVERPERFORMED" else ("badge-red" if p["status"] == "UNDERPERFORMED" else "badge-blue")
            du_s = f"{p['actual_duel_pct']:.0f}% / {p['base_duel_pct']:.0f}%" if p["actual_duel_pct"] is not None else "—"
            act_r_h = f"<strong>{p['actual_rating']:.1f}</strong>" if float(p.get("actual_rating") or 0.0) > 0.0 else "—"
            all_p_rows.append(
                f"<tr><td><strong>{escape(str(p['player_name']))}</strong></td><td>{'首发' if p['is_starter'] else '替补'}</td><td>{p['minutes_played']}m</td>"
                f"<td>{act_r_h} / {p['exp_rating']:.1f}</td><td>{p['goals']}球{p['assists']}助</td>"
                f"<td>{p['actual_xg']:.2f} / {p['exp_xg']:.2f}</td><td>{p['actual_xa']:.2f} / {p['exp_xa']:.2f}</td>"
                f"<td>{p['actual_def_actions']} / {p['exp_def_actions']:.1f}</td><td>{du_s}</td>"
                f"<td><span class='badge {st_cls}'>{p['perf_vs_exp_score']:+.2f} {escape(fmt_status_zh(p['status']))}</span></td>"
                f"<td class='muted-sm'>{escape(fmt_baseline_source_zh(p['baseline_source']))}</td></tr>"
            )

        player_eval_html = f"""
        <section>
          <h2>2. 球员实测表现 vs 预期偏差与归因</h2>
          <div class="card" style="margin-bottom:14px">{svg_player_delta or '<div class="empty">暂无偏差图</div>'}</div>
          <div class="grid-2" style="margin-bottom:14px">
            <div class="card table-scroll">
              <h3>📈 超出预期球员与归因</h3>
              <table><thead><tr><th>球员</th><th>评分（期→实）</th><th>xG/xA（期→实）</th><th>偏差分</th><th>表现归因</th></tr></thead><tbody>{_build_delta_rows(pe.get('overperformers', []), True)}</tbody></table>
            </div>
            <div class="card table-scroll">
              <h3>📉 低于预期球员与归因</h3>
              <table><thead><tr><th>球员</th><th>评分（期→实）</th><th>xG/xA（期→实）</th><th>偏差分</th><th>表现归因</th></tr></thead><tbody>{_build_delta_rows(pe.get('underperformers', []), False)}</tbody></table>
            </div>
          </div>
          <div class="card table-scroll">
            <h3>全员出场数据对照</h3>
            <table>
              <thead><tr><th>球员</th><th>身份</th><th>出场</th><th>评分（实/期）</th><th>进/助</th><th>xG（实/期）</th><th>xA（实/期）</th><th>防守（实/期）</th><th>对抗（实/常）</th><th>评价</th><th>参考样本</th></tr></thead>
              <tbody>{''.join(all_p_rows)}</tbody>
            </table>
          </div>
        </section>
        """

    tact_rev_html = ""
    if tr:
        dv_rows = "".join(
            f"<tr><td><strong>{escape(str(d['area']))}</strong></td><td>{escape(str(d['expected']))}</td><td>{escape(str(d['actual']))}</td><td class='wrap-cell'>{escape(str(d['reason']))}</td></tr>"
            for d in tr.get("tactical_deviations", [])
        )
        ch_rows = []
        for ch in tr.get("channel_comparison", []):
            nc = "pos" if ch["match_net_npxg"] >= 0 else "neg"
            ch_rows.append(
                f"<tr><td><strong>{escape(str(ch['channel_zh']))}</strong></td>"
                f"<td>{ch['match_npxg_for']:.2f}（{ch['match_shots_for']}射）</td><td>{ch['season_avg_npxg_for']:.2f}</td><td>{ch['delta_attack_vs_avg']:+.2f}</td>"
                f"<td>{ch['match_npxg_against']:.2f}（{ch['match_shots_against']}射）</td><td>{ch['season_avg_npxg_against']:.2f}</td><td>{ch['delta_defense_vs_avg']:+.2f}</td>"
                f"<td class='{nc}'><strong>{ch['match_net_npxg']:+.2f}</strong></td></tr>"
            )
        bm = tr.get("both_teams_mirror") or {}

        drift_html = ""
        pa = review.get("post_match_physical_audit")
        our_inj_sub_cnt = (
            len((pa.get("summary") or {}).get("injured_sub_outs") or [])
            if isinstance(pa, dict) and pa.get("available")
            else 0
        )
        if drift.get("available"):
            def _exec_li(side: str, ex: Dict[str, Any], inj_subs: int = 0) -> str:
                if not ex.get("available"):
                    return f"<li><strong>{escape(side)}</strong>：本场暂缺主帅换人与半场通道细粒度记录。</li>"
                cname = escape(str(ex.get("coach_name") or side))
                f_str = (
                    f"主动变阵（常态 {escape(str(ex['expected_formation']))} → 本场 <strong>{escape(str(ex['actual_formation']))}</strong>）"
                    if ex.get("formation_changed")
                    else f"沿用 <strong>{escape(str(ex.get('actual_formation') or '既定阵型'))}</strong>"
                )
                z_str = ""
                if ex.get("has_halftime_zone_data"):
                    h1, h2 = ex["attacking_zones_h1"], ex["attacking_zones_h2"]
                    dom_key = ex.get("dominant_h2_shift_corridor")
                    sh_dir = escape(fmt_corridor_zh(dom_key))
                    dom_delta = float((ex.get("h1_to_h2_shift_pct") or {}).get(dom_key, ex.get("max_abs_h2_shift_pct", 0.0)))
                    z_str = f"；半场走廊转移（左/中/右 {h1['left']:.0f}/{h1['center']:.0f}/{h1['right']:.0f}% → {h2['left']:.0f}/{h2['center']:.0f}/{h2['right']:.0f}%，下半场向{sh_dir}倾斜 {dom_delta:+.1f}%）"
                s_str = ""
                if ex.get("first_tactical_sub_min") is not None:
                    h_min = ex.get("coach_hist_first_sub_min")
                    delta_txt = f"（较常态 {h_min:.0f}' {'提前' if ex['first_sub_vs_habit_delta'] < 0 else '延后'} {abs(ex['first_sub_vs_habit_delta']):.0f} 分钟）" if (h_min is not None and ex.get("first_sub_vs_habit_delta") is not None) else ""
                    tact_c = int(ex.get("tactical_subs_count") or 0)
                    inj_c = int(ex.get("injured_subs_count") if ex.get("injured_subs_count") is not None else inj_subs)
                    if inj_c > 0:
                        sub_total_txt = f"共 {tact_c} 次战术换人 + {inj_c} 次伤退被动换人（共 {tact_c + inj_c} 换）"
                    else:
                        sub_total_txt = f"共 {tact_c} 次战术换人"
                    s_str = f"；第 <strong>{ex['first_tactical_sub_min']}'</strong> 启动首次战术换人{delta_txt}，{sub_total_txt}"
                return f"<li><strong>{escape(side)}（{cname}）</strong>：{f_str}{z_str}{s_str}。</li>"

            ch_dr = drift.get("channel_drift") or {}
            ch_dr_p = (
                f"<p class='note'>通道落点与赛季常态相似度 <strong>{ch_dr['cosine_similarity']*100:.0f}%</strong>（整体偏移度 {ch_dr['l1_share_drift']*100:.0f}%）。</p>"
                if ch_dr.get("available")
                else ""
            )
            drift_html = f"""
            <div class="panel-info" style="margin-top:14px">
              <h3>双方主帅临场指挥与战术偏离复盘（{escape(fmt_adherence_zh(drift.get('adherence_code')))}）</h3>
              <ul>
                {_exec_li(team_name, drift.get('our_coach_execution') or {}, inj_subs=our_inj_sub_cnt)}
                {_exec_li(str(mi['opponent']), drift.get('opp_coach_execution') or {}, inj_subs=0)}
              </ul>
              {ch_dr_p}
            </div>
            """

        tact_rev_html = f"""
        <section>
          <h2>3. 双向战术复盘与进攻通道拆解</h2>
          <p class="note" style="margin-bottom:10px"><strong>全场场面镜像：</strong>{escape(str(bm.get('our_team', team_name)))}（{escape(str(bm.get('our_formation', '—')))}，控球 {bm.get('our_possession_pct', '—')}%，非点球机会 {fmt_val(bm.get('our_npxg'), '{:.2f}')}） vs {escape(str(bm.get('opp_team', mi['opponent'])))}（{escape(str(bm.get('opp_formation', '—')))}，控球 {bm.get('opp_possession_pct', '—')}%，非点球机会 {fmt_val(bm.get('opp_npxg'), '{:.2f}')}）</p>
          <div class="grid-2">
            <div class="card table-scroll">
              <h3>战术执行与赛前预期的核心偏离</h3>
              <table><thead><tr><th>战术环节</th><th>赛前预期</th><th>本场实况</th><th>原因归因</th></tr></thead><tbody>{dv_rows}</tbody></table>
            </div>
            <div class="card table-scroll">
              <h3>五条进攻通道实测 vs 赛季场均</h3>
              <table><thead><tr><th>通道</th><th>本场攻</th><th>场均</th><th>攻差</th><th>本场被攻</th><th>场均失</th><th>防差</th><th>净值</th></tr></thead><tbody>{''.join(ch_rows)}</tbody></table>
            </div>
          </div>
          {drift_html}
        </section>
        """

    audit_section = ""
    triggers: List[str] = []
    pa = review.get("post_match_physical_audit")
    if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
        triggers = pa.get("summary", {}).get("manual_gate_10_triggers", [])
        rec_h_r = (pa.get("summary") or {}).get("next_match_recovery_hours")
        rec_lbl_r = f"下轮赛前预计（经{float(rec_h_r):.0f}h恢复）" if rec_h_r is not None else "下轮赛前预计（恢复后）"
        phys_chart_card = f"<div class='card' style='margin-bottom:14px'>{svg_physical_shift}</div>" if svg_physical_shift else ""
        audit_section = f"""
        <section>
          <h2>4. 赛后体能即时消耗与下轮恢复审计</h2>
          {phys_chart_card}
          <div class="card table-scroll">
            <p class="note" style="margin-bottom:8px">终场即时体能为赛前滚动窗口冻结下的纯单场急性物理消耗（出场必消耗 Δ &lt; 0）；下轮赛前预计已计入赛间自然恢复；伤退状态与新鲜度物理独立显示。</p>
            <table>
              <thead><tr><th>球员</th><th>位置</th><th>出场</th><th>赛前→终场即时体能（本场消耗）</th><th>{rec_lbl_r}</th><th>本场竞技活力（Kalman变动）</th><th>下轮状态象限</th><th>伤退状态</th></tr></thead>
              <tbody>{_render_audit_table_rows_html(pa['player_audit_rows'], human=True)}</tbody>
            </table>
          </div>
        </section>
        """

    updates_html = ""
    if updates.get("team_posterior_updates"):
        u_rows = "".join(
            f"<tr><td><strong>{escape(str(u['metric']))}</strong></td><td>{escape(str(u['before']))}</td>"
            f"<td><strong>{escape(str(u['after']))}</strong></td><td>{escape(str(u['delta']))}</td><td class='wrap-cell'>{escape(str(u['meaning']))}</td></tr>"
            for u in updates["team_posterior_updates"]
        )
        qm_lis = "".join(
            f"<li><strong>{escape(str(q['player_name']))}</strong>（{escape(fmt_tactical_role_zh(q.get('tactical_role')))}）：象限迁移 {escape(fmt_quadrant_shift_zh(q['quadrant_shift']))}{' <span class=\"badge badge-red\">🚑 伤退入伤停池</span>' if q['injured_sub_out'] else ''}</li>"
            for q in updates.get("quadrant_migrations", [])
        ) or "<li class='muted'>本场无象限迁移或伤退异动（全员三时刻即时消耗详见第 4 节）</li>"
        tc_lis = "".join(
            f"<li><strong>{escape(str(c['player_name']))}</strong>（{escape(fmt_role_zh(c['line']))}）：{c['prior_mins']}分钟 → {c['new_mins']}分钟（{escape(str(c['note']))}）</li>"
            for c in updates.get("core_threshold_crossings", [])
        )
        wl_lis = "".join(
            f"<li><strong>{escape(str(w['player_name']))}</strong>（{escape(fmt_role_zh(w['line']))}）：近14天 {w['mins_14d']}分钟 / {w['games_14d']}场（{escape(fmt_load_light_zh(w['load_light']))}）</li>"
            for w in updates.get("workload_alerts_14d", [])
        )
        updates_html = f"""
        <section>
          <h2>5. 重要数据更新账本</h2>
          <div class="grid-2">
            <div class="card table-scroll">
              <h3>球队赛季攻防底盘更新</h3>
              <table><thead><tr><th>核心基准</th><th>赛前</th><th>赛后更新</th><th>变动</th><th>解读</th></tr></thead><tbody>{u_rows}</tbody></table>
            </div>
            <div class="card">
              <h3>球员体能波动与出场门槛更新</h3>
              <h4>体能状态变化与伤退</h4><ul>{qm_lis}</ul>
              {f'<h4>进入主力评估区间（跨过 270 分钟）</h4><ul>{tc_lis}</ul>' if tc_lis else ''}
              {f'<h4>近 14 天高负荷预警</h4><ul>{wl_lis}</ul>' if wl_lis else ''}
            </div>
          </div>
        </section>
        """

    trig_p = f"<p><strong>⚠️ 赛后重点跟进名单</strong>：{escape('、'.join(triggers))}</p>" if triggers else ""
    css = build_base_html_css(accent_hex="#C8102E", header_gradient="linear-gradient(135deg,#0F172A,#7F1D1D)")
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{team} {escape(mi['score'])} {escape(mi['opponent'])} 赛后深度复盘</title>
<style>{css}</style></head><body><div class="container">
<header>
  <h1>{team}（{escape(mi['venue_label'])}）{escape(mi['score'])} {escape(mi['opponent'])} — 赛后深度复盘</h1>
  <div class="sub">{escape(mi['competition'])} ｜ {escape(fmt_kickoff_zh(mi.get('kickoff_utc')))} ｜ 实测机会 {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 含金量修正 <strong>{hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}</strong></div>
</header>
{desk_html}
<section>
  <h2>1. 赛前预测 vs 赛后实况对比（七维技战术雷达）</h2>
  {diff_box}
  <div class="grid-2">
    <div class="card">{svg_radar}</div>
    <div class="card table-scroll">
      <table><thead><tr><th>维度</th><th>赛前预期</th><th>本场实测</th><th>含金量修正</th><th>实测-预期</th><th>修正幅度</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>
    </div>
  </div>
  {timeline_html}
</section>
{player_eval_html}
{tact_rev_html}
{audit_section}
{updates_html}
<div class="gate-card">
  <h2>6. 赛后人工核查备忘（第 10 项人工一票否决核查清单）</h2>
  {trig_p}
  <p class="note">请结合队医伤情复诊、训练恢复监测与更衣室沟通，最终敲定下一轮首发与轮换安排。</p>
</div>
</div></body></html>"""
