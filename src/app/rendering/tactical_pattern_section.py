"""Zero-CDN HTML & concise Markdown section builders for Universal Tactical Patterns."""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Mapping

from src.app.rendering.tactical_pattern_svg import (
    render_pattern_net_ev_dumbbell_svg,
    render_spatial_5x4_heatmap_svg,
    render_tactical_board_2d_svg,
    render_timeline_momentum_svg,
)


def _badge_html(text: str, tone: str = "slate") -> str:
    colors = {
        "green": ("#ecfdf5", "#065f46", "#a7f3d0"),
        "red": ("#fef2f2", "#991b1b", "#fecaca"),
        "amber": ("#fffbeb", "#92400e", "#fde68a"),
        "slate": ("#f1f5f9", "#334155", "#cbd5e1"),
    }
    bg, fg, bd = colors.get(tone, colors["slate"])
    return (
        f'<span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;'
        f'font-weight:600;background:{bg};color:{fg};border:1px solid {bd}">{escape(text)}</span>'
    )


def _rec_tone(rec: str) -> str:
    if rec == "PRIMARY":
        return "green"
    if rec == "AVOID":
        return "red"
    return "amber"


def _clean_f(val: Any, digits: int = 1) -> float:
    try:
        f = float(val)
        if f != f:
            f = 0.0
    except (TypeError, ValueError):
        f = 0.0
    eps = 0.5 * (10.0 ** (-digits))
    return 0.0 if abs(f) < eps else round(f, digits)


def _fmt_f(val: Any, digits: int = 1) -> str:
    c = _clean_f(val, digits)
    return f"{c:.{digits}f}"


def _fmt_sd(val: Any, digits: int = 1) -> str:
    c = _clean_f(val, digits)
    return f"{c:+.{digits}f}"


def _render_pattern_outcomes_html(po: Mapping[str, Any] | None) -> str:
    if not po or not po.get("available"):
        return ""
    is_rev = bool(po.get("is_review"))
    att = list(po.get("attack") or [])
    dfn = list(po.get("defense") or [])
    tot = po.get("totals") or {}

    def _cell(act: Any, exp: Any, delta: Any, digits: int = 1) -> str:
        d = _clean_f(delta, digits)
        col = "#059669" if d >= 0.0 else "#dc2626"
        return f"<b>{_fmt_f(act, digits)}</b> <span style='color:#64748b'>({_fmt_f(exp, digits)})</span> <span style='color:{col};font-weight:700'>{_fmt_sd(d, digits)}</span>"

    att_trs: List[str] = []
    for r in att:
        badge = _badge_html(str(r.get("mode_badge_zh") or "代理"), "slate")
        if is_rev:
            att_trs.append(
                f"<tr><td><b>{escape(str(r.get('label_zh') or ''))}</b> {badge}</td>"
                f"<td>{_cell(r.get('act_shots'), r.get('exp_shots'), r.get('delta_shots'), 1)}</td>"
                f"<td>{_cell(r.get('act_shots_on_target'), r.get('exp_shots_on_target'), r.get('delta_shots_on_target'), 1)}</td>"
                f"<td>{_cell(r.get('act_goals'), r.get('exp_goals'), r.get('delta_goals'), 2)}</td></tr>"
            )
        else:
            att_trs.append(
                f"<tr><td><b>{escape(str(r.get('label_zh') or ''))}</b> {badge}</td>"
                f"<td><b>{_fmt_f(r.get('exp_shots'), 1)}</b> 次</td>"
                f"<td><b>{_fmt_f(r.get('exp_shots_on_target'), 1)}</b> 次</td>"
                f"<td><b>{_fmt_f(r.get('exp_goals'), 2)}</b> 球</td></tr>"
            )
    if is_rev and tot.get("act_attack_shots") is not None:
        att_trs.append(
            f"<tr style='background:#f1f5f9'><td><b>进攻合计（非点球）</b></td>"
            f"<td>{_cell(tot.get('act_attack_shots'), tot.get('exp_attack_shots'), _clean_f(tot.get('act_attack_shots'), 2) - _clean_f(tot.get('exp_attack_shots'), 2), 1)}</td>"
            f"<td>{_cell(tot.get('act_attack_sot'), tot.get('exp_attack_sot'), _clean_f(tot.get('act_attack_sot'), 2) - _clean_f(tot.get('exp_attack_sot'), 2), 1)}</td>"
            f"<td>{_cell(tot.get('act_attack_goals'), tot.get('exp_attack_goals'), _clean_f(tot.get('act_attack_goals'), 2) - _clean_f(tot.get('exp_attack_goals'), 2), 2)}</td></tr>"
        )
    else:
        att_trs.append(
            f"<tr style='background:#f1f5f9'><td><b>进攻合计（非点球）</b></td>"
            f"<td><b>{_fmt_f(tot.get('exp_attack_shots'), 1)}</b> 次</td>"
            f"<td><b>{_fmt_f(tot.get('exp_attack_sot'), 1)}</b> 次</td>"
            f"<td><b>{_fmt_f(tot.get('exp_attack_goals'), 2)}</b> 球</td></tr>"
        )

    def_trs: List[str] = []
    for r in dfn:
        badge = _badge_html(str(r.get("mode_badge_zh") or "代理"), "slate")
        if is_rev:
            def_trs.append(
                f"<tr><td><b>{escape(str(r.get('label_zh') or ''))}</b> {badge}</td>"
                f"<td>{_cell(r.get('act_attacks_stopped'), r.get('exp_attacks_stopped'), r.get('delta_attacks_stopped'), 1)}</td>"
                f"<td>{_cell(r.get('act_shots_blocked'), r.get('exp_shots_blocked'), r.get('delta_shots_blocked'), 1)}</td>"
                f"<td>{_cell(r.get('act_shots_contested'), r.get('exp_shots_contested'), r.get('delta_shots_contested'), 1)}</td></tr>"
            )
        else:
            def_trs.append(
                f"<tr><td><b>{escape(str(r.get('label_zh') or ''))}</b> {badge}</td>"
                f"<td><b>{_fmt_f(r.get('exp_attacks_stopped'), 1)}</b> 次</td>"
                f"<td><b>{_fmt_f(r.get('exp_shots_blocked'), 1)}</b> 次</td>"
                f"<td><b>{_fmt_f(r.get('exp_shots_contested'), 1)}</b> 次</td></tr>"
            )
    if is_rev and tot.get("act_def_attacks_stopped") is not None:
        def_trs.append(
            f"<tr style='background:#f1f5f9'><td><b>防守合计</b></td>"
            f"<td>{_cell(tot.get('act_def_attacks_stopped'), tot.get('exp_def_attacks_stopped'), _clean_f(tot.get('act_def_attacks_stopped'), 2) - _clean_f(tot.get('exp_def_attacks_stopped'), 2), 1)}</td>"
            f"<td>{_cell(tot.get('act_def_shots_blocked'), tot.get('exp_def_shots_blocked'), _clean_f(tot.get('act_def_shots_blocked'), 2) - _clean_f(tot.get('exp_def_shots_blocked'), 2), 1)}</td>"
            f"<td>{_cell(tot.get('act_def_shots_contested'), tot.get('exp_def_shots_contested'), _clean_f(tot.get('act_def_shots_contested'), 2) - _clean_f(tot.get('exp_def_shots_contested'), 2), 1)}</td></tr>"
        )
    else:
        def_trs.append(
            f"<tr style='background:#f1f5f9'><td><b>防守合计</b></td>"
            f"<td><b>{_fmt_f(tot.get('exp_def_attacks_stopped'), 1)}</b> 次</td>"
            f"<td><b>{_fmt_f(tot.get('exp_def_shots_blocked'), 1)}</b> 次</td>"
            f"<td><b>{_fmt_f(tot.get('exp_def_shots_contested'), 1)}</b> 次</td></tr>"
        )

    att_ttl = "进攻模式硬效果复盘（实测 / 预期 / 偏差）" if is_rev else "各进攻模式预期硬效果（射门 / 射正 / 进球）"
    def_ttl = "防守模式硬效果复盘（实测 / 预期 / 偏差）" if is_rev else "各防守模式预期硬效果（阻断进攻 / 阻断射门 / 干扰射门）"

    return (
        "<div class='tp-grid-2' style='margin-top:12px'>"
        "<div>"
        f"<h3 style='margin:0 0 4px;font-size:13px;color:#0f172a'>⚔️ {att_ttl}</h3>"
        "<table class='tp-tbl'><thead><tr><th>进攻模式</th><th>成功射门</th><th>成功射正</th><th>成功进球</th></tr></thead>"
        f"<tbody>{''.join(att_trs)}</tbody></table>"
        "</div>"
        "<div>"
        f"<h3 style='margin:0 0 4px;font-size:13px;color:#0f172a'>🛡️ {def_ttl}</h3>"
        "<table class='tp-tbl'><thead><tr><th>防守模式</th><th>成功阻断进攻</th><th>成功阻断射门</th><th>成功干扰射门</th></tr></thead>"
        f"<tbody>{''.join(def_trs)}</tbody></table>"
        "</div>"
        "</div>"
        "<p style='font-size:11px;color:#64748b;margin:5px 0 0'>口径说明：阻断进攻=抢断成功+拦截+夺回球权；阻断射门=封堵对方射门；干扰射门=迫使对手打偏的非点球射门；各项按攻防场景权重拆解并严格守恒全队合计。</p>"
    )


def _render_pattern_outcomes_md(po: Mapping[str, Any] | None) -> List[str]:
    if not po or not po.get("available"):
        return []
    is_rev = bool(po.get("is_review"))
    att = list(po.get("attack") or [])
    dfn = list(po.get("defense") or [])
    tot = po.get("totals") or {}

    out: List[str] = [""]
    if is_rev:
        out.extend(
            [
                "**⚔️ 各进攻模式效果复盘（实测 / 赛前预期 / 偏差）**：",
                "",
                "| 进攻模式 | 成功射门次数 | 成功射正次数 | 成功进球次数 | 口径 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in att:
            out.append(
                f"| **{r.get('label_zh')}** | **{_fmt_f(r.get('act_shots'), 1)}** ({_fmt_f(r.get('exp_shots'), 1)} / `{_fmt_sd(r.get('delta_shots'), 1)}`) | "
                f"**{_fmt_f(r.get('act_shots_on_target'), 1)}** ({_fmt_f(r.get('exp_shots_on_target'), 1)} / `{_fmt_sd(r.get('delta_shots_on_target'), 1)}`) | "
                f"**{_fmt_f(r.get('act_goals'), 2)}** ({_fmt_f(r.get('exp_goals'), 2)} / `{_fmt_sd(r.get('delta_goals'), 2)}`) | {r.get('mode_badge_zh')} |"
            )
        if tot.get("act_attack_shots") is not None:
            out.append(
                f"| **进攻合计（非点球）** | **{_fmt_f(tot.get('act_attack_shots'), 1)}** ({_fmt_f(tot.get('exp_attack_shots'), 1)} / `{_fmt_sd(_clean_f(tot.get('act_attack_shots'), 2) - _clean_f(tot.get('exp_attack_shots'), 2), 1)}`) | "
                f"**{_fmt_f(tot.get('act_attack_sot'), 1)}** ({_fmt_f(tot.get('exp_attack_sot'), 1)} / `{_fmt_sd(_clean_f(tot.get('act_attack_sot'), 2) - _clean_f(tot.get('exp_attack_sot'), 2), 1)}`) | "
                f"**{_fmt_f(tot.get('act_attack_goals'), 2)}** ({_fmt_f(tot.get('exp_attack_goals'), 2)} / `{_fmt_sd(_clean_f(tot.get('act_attack_goals'), 2) - _clean_f(tot.get('exp_attack_goals'), 2), 2)}`) | 实测守恒 |"
            )
        out.extend(
            [
                "",
                "**🛡️ 各防守模式效果复盘（实测 / 赛前预期 / 偏差）**：",
                "",
                "| 防守模式 | 成功阻断进攻次数 | 成功阻断射门次数 | 成功干扰射门次数 | 口径 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in dfn:
            out.append(
                f"| **{r.get('label_zh')}** | **{_fmt_f(r.get('act_attacks_stopped'), 1)}** ({_fmt_f(r.get('exp_attacks_stopped'), 1)} / `{_fmt_sd(r.get('delta_attacks_stopped'), 1)}`) | "
                f"**{_fmt_f(r.get('act_shots_blocked'), 1)}** ({_fmt_f(r.get('exp_shots_blocked'), 1)} / `{_fmt_sd(r.get('delta_shots_blocked'), 1)}`) | "
                f"**{_fmt_f(r.get('act_shots_contested'), 1)}** ({_fmt_f(r.get('exp_shots_contested'), 1)} / `{_fmt_sd(r.get('delta_shots_contested'), 1)}`) | {r.get('mode_badge_zh')} |"
            )
        if tot.get("act_def_attacks_stopped") is not None:
            out.append(
                f"| **防守合计** | **{_fmt_f(tot.get('act_def_attacks_stopped'), 1)}** ({_fmt_f(tot.get('exp_def_attacks_stopped'), 1)} / `{_fmt_sd(_clean_f(tot.get('act_def_attacks_stopped'), 2) - _clean_f(tot.get('exp_def_attacks_stopped'), 2), 1)}`) | "
                f"**{_fmt_f(tot.get('act_def_shots_blocked'), 1)}** ({_fmt_f(tot.get('exp_def_shots_blocked'), 1)} / `{_fmt_sd(_clean_f(tot.get('act_def_shots_blocked'), 2) - _clean_f(tot.get('exp_def_shots_blocked'), 2), 1)}`) | "
                f"**{_fmt_f(tot.get('act_def_shots_contested'), 1)}** ({_fmt_f(tot.get('exp_def_shots_contested'), 1)} / `{_fmt_sd(_clean_f(tot.get('act_def_shots_contested'), 2) - _clean_f(tot.get('exp_def_shots_contested'), 2), 1)}`) | 实测守恒 |"
            )
    else:
        out.extend(
            [
                "**⚔️ 各进攻模式赛前预期效果（成功射门 / 成功射正 / 成功进球）**：",
                "",
                "| 进攻模式 | 预期成功射门 | 预期成功射正 | 预期成功进球 | 口径 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in att:
            out.append(
                f"| **{r.get('label_zh')}** | {_fmt_f(r.get('exp_shots'), 1)} 次 | {_fmt_f(r.get('exp_shots_on_target'), 1)} 次 | {_fmt_f(r.get('exp_goals'), 2)} 球 | {r.get('mode_badge_zh')} |"
            )
        out.append(
            f"| **进攻合计（非点球）** | **{_fmt_f(tot.get('exp_attack_shots'), 1)} 次** | **{_fmt_f(tot.get('exp_attack_sot'), 1)} 次** | **{_fmt_f(tot.get('exp_attack_goals'), 2)} 球** | 合计守恒 |"
        )
        out.extend(
            [
                "",
                "**🛡️ 各防守模式赛前预期效果（阻断进攻 / 阻断射门 / 干扰射门）**：",
                "",
                "| 防守模式 | 预期阻断进攻 | 预期阻断射门 | 预期干扰射门 | 口径 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in dfn:
            out.append(
                f"| **{r.get('label_zh')}** | {_fmt_f(r.get('exp_attacks_stopped'), 1)} 次 | {_fmt_f(r.get('exp_shots_blocked'), 1)} 次 | {_fmt_f(r.get('exp_shots_contested'), 1)} 次 | {r.get('mode_badge_zh')} |"
            )
        out.append(
            f"| **防守合计** | **{_fmt_f(tot.get('exp_def_attacks_stopped'), 1)} 次** | **{_fmt_f(tot.get('exp_def_shots_blocked'), 1)} 次** | **{_fmt_f(tot.get('exp_def_shots_contested'), 1)} 次** | 合计守恒 |"
        )
    out.append("")
    out.append("> 口径：阻断进攻=抢断成功+拦截+夺回球权；阻断射门=封堵对手射门；干扰射门=迫使对手打偏的非点球射门（按攻防场景权重拆分，严格守恒全队总计）。")
    return out


def render_tactical_patterns_html_section(patterns_vm: Mapping[str, Any] | None) -> str:
    """Render the 5-module Universal Tactical Patterns dashboard (zero external CDN)."""
    if not patterns_vm or not patterns_vm.get("available"):
        return ""

    mode = str(patterns_vm.get("mode") or "preview")
    sample_n = int(patterns_vm.get("sample_n") or 0)
    conf_zh = str(patterns_vm.get("confidence_zh") or "无样本")
    nev = patterns_vm.get("net_ev_summary") or {}
    overall = float(nev.get("overall_net_ev") or 0.0)
    att_ev = float(nev.get("attack_net_ev") or 0.0)
    def_ev = float(nev.get("defense_net_ev") or 0.0)
    sum_lines = list(patterns_vm.get("summary_lines") or [])[:3]
    levers = list(nev.get("key_levers") or [])

    # 1. Inline SVGs
    svg_heat = render_spatial_5x4_heatmap_svg(patterns_vm)
    svg_board = render_tactical_board_2d_svg(patterns_vm)
    svg_tl = render_timeline_momentum_svg(patterns_vm)
    svg_dumb = render_pattern_net_ev_dumbbell_svg(patterns_vm)

    # 2. 5-role quick table (bound strictly to healthy projected XI)
    prim_att = patterns_vm.get("primary_attack_pattern") or {}
    role_rows: List[str] = []
    for r in (prim_att.get("roles") or [])[:5]:
        tag = _badge_html("剩余防守", "red") if r.get("is_rest_role") else _badge_html("进攻", "green")
        role_rows.append(
            f"<tr><td>{escape(str(r.get('role_label') or '—'))}</td>"
            f"<td><b>{escape(str(r.get('player_name') or '—'))}</b></td>"
            f"<td>{escape(str(r.get('slot_code') or '—'))}</td><td>{tag}</td></tr>"
        )

    def _s2(v: Any) -> str:
        f = float(v or 0.0)
        return "+0.00" if abs(f) < 0.005 else f"{f:+.2f}"

    # 3. Consolidated attack/defense pattern matrix table
    pat_rows: List[str] = []
    for p in list(patterns_vm.get("attack_patterns") or []) + list(patterns_vm.get("defense_patterns") or []):
        side_zh = "进攻" if p.get("side") == "attack" else "防守"
        ev_v = float(p.get("net_ev") or 0.0)
        ev_col = "#059669" if ev_v >= -0.005 else "#dc2626"
        pat_rows.append(
            f"<tr><td>{side_zh}</td>"
            f"<td><b>{escape(str(p.get('label_zh') or ''))}</b> <small style='color:#64748b'>(近{int(p.get('sample_n') or 0)}场)</small></td>"
            f"<td>{float(p.get('frequency_share_pct') or 0.0):.0f}%</td>"
            f"<td>{escape(str(p.get('spatial_chain_zh') or '—'))}</td>"
            f"<td style='color:{ev_col};font-weight:700'>{_s2(ev_v)}</td>"
            f"<td>{_badge_html(str(p.get('recommendation_zh') or ''), _rec_tone(str(p.get('recommendation') or '')))} "
            f"{_badge_html(str(p.get('mode_badge_zh') or '代理'), 'slate')}</td></tr>"
        )

    # 4. Timeline phase table
    ph_rows: List[str] = []
    for ph in (patterns_vm.get("timeline") or {}).get("phases") or []:
        ph_rows.append(
            f"<tr><td>{float(ph.get('start_min') or 0):.0f}'–{float(ph.get('end_min') or 90):.0f}'</td>"
            f"<td>{escape(str(ph.get('phase_zh') or ''))}</td></tr>"
        )

    # 5. Concrete Pattern Outcomes (attack: shots/sot/goals; defense: stops/blocks/contested)
    outcomes_html = _render_pattern_outcomes_html(patterns_vm.get("pattern_outcomes"))

    # 6. Dual-track review table (review mode only)
    dt_html = ""
    dt_rows = list(patterns_vm.get("dual_track_rows") or [])
    if mode == "review" and dt_rows:
        dt_trs: List[str] = []
        for a in dt_rows:
            ph_b = _badge_html("达标", "green") if a.get("process_hit") else _badge_html("偏离", "red")
            rh_b = _badge_html("达标", "green") if a.get("result_hit") else _badge_html("偏离", "red")
            dt_trs.append(
                f"<tr><td><b>{escape(str(a.get('label_zh') or ''))}</b> (近{int(a.get('sample_n') or 0)}场)</td>"
                f"<td>{_s2(a.get('expected_net_ev'))}</td>"
                f"<td>{_s2(a.get('actual_process_value'))} {ph_b}</td>"
                f"<td>{_s2(a.get('actual_result_value'))} {rh_b}</td>"
                f"<td>{escape(str(a.get('attribution_zh') or ''))}</td></tr>"
            )
        dt_html = (
            "<h3 style='margin:14px 0 6px;font-size:13px'>赛后双轨复盘（过程 vs 结果）</h3>"
            "<table class='tp-tbl'><thead><tr><th>模式</th><th>赛前预期净值</th><th>过程实测</th><th>结果实测</th><th>偏差归因</th></tr></thead>"
            f"<tbody>{''.join(dt_trs)}</tbody></table>"
        )

    lever_chips = " ".join(
        _badge_html(
            f"{lv.get('label_zh')} {_s2(lv.get('net_ev'))} ({lv.get('recommendation_zh')})",
            "green" if float(lv.get("net_ev") or 0.0) >= -0.005 else "red",
        )
        for lv in levers[:3]
    )
    sum_html = " · ".join(escape(s) for s in sum_lines)
    ev_tone = "#059669" if overall >= -0.005 else "#dc2626"
    title_zh = "攻防套路与预期硬效果" if mode == "preview" else "攻防套路硬效果复盘（过程 vs 结果）"

    return f"""
<section class="tp-dashboard" style="margin:18px 0">
  <style>
    .tp-grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:10px; }}
    @media (max-width:860px) {{ .tp-grid-2 {{ grid-template-columns:1fr; }} }}
    .tp-kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin:8px 0; }}
    .tp-kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px; }}
    .tp-kpi .k {{ font-size:11px; color:#64748b; }}
    .tp-kpi .v {{ font-size:16px; font-weight:700; color:#0f172a; }}
    .tp-tbl {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:6px; }}
    .tp-tbl th, .tp-tbl td {{ border-bottom:1px solid #e2e8f0; padding:5px 6px; text-align:left; }}
    .tp-tbl th {{ background:#f8fafc; color:#475569; font-weight:600; }}
  </style>
  <h2>🧭 {title_zh} {_badge_html(f'n={sample_n} · {conf_zh}', 'slate')}</h2>
  <p style="font-size:12px;color:#334155;margin:4px 0 8px">{sum_html}</p>
  <div class="tp-kpi-row">
    <div class="tp-kpi"><div class="k">整场攻防净值</div><div class="v" style="color:{ev_tone}">{_s2(overall)}</div></div>
    <div class="tp-kpi"><div class="k">进攻端净值</div><div class="v">{_s2(att_ev)}</div></div>
    <div class="tp-kpi"><div class="k">防守端净值</div><div class="v">{_s2(def_ev)}</div></div>
    <div class="tp-kpi"><div class="k">头号胜负手 Top-3</div><div style="margin-top:3px">{lever_chips or '—'}</div></div>
  </div>
  {outcomes_html}
  <div class="tp-grid-2">
    <div>{svg_heat}</div>
    <div>
      {svg_board}
      <table class="tp-tbl"><thead><tr><th>角色</th><th>健康执行人</th><th>槽位</th><th>属性</th></tr></thead>
      <tbody>{''.join(role_rows)}</tbody></table>
    </div>
  </div>
  <div class="tp-grid-2">
    <div>
      {svg_tl}
      <table class="tp-tbl"><thead><tr><th>动态时间段</th><th>战术阶段</th></tr></thead>
      <tbody>{''.join(ph_rows)}</tbody></table>
    </div>
    <div>
      {svg_dumb}
      <table class="tp-tbl"><thead><tr><th>侧</th><th>模式 (样本量)</th><th>占比</th><th>空间路径</th><th>攻防净值</th><th>标签</th></tr></thead>
      <tbody>{''.join(pat_rows)}</tbody></table>
    </div>
  </div>
  {dt_html}
</section>
"""


def render_tactical_patterns_markdown_section(patterns_vm: Mapping[str, Any] | None) -> str:
    """Render concise Markdown summary & structured tables for Universal Tactical Patterns."""
    if not patterns_vm or not patterns_vm.get("available"):
        return ""

    mode = str(patterns_vm.get("mode") or "preview")
    sample_n = int(patterns_vm.get("sample_n") or 0)
    conf_zh = str(patterns_vm.get("confidence_zh") or "无样本")
    md_ttl = "通用攻防模式与预期硬效果" if mode == "preview" else "通用攻防模式与硬效果复盘"
    lines: List[str] = [
        f"### {md_ttl}（`n={sample_n}` · {conf_zh}）",
        "",
    ]
    for s in list(patterns_vm.get("summary_lines") or [])[:3]:
        lines.append(f"- {s}")

    lines.extend(_render_pattern_outcomes_md(patterns_vm.get("pattern_outcomes")))

    lines.extend(
        [
            "",
            "| 侧 | 主干模式 | 占比 | 空间路径 | 攻防净值 | 建议 | 口径 |",
            "| :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
        ]
    )

    def _s2m(v: Any) -> str:
        f = float(v or 0.0)
        return "+0.00" if abs(f) < 0.005 else f"{f:+.2f}"

    for p in list(patterns_vm.get("attack_patterns") or []) + list(patterns_vm.get("defense_patterns") or []):
        side_zh = "进攻" if p.get("side") == "attack" else "防守"
        lines.append(
            f"| {side_zh} | {p.get('label_zh')} (近{int(p.get('sample_n') or 0)}场) | "
            f"{float(p.get('frequency_share_pct') or 0.0):.0f}% | {p.get('spatial_chain_zh')} | "
            f"{_s2m(p.get('net_ev'))} | {p.get('recommendation_zh')} | {p.get('mode_badge_zh')} |"
        )

    prim_att = patterns_vm.get("primary_attack_pattern") or {}
    if prim_att.get("roles"):
        lines.extend(
            [
                "",
                f"**主攻套路 5 角色分工（{prim_att.get('label_zh')}，含剩余防守）**：",
                "",
                "| 角色 | 执行人 | 槽位 | 剩余职责 |",
                "| :--- | :--- | :---: | :---: |",
            ]
        )
        for r in prim_att["roles"][:5]:
            lines.append(
                f"| {r.get('role_label')} | {r.get('player_name')} | {r.get('slot_code') or '—'} | "
                f"{'剩余防守' if r.get('is_rest_role') else '进攻'} |"
            )

    dt_rows = list(patterns_vm.get("dual_track_rows") or [])
    if mode == "review" and dt_rows:
        lines.extend(
            [
                "",
                "**赛后双轨复盘（过程 vs 结果）**：",
                "",
                "| 模式 | 赛前预期净值 | 过程实测 | 结果实测 | 偏差归因 |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for a in dt_rows:
            lines.append(
                f"| {a.get('label_zh')} (近{int(a.get('sample_n') or 0)}场) | "
                f"{_s2m(a.get('expected_net_ev'))} | "
                f"{_s2m(a.get('actual_process_value'))} ({'达标' if a.get('process_hit') else '偏离'}) | "
                f"{_s2m(a.get('actual_result_value'))} ({'达标' if a.get('result_hit') else '偏离'}) | "
                f"{a.get('attribution_zh')} |"
            )

    lines.append("")
    return "\n".join(lines)
