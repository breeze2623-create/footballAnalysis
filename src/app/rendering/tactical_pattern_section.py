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

    # 3. Consolidated attack/defense pattern matrix table
    pat_rows: List[str] = []
    for p in list(patterns_vm.get("attack_patterns") or []) + list(patterns_vm.get("defense_patterns") or []):
        side_zh = "进攻" if p.get("side") == "attack" else "防守"
        ev_v = float(p.get("net_ev") or 0.0)
        ev_col = "#059669" if ev_v >= 0 else "#dc2626"
        pat_rows.append(
            f"<tr><td>{side_zh}</td>"
            f"<td><b>{escape(str(p.get('label_zh') or ''))}</b> <small style='color:#64748b'>(n={int(p.get('sample_n') or 0)})</small></td>"
            f"<td>{float(p.get('frequency_share_pct') or 0.0):.0f}%</td>"
            f"<td>{escape(str(p.get('spatial_chain_zh') or '—'))}</td>"
            f"<td style='color:{ev_col};font-weight:700'>{ev_v:+.2f}</td>"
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

    # 5. Dual-track review table (review mode only)
    dt_html = ""
    dt_rows = list(patterns_vm.get("dual_track_rows") or [])
    if mode == "review" and dt_rows:
        dt_trs: List[str] = []
        for a in dt_rows:
            ph_b = _badge_html("达标", "green") if a.get("process_hit") else _badge_html("偏离", "red")
            rh_b = _badge_html("达标", "green") if a.get("result_hit") else _badge_html("偏离", "red")
            dt_trs.append(
                f"<tr><td><b>{escape(str(a.get('label_zh') or ''))}</b> (n={int(a.get('sample_n') or 0)})</td>"
                f"<td>{float(a.get('expected_net_ev') or 0.0):+.2f}</td>"
                f"<td>{float(a.get('actual_process_value') or 0.0):+.2f} {ph_b}</td>"
                f"<td>{float(a.get('actual_result_value') or 0.0):+.2f} {rh_b}</td>"
                f"<td>{escape(str(a.get('attribution_zh') or ''))}</td></tr>"
            )
        dt_html = (
            "<h3 style='margin:14px 0 6px;font-size:13px'>赛后双轨复盘（过程 vs 结果）</h3>"
            "<table class='tp-tbl'><thead><tr><th>模式</th><th>赛前 Net EV</th><th>过程值</th><th>结果值</th><th>偏差归因</th></tr></thead>"
            f"<tbody>{''.join(dt_trs)}</tbody></table>"
        )

    lever_chips = " ".join(
        _badge_html(
            f"{lv.get('label_zh')} {float(lv.get('net_ev') or 0.0):+.2f} ({lv.get('recommendation_zh')})",
            "green" if float(lv.get("net_ev") or 0.0) >= 0 else "red",
        )
        for lv in levers[:3]
    )
    sum_html = " · ".join(escape(s) for s in sum_lines)
    ev_tone = "#059669" if overall >= 0 else "#dc2626"
    title_zh = "通用攻防模式与净预期价值（Net EV）" if mode == "preview" else "通用攻防模式与赛后双轨复盘（过程 vs 结果）"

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
    <div class="tp-kpi"><div class="k">整场 Net EV</div><div class="v" style="color:{ev_tone}">{overall:+.2f}</div></div>
    <div class="tp-kpi"><div class="k">进攻 Net EV</div><div class="v">{att_ev:+.2f}</div></div>
    <div class="tp-kpi"><div class="k">防守 Net EV</div><div class="v">{def_ev:+.2f}</div></div>
    <div class="tp-kpi"><div class="k">关键胜负手 Top-3</div><div style="margin-top:3px">{lever_chips or '—'}</div></div>
  </div>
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
      <table class="tp-tbl"><thead><tr><th>侧</th><th>模式 (样本量)</th><th>占比</th><th>空间路径</th><th>Net EV</th><th>标签</th></tr></thead>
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
    nev = patterns_vm.get("net_ev_summary") or {}
    lines: List[str] = [
        f"### 通用攻防模式与 Net EV（`n={sample_n}` · {conf_zh}）",
        "",
    ]
    for s in list(patterns_vm.get("summary_lines") or [])[:3]:
        lines.append(f"- {s}")
    lines.extend(
        [
            "",
            "| 侧 | 主干模式 | 占比 | 空间路径 | Net EV | 建议 | 口径 |",
            "| :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for p in list(patterns_vm.get("attack_patterns") or []) + list(patterns_vm.get("defense_patterns") or []):
        side_zh = "进攻" if p.get("side") == "attack" else "防守"
        lines.append(
            f"| {side_zh} | {p.get('label_zh')} (n={int(p.get('sample_n') or 0)}) | "
            f"{float(p.get('frequency_share_pct') or 0.0):.0f}% | {p.get('spatial_chain_zh')} | "
            f"{float(p.get('net_ev') or 0.0):+.2f} | {p.get('recommendation_zh')} | {p.get('mode_badge_zh')} |"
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
                "| 模式 | 赛前 Net EV | 过程值 | 结果值 | 偏差归因 |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for a in dt_rows:
            lines.append(
                f"| {a.get('label_zh')} (n={int(a.get('sample_n') or 0)}) | "
                f"{float(a.get('expected_net_ev') or 0.0):+.2f} | "
                f"{float(a.get('actual_process_value') or 0.0):+.2f} ({'达标' if a.get('process_hit') else '偏离'}) | "
                f"{float(a.get('actual_result_value') or 0.0):+.2f} ({'达标' if a.get('result_hit') else '偏离'}) | "
                f"{a.get('attribution_zh')} |"
            )

    lines.append("")
    return "\n".join(lines)
