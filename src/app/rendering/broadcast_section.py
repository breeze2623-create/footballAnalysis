"""Human-readable, zero-CDN HTML & Markdown renderers for:
  1) Pre-Match 8-Step Broadcaster Desk (`render_broadcast_desk_html/markdown`)
  2) Post-Match 6-Dimension Prediction Scorecard (`render_post_match_scorecard_html/markdown`)

Editorial invariants:
  - Plain, punchy football broadcaster Chinese (zero AI buzzwords, zero raw enum leaks).
  - Zero Gate-20 jargon tokens (no PAdj/VORP/Kalman/CUSUM/C_sched/A0-A3/-0.0).
  - Zero external CDN links (self-contained inline CSS).
"""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Mapping, Optional


def _pill(text: str, tone: str = "slate") -> str:
    palette = {
        "green": ("#ecfdf5", "#065f46", "#a7f3d0"),
        "amber": ("#fffbeb", "#92400e", "#fde68a"),
        "red": ("#fef2f2", "#991b1b", "#fecaca"),
        "blue": ("#eff6ff", "#1e40af", "#bfdbfe"),
        "slate": ("#f1f5f9", "#334155", "#cbd5e1"),
    }
    bg, fg, bd = palette.get(tone, palette["slate"])
    return (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;'
        f'font-weight:600;background:{bg};color:{fg};border:1px solid {bd}">{escape(text)}</span>'
    )


def _status_tone(status: str) -> str:
    if status == "HIT":
        return "green"
    if status == "PARTIAL":
        return "amber"
    if status == "MISS":
        return "red"
    return "slate"


def _fmt_act(val: Any, digits: int = 1) -> str:
    try:
        f = float(val)
        if f != f:
            f = 0.0
    except (TypeError, ValueError):
        f = 0.0
    eps = 0.5 * (10.0 ** (-digits))
    if abs(f) < eps:
        f = 0.0
    if digits == 0:
        return f"{int(round(f))}"
    return f"{f:.{digits}f}"


def _fmt_act_int_or_1(val: Any) -> str:
    try:
        f = float(val)
        if f != f:
            f = 0.0
    except (TypeError, ValueError):
        f = 0.0
    if abs(f) < 0.05:
        return "0"
    if abs(f - round(f)) < 1e-6:
        return f"{int(round(f))}"
    return f"{f:.1f}"


def _render_action_preview_html(action_vm: Optional[Mapping[str, Any]]) -> str:
    if not action_vm or not action_vm.get("available"):
        return ""
    team_rows = list(action_vm.get("team_rows") or [])
    players = list(action_vm.get("players") or [])
    cols = list(action_vm.get("action_columns") or [])
    sample_n = int(action_vm.get("sample_n") or 0)

    kpis = "".join(
        f"<div class='bd-kpi'><div class='bd-kpi-k'>{escape(str(r.get('label_zh') or ''))}</div>"
        f"<div class='bd-kpi-v'>{escape(str(r.get('expected_str') or '0'))}</div></div>"
        for r in team_rows
    )
    ths = "".join(f"<th>{escape(str(c.get('label_zh') or ''))}</th>" for c in cols)
    p_trs: List[str] = []
    for p in players[:14]:
        exp = p.get("expected") or {}
        role_b = _pill("首发", "blue") if p.get("is_starter") else _pill("替补", "slate")
        slot_s = f"·{escape(str(p.get('slot_code')))}" if p.get("slot_code") else ""
        tds = []
        for c in cols:
            k = str(c.get("key") or "")
            dig = 2 if k in ("assists", "errors_led_shot") else 1
            tds.append(f"<td>{_fmt_act(exp.get(k), dig)}</td>")
        p_trs.append(
            f"<tr><td><b>{escape(str(p.get('player_name') or ''))}</b> "
            f"<span class='bd-note'>({escape(str(p.get('line_zh') or ''))}{slot_s})</span> {role_b}</td>"
            f"<td>{int(p.get('minutes') or 0)}'</td>{''.join(tds)}</tr>"
        )
    return (
        "<div class='bd-card' style='margin-top:10px'>"
        f"<div class='bd-step'>⚽ 9 项核心实战数据赛前预期（全队 + 预计出场明细）{_pill(f'近{sample_n}场历史折算', 'slate')}</div>"
        f"<div class='bd-kpi-grid'>{kpis}</div>"
        "<div style='overflow-x:auto;margin-top:8px'>"
        f"<table class='bd-tbl'><thead><tr><th>球员（位置/角色）</th><th>预计时长</th>{ths}</tr></thead>"
        f"<tbody>{''.join(p_trs)}</tbody></table></div>"
        "<div class='bd-note' style='margin-top:5px'>说明：以上为基于赛前历史场均、个人出场时间与对手对抗强度的 9 项硬动作预期，赛后将逐项对账真实数据。</div>"
        "</div>"
    )


def _render_action_preview_md(action_vm: Optional[Mapping[str, Any]]) -> List[str]:
    if not action_vm or not action_vm.get("available"):
        return []
    team_rows = list(action_vm.get("team_rows") or [])
    players = list(action_vm.get("players") or [])
    cols = list(action_vm.get("action_columns") or [])
    sample_n = int(action_vm.get("sample_n") or 0)

    out: List[str] = [
        "",
        f"### ⚽ 9 项实战硬数据赛前预期（近 {sample_n} 场历史 + 本场对抗折算）",
        "",
        "| " + " | ".join(str(r.get("label_zh") or "") for r in team_rows) + " |",
        "| " + " | ".join(":---:" for _ in team_rows) + " |",
        "| " + " | ".join(f"**{r.get('expected_str', '0')}**" for r in team_rows) + " |",
        "",
        "**预计首发与轮换球员 9 项实战预期明细**：",
        "",
        "| 球员 | 角色/时长 | " + " | ".join(str(c.get("label_zh") or "") for c in cols) + " |",
        "| :--- | :---: | " + " | ".join(":---:" for _ in cols) + " |",
    ]
    for p in players[:14]:
        exp = p.get("expected") or {}
        st_lbl = "首发" if p.get("is_starter") else "替补"
        vals = [
            _fmt_act(exp.get(str(c.get("key") or "")), 2 if c.get("key") in ("assists", "errors_led_shot") else 1)
            for c in cols
        ]
        out.append(
            f"| **{p.get('player_name')}**（{p.get('line_zh')}） | {st_lbl} {int(p.get('minutes') or 0)}' | "
            + " | ".join(vals)
            + " |"
        )
    return out


def _render_action_review_html(action_vm: Optional[Mapping[str, Any]]) -> str:
    if not action_vm or not action_vm.get("available") or not action_vm.get("is_review"):
        return ""
    team_rows = list(action_vm.get("team_rows") or [])
    players = list(action_vm.get("players") or [])
    cols = list(action_vm.get("action_columns") or [])

    t_trs: List[str] = []
    for r in team_rows:
        tone = str(r.get("tone") or "slate")
        d_col = "#059669" if tone == "green" else "#dc2626"
        t_trs.append(
            f"<tr><td><b>{escape(str(r.get('label_zh') or ''))}</b></td>"
            f"<td>{escape(str(r.get('expected_str') or '0'))}</td>"
            f"<td><b>{escape(str(r.get('actual_str') or '0'))}</b></td>"
            f"<td style='color:{d_col};font-weight:700'>{escape(str(r.get('delta_str') or '+0.0'))}</td></tr>"
        )

    ths = "".join(f"<th>{escape(str(c.get('label_zh') or ''))}</th>" for c in cols)
    p_trs: List[str] = []
    for p in players:
        act = p.get("actual") or {}
        exp = p.get("expected") or {}
        role_b = _pill("首发", "blue") if p.get("is_starter") else _pill("替补", "slate")
        tds = []
        for c in cols:
            k = str(c.get("key") or "")
            dig = 2 if k in ("assists", "errors_led_shot") else 1
            a_s = _fmt_act_int_or_1(act.get(k))
            e_s = _fmt_act(exp.get(k), dig)
            tds.append(f"<td><b>{a_s}</b> <span style='color:#64748b;font-size:10.5px'>({e_s})</span></td>")
        p_trs.append(
            f"<tr><td><b>{escape(str(p.get('player_name') or ''))}</b> "
            f"<span style='color:#64748b;font-size:11px'>({escape(str(p.get('line_zh') or ''))})</span> {role_b}</td>"
            f"<td>{int(p.get('minutes') or 0)}'</td>{''.join(tds)}</tr>"
        )

    return (
        "<div style='margin-top:14px'>"
        "<h3 style='margin:0 0 6px;font-size:13.5px;color:#0f172a'>⚽ 9 项核心实战数据复盘（全队预期 vs 实测 + 出场球员明细）</h3>"
        "<table class='sc-tbl'><thead><tr><th>实战数据</th><th>赛前预期</th><th>本场实测</th><th>实测 − 预期</th></tr></thead>"
        f"<tbody>{''.join(t_trs)}</tbody></table>"
        "<div style='overflow-x:auto;margin-top:10px'>"
        "<div style='font-size:11.5px;color:#475569;margin-bottom:4px'><b>出场球员 9 项实战数据明细</b>（格内格式：<b>本场实测</b> (赛前按出场时长折算预期)）</div>"
        f"<table class='sc-tbl'><thead><tr><th>球员</th><th>时长</th>{ths}</tr></thead>"
        f"<tbody>{''.join(p_trs)}</tbody></table></div>"
        "</div>"
    )


def _render_action_review_md(action_vm: Optional[Mapping[str, Any]]) -> List[str]:
    if not action_vm or not action_vm.get("available") or not action_vm.get("is_review"):
        return []
    team_rows = list(action_vm.get("team_rows") or [])
    players = list(action_vm.get("players") or [])
    cols = list(action_vm.get("action_columns") or [])
    out: List[str] = [
        "",
        "### ⚽ 9 项核心实战数据复盘（赛前预期 vs 本场实测）",
        "",
        "| 实战数据 | 赛前预期 | 本场实测 | 偏差（实测 − 预期） |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in team_rows:
        out.append(
            f"| **{r.get('label_zh')}** | {r.get('expected_str')} | **{r.get('actual_str')}** | `{r.get('delta_str')}` |"
        )
    out.extend(
        [
            "",
            "**出场球员 9 项实战明细（实测 / 预期）**：",
            "",
            "| 球员 | 角色/时长 | " + " | ".join(str(c.get("label_zh") or "") for c in cols) + " |",
            "| :--- | :---: | " + " | ".join(":---:" for _ in cols) + " |",
        ]
    )
    for p in players:
        act = p.get("actual") or {}
        exp = p.get("expected") or {}
        st_lbl = "首发" if p.get("is_starter") else "替补"
        cells = []
        for c in cols:
            k = str(c.get("key") or "")
            dig = 2 if k in ("assists", "errors_led_shot") else 1
            cells.append(f"**{_fmt_act_int_or_1(act.get(k))}** ({_fmt_act(exp.get(k), dig)})")
        out.append(
            f"| **{p.get('player_name')}**（{p.get('line_zh')}） | {st_lbl} {int(p.get('minutes') or 0)}' | "
            + " | ".join(cells)
            + " |"
        )
    return out


def render_broadcast_desk_html(desk: Optional[Mapping[str, Any]]) -> str:
    """Render the journalistic, scannable 8-step Pre-Match Broadcaster Desk (zero external CDN)."""
    if not desk or not desk.get("available"):
        return ""

    news = desk.get("news_lead") or {}
    media_overlay = list(desk.get("media_impact_overlay") or [])
    action_vm = desk.get("action_metrics") or {}
    s1 = desk.get("step1_coaches") or {}
    s2 = desk.get("step2_players") or {}
    s3 = desk.get("step3_schedule") or {}
    s4 = desk.get("step4_verified_intel") or {}
    s5 = desk.get("step5_lineups") or {}
    s6 = desk.get("step6_patterns") or {}
    s7 = desk.get("step7_watchlist") or {}
    s8 = desk.get("step8_storylines_and_outlook") or {}

    oc = s1.get("our_coach") or {}
    ac = s1.get("opp_coach") or {}

    # Top journalistic opening hero
    news_html = ""
    if news.get("headline") or news.get("paragraphs"):
        paras_html = "".join(
            f"<p class='bd-lead-p'>{escape(str(p))}</p>" for p in (news.get("paragraphs") or []) if str(p).strip()
        )
        news_html = (
            "<div class='bd-news-hero'>"
            f"<div class='bd-news-tag'>赛前新闻开麦 · 现场连线视角</div>"
            f"<div class='bd-news-hl'>{escape(str(news.get('headline') or ''))}</div>"
            f"{paras_html}"
            f"<div class='bd-news-foot'>{escape(str(news.get('boundary_note') or ''))}</div>"
            "</div>"
        )

    # Media & contextual news data-impact overlay
    overlay_html = ""
    if media_overlay:
        ov_trs = "".join(
            f"<tr><td>{_pill(str(m.get('source') or '背景'), 'amber' if m.get('kind') == 'MEDIA_INTEL' else 'slate')}</td>"
            f"<td><b>{escape(str(m.get('news_fact') or ''))}</b><div class='bd-note'>{escape(str(m.get('signal_zh') or ''))}</div></td>"
            f"<td style='color:#0f172a'>{escape(str(m.get('data_pull_zh') or ''))}</td></tr>"
            for m in media_overlay
        )
        overlay_html = (
            "<div class='bd-card' style='margin-top:10px;border-left:3px solid #f59e0b'>"
            f"<div class='bd-step'>📰 媒体与场外变量怎么拽偏真实数据 {_pill('不改算法基线 · 赛后逐条验真', 'amber')}</div>"
            "<table class='bd-tbl'><thead><tr><th>来源</th><th>赛前新闻与现实背景</th><th>可能把真实数据往哪边拽</th></tr></thead>"
            f"<tbody>{ov_trs}</tbody></table></div>"
        )

    # Step 2 player highlight lists
    our_p_lis = "".join(
        f"<li><b>{escape(str(x.get('role_tag') or ''))} · {escape(str(x.get('player_name') or ''))}</b>"
        f"（{escape(str(x.get('line_zh') or ''))}）：{escape(str(x.get('blurb') or ''))}</li>"
        for x in (s2.get("our_highlights") or [])
    )
    opp_p_lis = "".join(
        f"<li><b>{escape(str(x.get('role_tag') or ''))} · {escape(str(x.get('player_name') or ''))}</b>：{escape(str(x.get('blurb') or ''))}</li>"
        for x in (s2.get("opp_highlights") or [])
    ) or "<li>对手近场核心分布较平均，重点留意边路插上与反击第一点。</li>"

    # Step 3 schedule bullets
    sched_lis = "".join(f"<li>{escape(str(b))}</li>" for b in (s3.get("bullets") or []))
    rot_pct = int(round(float(s3.get("rotation_propensity") or 0.0) * 100))
    rot_tone = "red" if rot_pct >= 50 else ("amber" if rot_pct >= 30 else "green")

    # Step 4 verified intel
    if s4.get("has_intel"):
        intel_lis = "".join(
            f"<li>{_pill(str(n.get('source') or '已确认'), 'amber')} {escape(str(n.get('summary') or ''))}</li>"
            for n in (s4.get("notes") or [])
        )
        intel_body = f"<ul class='bd-ul'>{intel_lis}</ul><div class='bd-note'>{escape(str(s4.get('boundary_notice') or ''))}</div>"
    else:
        intel_body = f"<div class='bd-note'>{escape(str(s4.get('empty_notice') or ''))}</div>"

    # Step 5 lineups (dual XI side-by-side when rotation_propensity >= 0.40)
    proj_chips = " ".join(
        f"<span class='bd-chip'><b>{escape(str(r.get('slot') or ''))}</b> {escape(str(r.get('name') or ''))}</span>"
        for r in (s5.get("projected_xi") or [])
    )
    dual_html = ""
    if s5.get("show_dual_xi"):
        full_chips = " ".join(
            f"<span class='bd-chip bd-chip-muted'><b>{escape(str(r.get('slot') or ''))}</b> {escape(str(r.get('name') or ''))}</span>"
            for r in (s5.get("full_strength_xi") or [])
        )
        swap_items = "、".join(
            f"{escape(str(sw.get('slot_code') or ''))}({escape(str(sw.get('full_strength_player_name') or ''))} → {escape(str(sw.get('projected_player_name') or ''))})"
            for sw in (s5.get("rotation_swaps") or [])[:6]
        )
        dual_html = (
            "<div class='bd-subcard' style='margin-top:8px'>"
            f"<div class='bd-subttl'>全主力对照首发（若不留力）</div><div>{full_chips}</div>"
            f"<div class='bd-note' style='margin-top:5px'>预计轮换位：{swap_items or '按临场微调'}</div></div>"
        )
    unavail_our = "、".join(s5.get("our_unavailable") or []) or "暂无确认缺阵"
    unavail_opp = "、".join(s5.get("opp_unavailable") or []) or "暂无公开缺阵"

    # Step 7 watchlist tables (4 team + 4 player)
    def _wl_rows(items: List[Dict[str, Any]]) -> str:
        return "".join(
            f"<tr><td><b>{escape(str(it.get('target_label') or ''))}</b></td>"
            f"<td>{_pill(str(it.get('threshold_label') or ''), 'blue')}</td>"
            f"<td style='color:#475569'>{escape(str(it.get('why_watch') or ''))}</td></tr>"
            for it in items
        )

    # Step 8 probability bar & conditional branches
    w_p = float(s8.get("win_pct") or 0.0)
    d_p = float(s8.get("draw_pct") or 0.0)
    l_p = float(s8.get("loss_pct") or 0.0)
    branch_cards = "".join(
        f"<div class='bd-subcard'><div class='bd-subttl'>{escape(str(br.get('title') or ''))}</div>"
        f"<div class='bd-txt'>{escape(str(br.get('detail') or ''))}</div></div>"
        for br in (s8.get("branches") or [])[:3]
    )
    win_lis = "".join(f"<li>{escape(str(w))}</li>" for w in (s8.get("watch_windows") or [])[:3])
    story_lis = "".join(f"<li>{escape(str(st))}</li>" for st in (s8.get("storylines") or [])[:3])
    action_html = _render_action_preview_html(action_vm)

    return f"""
<section class="bd-desk" style="margin:14px 0 18px">
  <style>
    .bd-desk {{ background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; padding:16px 18px; }}
    .bd-h2 {{ margin:0 0 10px; font-size:17px; color:#0f172a; }}
    .bd-news-hero {{ background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#f8fafc; border-radius:10px; padding:14px 16px; border-left:4px solid #f59e0b; }}
    .bd-news-tag {{ font-size:11px; font-weight:700; letter-spacing:.04em; color:#fbbf24; margin-bottom:4px; }}
    .bd-news-hl {{ font-size:16px; font-weight:800; color:#ffffff; line-height:1.35; margin-bottom:8px; }}
    .bd-lead-p {{ margin:0 0 7px; font-size:12.5px; color:#e2e8f0; line-height:1.68; }}
    .bd-news-foot {{ font-size:11px; color:#94a3b8; margin-top:4px; border-top:1px solid #334155; padding-top:6px; }}
    .bd-kpi-grid {{ display:grid; grid-template-columns:repeat(9,1fr); gap:6px; margin-top:6px; }}
    @media (max-width:860px) {{ .bd-kpi-grid {{ grid-template-columns:repeat(3,1fr); }} }}
    .bd-kpi {{ background:#ffffff; border:1px solid #e2e8f0; border-radius:7px; padding:6px 4px; text-align:center; }}
    .bd-kpi-k {{ font-size:10.5px; color:#64748b; }}
    .bd-kpi-v {{ font-size:14px; font-weight:800; color:#0f172a; margin-top:2px; }}
    .bd-grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:10px; }}
    .bd-grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:8px; }}
    @media (max-width:860px) {{ .bd-grid2, .bd-grid3 {{ grid-template-columns:1fr; }} }}
    .bd-card {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px 13px; }}
    .bd-subcard {{ background:#ffffff; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px; }}
    .bd-step {{ font-size:12.5px; font-weight:700; color:#0f172a; margin-bottom:6px; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }}
    .bd-subttl {{ font-size:12px; font-weight:700; color:#1e293b; margin-bottom:4px; }}
    .bd-txt {{ font-size:12px; color:#334155; line-height:1.55; }}
    .bd-note {{ font-size:11.5px; color:#64748b; line-height:1.45; }}
    .bd-ul {{ margin:4px 0 0; padding-left:18px; font-size:12px; color:#334155; line-height:1.6; }}
    .bd-chip {{ display:inline-block; background:#eff6ff; color:#1e3a8a; border:1px solid #bfdbfe; border-radius:6px; padding:2px 7px; margin:2px 3px 2px 0; font-size:11.5px; }}
    .bd-chip-muted {{ background:#f1f5f9; color:#334155; border-color:#cbd5e1; }}
    .bd-tbl {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:4px; }}
    .bd-tbl th, .bd-tbl td {{ border-bottom:1px solid #e2e8f0; padding:5px 6px; text-align:left; vertical-align:top; }}
    .bd-tbl th {{ color:#475569; font-weight:600; background:#f1f5f9; }}
    .bd-probbar {{ display:flex; height:22px; border-radius:7px; overflow:hidden; font-size:11px; font-weight:700; color:#fff; margin:6px 0 8px; }}
  </style>
  <h2 class="bd-h2">🎙️ 赛前专业解说台（新闻开麦 + 8 步速览）</h2>
  {news_html}
  {overlay_html}

  <div class="bd-grid2">
    <div class="bd-card">
      <div class="bd-step">① 双方主帅风格 {_pill(f"{oc.get('primary_formation','—')} vs {ac.get('primary_formation','—')}", 'blue')}</div>
      <div class="bd-txt"><b>{escape(str(oc.get('team_name') or '我方'))}：</b>{escape(str(oc.get('one_line_takeaway') or ''))}</div>
      <div class="bd-txt" style="margin-top:5px"><b>{escape(str(ac.get('team_name') or '对手'))}：</b>{escape(str(ac.get('one_line_takeaway') or ''))}</div>
      <div class="bd-note" style="margin-top:6px">场面定调：{escape(str(s1.get('clash_zh') or ''))}</div>
    </div>

    <div class="bd-card">
      <div class="bd-step">③ 赛程与战意 {_pill(str(s3.get('posture_zh') or ''), rot_tone)}</div>
      <ul class="bd-ul">{sched_lis}</ul>
    </div>
  </div>

  <div class="bd-grid2">
    <div class="bd-card">
      <div class="bd-step">② 双方球员风格摘要</div>
      <div class="bd-subttl">{escape(str(s2.get('our_team') or '我方'))} 核心拼图</div>
      <ul class="bd-ul">{our_p_lis}</ul>
      <div class="bd-subttl" style="margin-top:7px">{escape(str(s2.get('opp_team') or '对手'))} 重点威胁</div>
      <ul class="bd-ul">{opp_p_lis}</ul>
    </div>

    <div class="bd-card">
      <div class="bd-step">④ 确认后的媒体 / 场外信息 {_pill('仅人工参考·绝不入模', 'amber')}</div>
      {intel_body}
      <div class="bd-step" style="margin-top:12px">⑥ 攻防套路核心判断 {_pill(f"攻防净值 {float(s6.get('overall_net_ev') or 0.0):+.2f}", 'green' if float(s6.get('overall_net_ev') or 0.0) >= 0 else 'red')}</div>
      <div class="bd-txt"><b>主打进攻：</b>{escape(str(s6.get('primary_attack_zh') or ''))}</div>
      <div class="bd-txt" style="margin-top:4px"><b>防守隐患：</b>{escape(str(s6.get('primary_defense_risk_zh') or ''))}</div>
      <div class="bd-note" style="margin-top:4px">（各攻防模式射门/射正/进球及阻断次数预期详见下方战术板块）</div>
    </div>
  </div>

  <div class="bd-card" style="margin-top:10px">
    <div class="bd-step">⑤ 双方阵型与首发预测 {_pill(f"预计 {s5.get('our_formation','—')} vs {s5.get('opp_formation','—')}", 'blue')} {_pill('双套首发对照' if s5.get('show_dual_xi') else '主推首发', 'amber' if s5.get('show_dual_xi') else 'slate')}</div>
    <div class="bd-subttl">主推预计首发（11人）</div>
    <div>{proj_chips or '<span class="bd-note">暂无首发推演</span>'}</div>
    {dual_html}
    <div class="bd-note" style="margin-top:6px"><b>我方确认缺阵：</b>{escape(unavail_our)} ｜ <b>对手缺阵：</b>{escape(unavail_opp)}</div>
  </div>

  <div class="bd-card" style="margin-top:10px">
    <div class="bd-step">⑦ 本场重点盯什么数据（赛后逐条对账的 8 把标尺）</div>
    <div class="bd-grid2" style="margin-top:4px">
      <div>
        <div class="bd-subttl">球队必盯 4 项</div>
        <table class="bd-tbl"><thead><tr><th>看什么</th><th>达标线</th><th>意义</th></tr></thead><tbody>{_wl_rows(list(s7.get('team_items') or []))}</tbody></table>
      </div>
      <div>
        <div class="bd-subttl">球员必盯 4 项</div>
        <table class="bd-tbl"><thead><tr><th>看谁</th><th>达标线</th><th>意义</th></tr></thead><tbody>{_wl_rows(list(s7.get('player_items') or []))}</tbody></table>
      </div>
    </div>
  </div>
  {action_html}

  <div class="bd-card" style="margin-top:10px">
    <div class="bd-step">⑧ 重要看点与赛况走势预测</div>
    <div class="bd-txt"><b>胜负风向：</b>{escape(str(s8.get('headline_verdict') or ''))}</div>
    <div class="bd-probbar">
      <div style="width:{w_p:.1f}%;background:#10b981;display:flex;align-items:center;justify-content:center">胜 {w_p:.0f}%</div>
      <div style="width:{d_p:.1f}%;background:#64748b;display:flex;align-items:center;justify-content:center">平 {d_p:.0f}%</div>
      <div style="width:{l_p:.1f}%;background:#ef4444;display:flex;align-items:center;justify-content:center">负 {l_p:.0f}%</div>
    </div>
    <div class="bd-grid3">{branch_cards}</div>
    <div class="bd-grid2" style="margin-top:8px">
      <div><div class="bd-subttl">开场三大看点</div><ul class="bd-ul">{story_lis}</ul></div>
      <div><div class="bd-subttl">关键观赛时间窗</div><ul class="bd-ul">{win_lis}</ul></div>
    </div>
  </div>
</section>
"""


def render_broadcast_desk_markdown(desk: Optional[Mapping[str, Any]]) -> str:
    """Render journalistic, human-readable 8-step Pre-Match Broadcaster Desk in Markdown."""
    if not desk or not desk.get("available"):
        return ""

    news = desk.get("news_lead") or {}
    media_overlay = list(desk.get("media_impact_overlay") or [])
    action_vm = desk.get("action_metrics") or {}
    s1 = desk.get("step1_coaches") or {}
    s2 = desk.get("step2_players") or {}
    s3 = desk.get("step3_schedule") or {}
    s4 = desk.get("step4_verified_intel") or {}
    s5 = desk.get("step5_lineups") or {}
    s6 = desk.get("step6_patterns") or {}
    s7 = desk.get("step7_watchlist") or {}
    s8 = desk.get("step8_storylines_and_outlook") or {}

    oc = s1.get("our_coach") or {}
    ac = s1.get("opp_coach") or {}

    lines: List[str] = ["## 🎙️ 赛前专业解说台（新闻开麦 + 8 步速览）", ""]

    if news.get("headline"):
        lines.append(f"### 📰 {news.get('headline')}")
        lines.append("")
    for p in (news.get("paragraphs") or []):
        if str(p).strip():
            lines.append(str(p))
            lines.append("")
    if news.get("boundary_note"):
        lines.append(f"> {news.get('boundary_note')}")
        lines.append("")

    if media_overlay:
        lines.extend(
            [
                "#### 场外 / 赛前新闻变量如何影响真实数据（不改底层评分，赛后验真）",
                "",
                "| 来源 | 赛前新闻与现实背景 | 可能把真实数据往哪边拽 |",
                "| :---: | :--- | :--- |",
            ]
        )
        for m in media_overlay:
            lines.append(
                f"| {m.get('source', '背景')} | **{m.get('news_fact', '')}**（{m.get('signal_zh', '')}） | {m.get('data_pull_zh', '')} |"
            )
        lines.append("")

    lines.extend(
        [
            "### ① 双方主帅风格",
            f"- **{oc.get('team_name', '我方')}**：{oc.get('one_line_takeaway', '')}",
            f"- **{ac.get('team_name', '对手')}**：{ac.get('one_line_takeaway', '')}",
            f"- **风格碰撞**：{s1.get('clash_zh', '')}",
            "",
            "### ② 双方球员风格摘要",
        ]
    )
    for x in (s2.get("our_highlights") or []):
        lines.append(f"- **{s2.get('our_team', '我方')} · {x.get('role_tag')}（{x.get('player_name')}）**：{x.get('blurb')}")
    for x in (s2.get("opp_highlights") or []):
        lines.append(f"- **{s2.get('opp_team', '对手')} · {x.get('role_tag')}（{x.get('player_name')}）**：{x.get('blurb')}")

    lines.extend(["", f"### ③ 赛程与战意（{s3.get('posture_zh', '')}）"])
    for b in (s3.get("bullets") or []):
        lines.append(f"- {b}")

    lines.extend(["", "### ④ 已确认的媒体 / 场外信息（仅人工参考，绝不入模）"])
    if s4.get("has_intel"):
        for n in (s4.get("notes") or []):
            lines.append(f"- 【{n.get('source', '已确认')}】{n.get('summary', '')}")
    else:
        lines.append(f"- {s4.get('empty_notice', '')}")

    proj_line = "、".join(f"{r.get('slot')}:{r.get('name')}" for r in (s5.get("projected_xi") or []))
    lines.extend(
        [
            "",
            f"### ⑤ 双方阵型与首发预测（预计 `{s5.get('our_formation', '—')}` vs `{s5.get('opp_formation', '—')}`）",
            f"- **主推预计首发**：{proj_line or '—'}",
        ]
    )
    if s5.get("show_dual_xi"):
        full_line = "、".join(f"{r.get('slot')}:{r.get('name')}" for r in (s5.get("full_strength_xi") or []))
        lines.append(f"- **全主力对照首发（若不留力）**：{full_line}")
    lines.append(f"- **缺阵情况**：我方（{'、'.join(s5.get('our_unavailable') or []) or '暂无'}）｜对手（{'、'.join(s5.get('opp_unavailable') or []) or '暂无'}）")

    lines.extend(
        [
            "",
            "### ⑥ 双方攻防模式核心判断",
            f"- **主打进攻**：{s6.get('primary_attack_zh', '')}",
            f"- **防守隐患**：{s6.get('primary_defense_risk_zh', '')}",
            "",
            "### ⑦ 本场重点盯什么数据（赛后逐条验账的 8 项指标）",
            "",
            "| 分类 | 盯防对象 | 赛前达标线 | 为什么看它 |",
            "| :---: | :--- | :---: | :--- |",
        ]
    )
    for it in list(s7.get("team_items") or []) + list(s7.get("player_items") or []):
        lines.append(f"| {it.get('scope_zh')} | **{it.get('target_label')}** | `{it.get('threshold_label')}` | {it.get('why_watch')} |")

    lines.extend(_render_action_preview_md(action_vm))

    lines.extend(
        [
            "",
            "### ⑧ 重要看点与赛况走势预测",
            f"- **胜负风向**：{s8.get('headline_verdict', '')}",
        ]
    )
    for br in (s8.get("branches") or [])[:3]:
        lines.append(f"- **{br.get('title')}**：{br.get('detail')}")
    lines.append("")
    return "\n".join(lines)


def render_post_match_scorecard_html(scorecard: Optional[Mapping[str, Any]]) -> str:
    """Render Post-Match Journalistic Recap + 6-Dim Audit + 9-Action Audit Card (zero CDN)."""
    if not scorecard or not scorecard.get("available"):
        return ""

    acc = float(scorecard.get("overall_accuracy_pct") or 0.0)
    acc_tone = "green" if acc >= 70.0 else ("amber" if acc >= 50.0 else "red")
    dims = list(scorecard.get("dimensions") or [])
    wl_rows = list(scorecard.get("watchlist_rows") or [])
    wl_sum = scorecard.get("watchlist_summary") or {}
    recap_lead = str(scorecard.get("news_recap_lead") or "").strip()
    media_audit = list(scorecard.get("media_overlay_audit") or [])
    action_audit_html = _render_action_review_html(scorecard.get("action_metrics_audit"))

    recap_html = ""
    if recap_lead:
        recap_html = (
            "<div class='sc-news-hero'>"
            "<div class='sc-news-tag'>赛后新闻解说定调</div>"
            f"<div class='sc-news-body'>{escape(recap_lead)}</div>"
            "</div>"
        )

    dim_cards = "".join(
        f"<div class='sc-card'>"
        f"<div class='sc-head'><span>{escape(str(d.get('title_zh') or ''))}</span>"
        f"{_pill(str(d.get('status_zh') or ''), _status_tone(str(d.get('status') or '')))}</div>"
        f"<div class='sc-note'>{escape(str(d.get('human_note') or ''))}</div></div>"
        for d in dims
    )

    wl_trs = "".join(
        f"<tr><td>{escape(str(r.get('scope_zh') or ''))}</td>"
        f"<td><b>{escape(str(r.get('label_zh') or ''))}</b></td>"
        f"<td>{escape(str(r.get('threshold_str') or ''))}</td>"
        f"<td>{escape(str(r.get('actual_str') or ''))}</td>"
        f"<td>{_pill(str(r.get('status_zh') or ''), _status_tone(str(r.get('status') or '')))}</td></tr>"
        for r in wl_rows
    )

    media_html = ""
    if media_audit:
        m_trs = "".join(
            f"<tr><td>{_pill(str(m.get('source') or '背景'), 'slate')}</td>"
            f"<td><b>{escape(str(m.get('news_fact') or ''))}</b></td>"
            f"<td style='color:#475569'>{escape(str(m.get('pre_pull') or ''))}</td>"
            f"<td>{_pill('已印证' if m.get('materialized') else '未显化', 'green' if m.get('materialized') else 'slate')} "
            f"{escape(str(m.get('post_verdict') or ''))}</td></tr>"
            for m in media_audit
        )
        media_html = (
            "<h3 style='margin:14px 0 4px;font-size:13px;color:#0f172a'>📰 赛前新闻 / 场外变量赛后验真</h3>"
            "<table class='sc-tbl'><thead><tr><th>来源</th><th>赛前背景</th><th>赛前预判数据影响</th><th>赛后实况验真</th></tr></thead>"
            f"<tbody>{m_trs}</tbody></table>"
        )

    return f"""
<section class="sc-wrap" style="margin:14px 0 18px">
  <style>
    .sc-wrap {{ background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; padding:16px 18px; }}
    .sc-news-hero {{ background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#f8fafc; border-radius:10px; padding:12px 15px; border-left:4px solid #10b981; margin-bottom:10px; }}
    .sc-news-tag {{ font-size:11px; font-weight:700; color:#34d399; margin-bottom:4px; }}
    .sc-news-body {{ font-size:13px; color:#f1f5f9; line-height:1.68; }}
    .sc-top {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:8px; }}
    .sc-grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:10px 0; }}
    @media (max-width:860px) {{ .sc-grid3 {{ grid-template-columns:1fr; }} }}
    .sc-card {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:9px; padding:10px 12px; }}
    .sc-head {{ display:flex; justify-content:space-between; align-items:center; font-size:12.5px; font-weight:700; color:#0f172a; margin-bottom:5px; }}
    .sc-note {{ font-size:12px; color:#334155; line-height:1.55; }}
    .sc-tbl {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:6px; }}
    .sc-tbl th, .sc-tbl td {{ border-bottom:1px solid #e2e8f0; padding:6px 7px; text-align:left; }}
    .sc-tbl th {{ background:#f1f5f9; color:#475569; font-weight:600; }}
  </style>
  <div class="sc-top">
    <h2 style="margin:0;font-size:17px;color:#0f172a">📋 赛后解说复盘与赛前预测逐项对账</h2>
    <div>{_pill(f'综合吻合度 {acc:.0f}%', acc_tone)} {_pill(str(scorecard.get('ledger_source_zh') or ''), 'slate')}</div>
  </div>
  {recap_html}
  <p style="font-size:12.5px;color:#1e293b;margin:4px 0 8px">{escape(str(scorecard.get('overall_takeaway') or ''))}</p>
  <div class="sc-grid3">{dim_cards}</div>
  <h3 style="margin:12px 0 4px;font-size:13px;color:#0f172a">赛前重点数据逐条兑现（达标 {int(wl_sum.get('hits') or 0)}/{int(wl_sum.get('evaluated') or 0)}）</h3>
  <table class="sc-tbl">
    <thead><tr><th>类</th><th>赛前盯防指标</th><th>赛前达标线</th><th>本场实况</th><th>结果</th></tr></thead>
    <tbody>{wl_trs}</tbody>
  </table>
  {media_html}
  {action_audit_html}
</section>
"""


def render_post_match_scorecard_markdown(scorecard: Optional[Mapping[str, Any]]) -> str:
    """Render concise Post-Match News Recap + 6-Dim Audit + 9-Action Audit in Markdown."""
    if not scorecard or not scorecard.get("available"):
        return ""

    acc = float(scorecard.get("overall_accuracy_pct") or 0.0)
    wl_sum = scorecard.get("watchlist_summary") or {}
    recap_lead = str(scorecard.get("news_recap_lead") or "").strip()
    media_audit = list(scorecard.get("media_overlay_audit") or [])

    lines: List[str] = [
        f"## 📋 赛后解说复盘与赛前预测逐项对账（综合吻合度 **{acc:.0f}%** · {scorecard.get('ledger_source_zh', '')}）",
        "",
    ]
    if recap_lead:
        lines.append(f"### 🎙️ 赛后新闻定调")
        lines.append("")
        lines.append(recap_lead)
        lines.append("")

    lines.extend(
        [
            f"> {scorecard.get('overall_takeaway', '')}",
            "",
            "| 核验项 | 结果 | 复盘结论 |",
            "| :--- | :---: | :--- |",
        ]
    )
    for d in (scorecard.get("dimensions") or []):
        lines.append(f"| **{d.get('title_zh')}** | {d.get('status_zh')} | {d.get('human_note')} |")

    wl_rows = list(scorecard.get("watchlist_rows") or [])
    if wl_rows:
        lines.extend(
            [
                "",
                f"### 赛前 8 项重点数据逐条兑现（达标 {int(wl_sum.get('hits') or 0)}/{int(wl_sum.get('evaluated') or 0)}）",
                "",
                "| 类 | 赛前盯防指标 | 赛前达标线 | 本场实况 | 结果 |",
                "| :---: | :--- | :---: | :--- | :---: |",
            ]
        )
        for r in wl_rows:
            lines.append(
                f"| {r.get('scope_zh')} | **{r.get('label_zh')}** | `{r.get('threshold_str')}` | {r.get('actual_str')} | {r.get('status_zh')} |"
            )

    if media_audit:
        lines.extend(
            [
                "",
                "### 📰 赛前新闻 / 场外变量赛后验真",
                "",
                "| 来源 | 赛前背景 | 赛前预判影响 | 赛后实况验真 |",
                "| :---: | :--- | :--- | :--- |",
            ]
        )
        for m in media_audit:
            tag = "✅ 已印证" if m.get("materialized") else "— 未显化"
            lines.append(
                f"| {m.get('source')} | **{m.get('news_fact')}** | {m.get('pre_pull')} | {tag}：{m.get('post_verdict')} |"
            )

    lines.extend(_render_action_review_md(scorecard.get("action_metrics_audit")))
    lines.append("")
    return "\n".join(lines)

