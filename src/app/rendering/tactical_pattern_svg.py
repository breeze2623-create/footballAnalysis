"""Zero-CDN inline SVG visualizations for Universal Tactical Patterns (V6.x L1_ADDITIVE).

Visual encoding invariants:
  - Green (#10b981) = positive / outperformance / primary threat
  - Red (#ef4444) = negative / underperformance / high-risk counter zone
  - Solid arrow = progression / passing flow proxy
  - Dashed arrow = off-ball decoy run / defensive line
  - Every chart carries explicit (n=...) and direct/proxy badge.
"""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Mapping, Sequence

from src.app.match_intel.pattern_viewmodel import CHANNEL_ZH_MAP, ZONE_ZH_MAP
from src.contracts.tactical_pattern_protocol import (
    CHANNELS_5,
    ZONES_4,
)


def _heat_color(share: float, is_risk: bool = False) -> str:
    t = max(0.0, min(1.0, share / 0.30))
    if is_risk:
        # Light slate -> crimson
        r = int(241 - (241 - 220) * t)
        g = int(245 - (245 - 38) * t)
        b = int(249 - (249 - 38) * t)
    else:
        # Light slate -> emerald
        r = int(241 - (241 - 16) * t)
        g = int(245 - (245 - 185) * t)
        b = int(249 - (249 - 129) * t)
    return f"rgb({r},{g},{b})"


def render_spatial_5x4_heatmap_svg(
    patterns_vm: Mapping[str, Any],
    *,
    width: int = 440,
    height: int = 290,
) -> str:
    """5-channel x 4-zone spatial heatmap + channel threat flow proxy arrows."""
    sp = patterns_vm.get("spatial_grid") or {}
    grid = sp.get("grid") or {}
    flows = sp.get("channel_flows") or []
    sample_n = int(patterns_vm.get("sample_n") or 0)
    mode_tag = str(sp.get("measurement_mode") or "proxy")
    badge = "实测" if mode_tag == "direct" else ("代理" if mode_tag == "proxy" else "缺失")

    ml, mt, cw, ch_h = 56, 44, 88, 38
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="tp-svg" style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px">',
        '<defs><marker id="tpArrowG" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#0f766e"/></marker></defs>',
        f'<text x="14" y="22" font-size="13" font-weight="700" fill="#0f172a">五通道 × 四纵区威胁热力图</text>',
        f'<text x="{width - 14}" y="22" font-size="10" text-anchor="end" fill="#64748b">n={sample_n}｜{escape(badge)}·通道流向为代理</text>',
    ]

    # Column headers (4 zones left -> right, attacking right)
    for zi, zn in enumerate(ZONES_4):
        cx = ml + zi * cw + cw / 2
        lines.append(f'<text x="{cx:.1f}" y="{mt - 8}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">{escape(ZONE_ZH_MAP.get(zn, zn))}</text>')

    # 5 rows (channels top -> bottom)
    for ci, ch_key in enumerate(CHANNELS_5):
        cy = mt + ci * ch_h
        lines.append(f'<text x="{ml - 8}" y="{cy + ch_h / 2 + 4:.1f}" font-size="10" font-weight="600" text-anchor="end" fill="#334155">{escape(CHANNEL_ZH_MAP.get(ch_key, ch_key))}</text>')
        for zi, zn in enumerate(ZONES_4):
            cx = ml + zi * cw
            cell = (grid.get(zn) or {}).get(ch_key) or {}
            sf = float(cell.get("share_for") or 0.0)
            xgf = float(cell.get("xg_for") or 0.0)
            sh_cnt = int(cell.get("shots_for") or 0)
            fill = _heat_color(sf, is_risk=False)
            txt_c = "#ffffff" if sf >= 0.17 else "#0f172a"
            lines.append(f'<rect x="{cx + 1:.1f}" y="{cy + 1:.1f}" width="{cw - 2:.1f}" height="{ch_h - 2:.1f}" rx="4" fill="{fill}" stroke="#cbd5e1" stroke-width="0.6"/>')
            lines.append(f'<text x="{cx + cw / 2:.1f}" y="{cy + 17:.1f}" font-size="10" font-weight="700" text-anchor="middle" fill="{txt_c}">{sf * 100:.0f}%</text>')
            lines.append(f'<text x="{cx + cw / 2:.1f}" y="{cy + 30:.1f}" font-size="8.5" text-anchor="middle" fill="{txt_c}">{xgf:.2f} xG / {sh_cnt}射</text>')

        # Channel threat flow arrow overlay (proxy)
        if ci < len(flows):
            fw = float(flows[ci].get("flow_weight_proxy") or 0.2)
            sw = max(1.0, min(4.2, fw * 11.0))
            ay = cy + ch_h - 4
            lines.append(
                f'<line x1="{ml + 10}" y1="{ay:.1f}" x2="{ml + 4 * cw - 12}" y2="{ay:.1f}" '
                f'stroke="#0f766e" stroke-opacity="0.45" stroke-width="{sw:.1f}" marker-end="url(#tpArrowG)"/>'
            )

    # Dashed defensive line indicator at Mid/Final3rd boundary
    lx = ml + 2 * cw
    lines.append(f'<line x1="{lx}" y1="{mt}" x2="{lx}" y2="{mt + 5 * ch_h}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{lx}" y="{mt + 5 * ch_h + 15}" font-size="9" text-anchor="middle" fill="#64748b">防线参考线（虚线）｜箭头粗细=通道威胁流向权重</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_tactical_board_2d_svg(
    patterns_vm: Mapping[str, Any],
    *,
    width: int = 440,
    height: int = 290,
) -> str:
    """2D tactical board using real projected XI role coordinates (solid=pass, dashed=decoy, red=risk)."""
    att = patterns_vm.get("primary_attack_pattern") or {}
    roles = att.get("roles") or []
    sample_n = int(att.get("sample_n") or patterns_vm.get("sample_n") or 0)
    title = str(att.get("label_zh") or "主干进攻套路")
    rest_code = str(att.get("rest_coupling_code") or "REST_DEF")

    px, py, pw, ph = 20, 40, width - 40, height - 66
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="tp-svg" style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px">',
        '<defs>'
        '<marker id="tbSolid" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#0f766e"/></marker>'
        '<marker id="tbDash" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#2563eb"/></marker>'
        '</defs>',
        f'<text x="14" y="22" font-size="13" font-weight="700" fill="#0f172a">2D 战术板：{escape(title)}</text>',
        f'<text x="{width - 14}" y="22" font-size="10" text-anchor="end" fill="#64748b">n={sample_n}｜扇区为概念层</text>',
        # Pitch base
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#ecfdf5" stroke="#10b981" stroke-width="1.2"/>',
        f'<line x1="{px + pw / 2:.1f}" y1="{py}" x2="{px + pw / 2:.1f}" y2="{py + ph}" stroke="#10b981" stroke-width="0.9" stroke-opacity="0.6"/>',
        f'<circle cx="{px + pw / 2:.1f}" cy="{py + ph / 2:.1f}" r="26" fill="none" stroke="#10b981" stroke-width="0.9" stroke-opacity="0.6"/>',
        f'<rect x="{px + pw - 56}" y="{py + ph * 0.22:.1f}" width="56" height="{ph * 0.56:.1f}" fill="none" stroke="#10b981" stroke-width="1"/>',
        # Conceptual blocking shadow sector & high-risk transition zone
        f'<path d="M {px + pw * 0.62:.1f} {py + ph * 0.5:.1f} L {px + pw * 0.88:.1f} {py + ph * 0.16:.1f} A 95 95 0 0 1 {px + pw * 0.88:.1f} {py + ph * 0.84:.1f} Z" fill="#64748b" fill-opacity="0.12"/>',
        f'<rect x="{px + pw * 0.24:.1f}" y="{py + ph * 0.25:.1f}" width="{pw * 0.20:.1f}" height="{ph * 0.50:.1f}" rx="4" fill="#ef4444" fill-opacity="0.10" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,2"/>',
        f'<text x="{px + pw * 0.34:.1f}" y="{py + ph * 0.25 - 4:.1f}" font-size="8.5" text-anchor="middle" fill="#b91c1c">高危转换区</text>',
    ]

    # Map roles to canvas coordinates
    pts: List[tuple[float, float, Mapping[str, Any]]] = []
    for r in roles[:5]:
        rx = max(0.08, min(0.92, float(r.get("pos_x") or 0.5)))
        ry = max(0.10, min(0.90, float(r.get("pos_y") or 0.5)))
        pts.append((px + rx * pw, py + ry * ph, r))

    # Draw progression solid arrows (0->2->3) and decoy dashed arrow (1->3)
    if len(pts) >= 4:
        x0, y0, _ = pts[0]
        x1, y1, _ = pts[1]
        x2, y2, _ = pts[2]
        x3, y3, _ = pts[3]
        lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0f766e" stroke-width="2" marker-end="url(#tbSolid)"/>')
        lines.append(f'<line x1="{x2:.1f}" y1="{y2:.1f}" x2="{x3:.1f}" y2="{y3:.1f}" stroke="#0f766e" stroke-width="2" marker-end="url(#tbSolid)"/>')
        lines.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x3:.1f}" y2="{y3 - 8:.1f}" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#tbDash)"/>')

    for cx, cy, r in pts:
        is_rest = bool(r.get("is_rest_role", False))
        fill_c = "#dc2626" if is_rest else "#0f172a"
        lbl = str(r.get("role_label") or "")[:4]
        nm = str(r.get("player_name") or "—").split()[-1][:8]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{fill_c}" stroke="#ffffff" stroke-width="1.6"/>')
        lines.append(f'<text x="{cx:.1f}" y="{cy + 3:.1f}" font-size="7.5" font-weight="700" text-anchor="middle" fill="#ffffff">{escape(str(r.get("slot_code") or "")[:3])}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{cy + 22:.1f}" font-size="8.5" font-weight="600" text-anchor="middle" fill="#0f172a">{escape(nm)}({escape(lbl)})</text>')

    lines.append(f'<text x="14" y="{height - 8}" font-size="9" fill="#64748b">实线=推进/传球｜虚线=无球牵制｜红点=剩余防守({escape(rest_code)})</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_timeline_momentum_svg(
    patterns_vm: Mapping[str, Any],
    *,
    width: int = 440,
    height: int = 230,
) -> str:
    """Bidirectional momentum waveform with real goal/sub/card markers & dynamic phase bands."""
    tl = patterns_vm.get("timeline") or {}
    bins = list(tl.get("bins_start_min") or list(range(0, 90, 5)))
    vals = list(tl.get("momentum_proxy") or [0.0 for _ in bins])
    markers = list(tl.get("markers") or [])
    phases = list(tl.get("phases") or [])
    badge = str(tl.get("mode_badge_zh") or "代理")

    ml, mr, mt, mb = 36, 16, 40, 34
    cw = width - ml - mr
    ch = height - mt - mb
    mid_y = mt + ch / 2.0
    max_t = max(float(bins[-1] + 5) if bins else 90.0, 90.0)

    def _tx(minute: float) -> float:
        return ml + (max(0.0, min(max_t, minute)) / max_t) * cw

    phase_colors = {"OPENING": "#e0f2fe", "CONTESTED": "#f8fafc", "SUB_SHIFT": "#fef3c7", "FATIGUE_CRITICAL": "#fee2e2", "CLOSING": "#ede9fe"}
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="tp-svg" style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px">',
        f'<text x="14" y="22" font-size="13" font-weight="700" fill="#0f172a">比赛时间轴动量与模式切换</text>',
        f'<text x="{width - 14}" y="22" font-size="10" text-anchor="end" fill="#64748b">动量曲线({escape(badge)})</text>',
    ]

    for ph in phases:
        x0, x1 = _tx(float(ph.get("start_min") or 0.0)), _tx(float(ph.get("end_min") or 90.0))
        pc = phase_colors.get(str(ph.get("phase_label") or ""), "#f8fafc")
        lines.append(f'<rect x="{x0:.1f}" y="{mt}" width="{max(1.0, x1 - x0):.1f}" height="{ch}" fill="{pc}" fill-opacity="0.7"/>')
        if x1 - x0 >= 40:
            lines.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{mt + 12}" font-size="8.5" text-anchor="middle" fill="#475569">{escape(str(ph.get("phase_zh") or ""))}</text>')

    lines.append(f'<line x1="{ml}" y1="{mid_y:.1f}" x2="{ml + cw}" y2="{mid_y:.1f}" stroke="#64748b" stroke-width="1"/>')

    bw = max(4.0, (cw / max(len(bins), 1)) - 2.0)
    for b0, v in zip(bins, vals):
        vf = max(-1.5, min(1.5, float(v)))
        bh = abs(vf) / 1.5 * (ch * 0.42)
        bx = _tx(float(b0)) + 1.0
        by = mid_y - bh if vf >= 0 else mid_y
        bc = "#10b981" if vf >= 0 else "#ef4444"
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" rx="1.5" fill="{bc}" fill-opacity="0.82"/>')

    for mk in markers[:14]:
        mx = _tx(float(mk.get("minute") or 0.0))
        et = str(mk.get("event_type") or "")
        if "GOAL" in et:
            lc, sym = "#059669", "⚽"
        elif "RED" in et:
            lc, sym = "#dc2626", "🟥"
        elif "SUB" in et:
            lc, sym = "#2563eb", "⇄"
        else:
            lc, sym = "#d97706", "•"
        lines.append(f'<line x1="{mx:.1f}" y1="{mt}" x2="{mx:.1f}" y2="{mt + ch}" stroke="{lc}" stroke-width="1" stroke-dasharray="3,2"/>')
        lines.append(f'<text x="{mx:.1f}" y="{mt - 3}" font-size="8.5" text-anchor="middle" fill="{lc}">{sym}</text>')

    for tick in (0, 15, 30, 45, 60, 75, 90):
        tx = _tx(float(tick))
        lines.append(f'<text x="{tx:.1f}" y="{height - 12}" font-size="9" text-anchor="middle" fill="#64748b">{tick}\'</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_pattern_net_ev_dumbbell_svg(
    patterns_vm: Mapping[str, Any],
    *,
    width: int = 440,
    height: int = 230,
) -> str:
    """Preview: Net EV diverging bars; Review: Expected vs Actual Process/Result dumbbell chart."""
    is_review = str(patterns_vm.get("mode") or "preview") == "review" and bool(patterns_vm.get("dual_track_rows"))
    rows: Sequence[Mapping[str, Any]] = (
        patterns_vm.get("dual_track_rows")[:8]
        if is_review
        else ((patterns_vm.get("attack_patterns") or []) + (patterns_vm.get("defense_patterns") or []))[:8]
    )
    ml, mr, mt, mb = 104, 24, 40, 26
    cw = width - ml - mr
    ch = height - mt - mb
    title = "赛前预期 vs 赛后实际（哑铃图）" if is_review else "主干模式 Net EV 净值对比"

    max_abs = 0.25
    for r in rows:
        if is_review:
            max_abs = max(max_abs, abs(float(r.get("expected_net_ev") or 0.0)), abs(float(r.get("actual_result_value") or 0.0)), abs(float(r.get("actual_process_value") or 0.0)))
        else:
            max_abs = max(max_abs, abs(float(r.get("net_ev") or 0.0)))
    max_abs = max_abs * 1.18

    def _vx(v: float) -> float:
        return ml + ((v + max_abs) / (2.0 * max_abs)) * cw

    zero_x = _vx(0.0)
    row_h = ch / max(len(rows), 1)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="tp-svg" style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px">',
        f'<text x="14" y="22" font-size="13" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="{width - 14}" y="22" font-size="10" text-anchor="end" fill="#64748b">绿=正向｜红=负向｜括号为样本量</text>',
        f'<line x1="{zero_x:.1f}" y1="{mt}" x2="{zero_x:.1f}" y2="{mt + ch}" stroke="#64748b" stroke-width="1"/>',
    ]

    for i, r in enumerate(rows):
        cy = mt + i * row_h + row_h / 2.0
        lbl = f"{r.get('label_zh', '')}(n={int(r.get('sample_n') or 0)})"
        lines.append(f'<text x="{ml - 6}" y="{cy + 3.5:.1f}" font-size="9" text-anchor="end" fill="#334155">{escape(lbl)}</text>')
        if is_review:
            ev = float(r.get("expected_net_ev") or 0.0)
            rv = float(r.get("actual_result_value") or 0.0)
            x_e, x_r = _vx(ev), _vx(rv)
            col = "#10b981" if rv >= ev else "#ef4444"
            lines.append(f'<line x1="{x_e:.1f}" y1="{cy:.1f}" x2="{x_r:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.2"/>')
            lines.append(f'<circle cx="{x_e:.1f}" cy="{cy:.1f}" r="3.5" fill="#ffffff" stroke="#334155" stroke-width="1.3"/>')
            lines.append(f'<circle cx="{x_r:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>')
        else:
            v = float(r.get("net_ev") or 0.0)
            xv = _vx(v)
            col = "#10b981" if v >= 0 else "#ef4444"
            bx, bw = (zero_x, xv - zero_x) if v >= 0 else (xv, zero_x - xv)
            lines.append(f'<rect x="{bx:.1f}" y="{cy - row_h * 0.28:.1f}" width="{max(2.0, bw):.1f}" height="{row_h * 0.56:.1f}" rx="2" fill="{col}" fill-opacity="0.85"/>')
            lines.append(f'<text x="{xv + (4 if v >= 0 else -4):.1f}" y="{cy + 3:.1f}" font-size="8.5" text-anchor="{"start" if v >= 0 else "end"}" fill="{col}">{v:+.2f}</text>')

    lines.append("</svg>")
    return "\n".join(lines)
