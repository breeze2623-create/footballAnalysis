from __future__ import annotations

from html import escape
import math
from typing import Any, Dict, List, Optional, Tuple

from src.app.rendering.label_layout import (
    compute_quadrant_bounds,
    get_quadrant_y_score,
    place_non_overlapping_labels,
    select_quadrant_players,
    short_quadrant_label,
)
from src.app.rendering.theme import (
    FONT_STACK,
    LIGHT_COLORS,
    STYLE_MAP,
    TIER_COLORS,
    fmt_divergence_code_zh,
    fmt_effort_channel_zh,
    fmt_radar_axis_zh,
    fmt_role_zh,
)
from src.contracts.radar_protocol import ROLE_PRIMARY_WEIGHTS


def _polar_xy(cx: float, cy: float, radius: float, idx: int, total: int) -> Tuple[float, float]:
    angle = -math.pi / 2.0 + (2.0 * math.pi * idx / max(total, 1))
    return cx + radius * math.cos(angle), cy + radius * math.sin(angle)


def render_radar_svg(
    title: str,
    subtitle: str,
    axes: List[Dict[str, Any]],
    series: List[Dict[str, Any]],
    width: int = 720,
    height: int = 560,
) -> str:
    """Zero-dependency pure-SVG radar chart generator with crisp CJK/English typography."""
    n = len(axes)
    cx = width / 2.0
    cy = 278.0
    max_r = 165.0
    inner_r = 20.0

    def _score_r(val: float) -> float:
        clamped = max(0.0, min(100.0, float(val)))
        return inner_r + (clamped / 100.0) * (max_r - inner_r)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        f'<style>text {{ font-family: {FONT_STACK}; }}</style>',
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{cx}" y="32" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{cx}" y="53" text-anchor="middle" font-size="12" fill="#475569">{escape(subtitle)}</text>',
    ]

    for ring in (0, 20, 40, 60, 80, 100):
        r = _score_r(ring)
        pts = " ".join(f"{_polar_xy(cx, cy, r, i, n)[0]:.1f},{_polar_xy(cx, cy, r, i, n)[1]:.1f}" for i in range(n))
        stroke_c = "#CBD5E1" if ring == 100 else ("#E2E8F0" if ring > 0 else "#CBD5E1")
        sw = 1.3 if ring == 100 else (0.9 if ring > 0 else 0.8)
        dash = ' stroke-dasharray="2,2"' if ring == 0 else ""
        parts.append(f'<polygon points="{pts}" fill="none" stroke="{stroke_c}" stroke-width="{sw}"{dash}/>')
        if ring > 0:
            parts.append(f'<text x="{cx + 4:.1f}" y="{cy - r + 11:.1f}" font-size="9.5" fill="#94A3B8">{ring}</text>')

    for i, ax in enumerate(axes):
        x_start, y_start = _polar_xy(cx, cy, inner_r, i, n)
        x_end, y_end = _polar_xy(cx, cy, max_r, i, n)
        parts.append(f'<line x1="{x_start:.1f}" y1="{y_start:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#E2E8F0" stroke-width="1"/>')

        lx, ly = _polar_xy(cx, cy, max_r + 24.0, i, n)
        cos_a = (x_end - cx) / max(max_r, 1.0)
        sin_a = (y_end - cy) / max(max_r, 1.0)
        anchor = "middle" if abs(cos_a) < 0.18 else ("start" if cos_a > 0 else "end")
        dy_zh = -4 if sin_a < -0.5 else (8 if sin_a > 0.5 else 0)
        label_zh = ax.get("label_zh", ax.get("key", ""))
        label_en = ax.get("label_en", "")
        parts.append(
            f'<text x="{lx:.1f}" y="{ly + dy_zh:.1f}" text-anchor="{anchor}" font-size="12" font-weight="600" fill="#1E293B">{escape(str(label_zh))}</text>'
        )
        if label_en:
            parts.append(
                f'<text x="{lx:.1f}" y="{ly + dy_zh + 14:.1f}" text-anchor="{anchor}" font-size="10" fill="#64748B">{escape(str(label_en))}</text>'
            )

    for s_idx, s in enumerate(series):
        vals = s.get("values", [])
        if len(vals) != n:
            continue
        st = STYLE_MAP.get(s.get("style", f"player_{s_idx % 5}"), STYLE_MAP["actual"])
        coords = [_polar_xy(cx, cy, _score_r(float(v)), i, n) for i, v in enumerate(vals)]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(
            f'<polygon points="{pts}" fill="{st["fill"]}" fill-opacity="{st["fill_opacity"]}" '
            f'stroke="{st["stroke"]}" stroke-width="{st["width"]}" stroke-linejoin="round"{dash_attr}/>'
        )
        if st["marker"] == "circle":
            for x, y in coords:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="2"/>')
        elif st["marker"] == "diamond":
            for x, y in coords:
                d_pts = f"{x:.1f},{y-4.5:.1f} {x+4.5:.1f},{y:.1f} {x:.1f},{y+4.5:.1f} {x-4.5:.1f},{y:.1f}"
                parts.append(f'<polygon points="{d_pts}" fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="2"/>')

    if series:
        leg_y_start = 488.0
        cols = max(2 if len(series) > 3 else len(series), 1)
        col_w = (width - 80.0) / cols
        for idx, s in enumerate(series):
            st = STYLE_MAP.get(s.get("style", f"player_{idx % 5}"), STYLE_MAP["actual"])
            r_idx, c_idx = idx // cols, idx % cols
            x0 = 46.0 + c_idx * col_w
            y0 = leg_y_start + r_idx * 24.0
            dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            parts.append(
                f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0 + 22:.1f}" y2="{y0:.1f}" '
                f'stroke="{st["stroke"]}" stroke-width="{st["width"]}"{dash_attr}/>'
            )
            if st["marker"] == "circle":
                parts.append(f'<circle cx="{x0 + 11:.1f}" cy="{y0:.1f}" r="3.2" fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="1.8"/>')
            elif st["marker"] == "diamond":
                parts.append(
                    f'<polygon points="{x0+11:.1f},{y0-3.8:.1f} {x0+14.8:.1f},{y0:.1f} {x0+11:.1f},{y0+3.8:.1f} {x0+7.2:.1f},{y0:.1f}" '
                    f'fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="1.8"/>'
                )
            parts.append(
                f'<text x="{x0 + 29:.1f}" y="{y0 + 4:.1f}" font-size="11.5" fill="#1E293B">{escape(str(s["name"]))}</text>'
            )
    else:
        parts.append(f'<text x="{cx}" y="{cy}" text-anchor="middle" font-size="13" fill="#94A3B8">暂无可绘制数据</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_workload_svg(title: str, subtitle: str, workload: List[Dict[str, Any]], max_items: int = 16) -> str:
    """Pure-SVG horizontal workload traffic-light chart for Engine 2 14-day minutes."""
    items = workload[:max_items]
    width = 760
    row_h = 26
    top_pad, bot_pad = 78, 44
    height = max(220, top_pad + len(items) * row_h + bot_pad)
    left_pad, right_pad = 175, 90
    plot_w = width - left_pad - right_pad
    max_mins = max([420] + [int(x.get("mins_14d", 0)) + 30 for x in items])

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-size="17" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="50" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    for thresh, color, lbl in ((225, "#D97706", "225m 黄灯警戒"), (315, "#DC2626", "315m 红灯高危")):
        tx = left_pad + plot_w * (thresh / max_mins)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top_pad - 12}" x2="{tx:.1f}" y2="{height - bot_pad + 4}" '
            f'stroke="{color}" stroke-width="1.3" stroke-dasharray="5,4"/>'
        )
        parts.append(f'<text x="{tx:.1f}" y="{top_pad - 16}" text-anchor="middle" font-size="10" font-weight="600" fill="{color}">{lbl}</text>')

    for idx, item in enumerate(items):
        y = top_pad + idx * row_h
        mins = int(item.get("mins_14d", 0))
        games = int(item.get("games_14d", 0))
        line = str(item.get("line", ""))
        color = LIGHT_COLORS.get(item.get("load_light", "GREEN_OK"), "#16A34A")
        bar_w = max(2.0, plot_w * (mins / max_mins))
        label = f"[{line}] {item.get('player_name', '')}"
        parts.append(f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" fill="#1E293B">{escape(label)}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y + 4}" width="{plot_w}" height="16" rx="4" fill="#F1F5F9"/>')
        parts.append(f'<rect x="{left_pad}" y="{y + 4}" width="{bar_w:.1f}" height="16" rx="4" fill="{color}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{left_pad + bar_w + 8:.1f}" y="{y + 15}" font-size="11" font-weight="600" fill="{color}">{mins}m ({games}场)</text>')

    if not items:
        parts.append(f'<text x="{width/2:.1f}" y="{height/2:.1f}" text-anchor="middle" font-size="13" fill="#94A3B8">过去14天无出场负荷记录</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_readiness_quadrant_svg(
    title: str,
    subtitle: str,
    players: List[Dict[str, Any]],
    width: int = 760,
    height: int = 470,
) -> str:
    """Pure SVG 4-quadrant scatter plot: X=Physiological Freshness vs Y=Individual Athletic Trend."""
    pad_l, pad_r, pad_t, pad_b = 64, 30, 68, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    shown = select_quadrant_players(players, max_n=16)
    x_min, x_max, y_min, y_max = compute_quadrant_bounds(shown)

    def sx(v: float) -> float:
        r = max(0.0, min(1.0, (float(v) - x_min) / max(x_max - x_min, 1.0)))
        return pad_l + r * plot_w

    def sy(v: float) -> float:
        r = max(0.0, min(1.0, (float(v) - y_min) / max(y_max - y_min, 1.0)))
        return pad_t + (1.0 - r) * plot_h

    x_cut = sx(68.0)
    y_cut_l = sy(65.0)
    y_cut_r = sy(60.0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="100%" height="100%" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="27" text-anchor="middle" font-family={FONT_STACK} font-size="15.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="47" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" fill="#64748B">{escape(subtitle)}</text>',
        f'<rect x="{x_cut:.1f}" y="{pad_t}" width="{pad_l + plot_w - x_cut:.1f}" height="{y_cut_r - pad_t:.1f}" fill="#F0FDF4"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{x_cut - pad_l:.1f}" height="{y_cut_l - pad_t:.1f}" fill="#FFFBEB"/>',
        f'<rect x="{pad_l}" y="{y_cut_l:.1f}" width="{x_cut - pad_l:.1f}" height="{pad_t + plot_h - y_cut_l:.1f}" fill="#FEF2F2"/>',
        f'<rect x="{x_cut:.1f}" y="{y_cut_r:.1f}" width="{pad_l + plot_w - x_cut:.1f}" height="{pad_t + plot_h - y_cut_r:.1f}" fill="#FFF7ED"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#CBD5E1" stroke-width="1"/>',
        f'<line x1="{x_cut:.1f}" y1="{pad_t}" x2="{x_cut:.1f}" y2="{pad_t + plot_h}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        f'<line x1="{pad_l}" y1="{y_cut_l:.1f}" x2="{x_cut:.1f}" y2="{y_cut_l:.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        f'<line x1="{x_cut:.1f}" y1="{y_cut_r:.1f}" x2="{pad_l + plot_w}" y2="{y_cut_r:.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        f'<text x="{pad_l + plot_w - 8}" y="{pad_t + 16}" text-anchor="end" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#15803D">体能预期充沛（可打满90m｜↗为反弹豁免）</text>',
        f'<text x="{pad_l + 8}" y="{pad_t + 16}" text-anchor="start" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#B45309">负荷逼近上限（建议60-65m保护）</text>',
        f'<text x="{pad_l + 8}" y="{pad_t + plot_h - 8}" text-anchor="start" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#B91C1C">体能预期下调·透支高危（建议轮休）</text>',
        f'<text x="{pad_l + plot_w - 8}" y="{pad_t + plot_h - 8}" text-anchor="end" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#C2410C">负荷充沛但跑动预期偏低（赛前核实）</text>',
    ]

    x_ticks = sorted({int(x_min), 68, 100} | {v for v in range(20, 101, 10) if x_min <= v <= x_max and abs(v - 68) >= 5})
    for xv in x_ticks:
        parts.append(f'<text x="{sx(xv):.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-family={FONT_STACK} font-size="10" fill="#64748B">{xv}</text>')
    y_ticks = sorted({int(y_min), 60, 65, int(y_max)} | {v for v in range(20, 101, 10) if y_min <= v <= y_max and abs(v - 65) >= 4 and abs(v - 60) >= 4})
    for yv in y_ticks:
        parts.append(f'<text x="{pad_l - 8}" y="{sy(yv) + 3.5:.1f}" text-anchor="end" font-family={FONT_STACK} font-size="10" fill="#64748B">{yv}</text>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" font-weight="600" fill="#334155">当前生理负荷充沛度 / 余量（0–100，越靠右储备越充沛 →）</text>')
    parts.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">下轮场景化体能预期（0–100，越靠上预期越稳健 →）</text>')

    pts = [(sx(p["physiological_freshness"]), sy(get_quadrant_y_score(p)), short_quadrant_label(p)) for p in shown]
    placements = place_non_overlapping_labels(pts, pad_l, pad_t, pad_l + plot_w, pad_t + plot_h, char_w=5.8, lbl_h=12.5)

    for p, (px, py, lbl), (lx, ly, anchor, needs_leader) in zip(shown, pts, placements):
        if needs_leader:
            parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{lx:.1f}" y2="{ly - 3.0:.1f}" stroke="#94A3B8" stroke-width="0.9" stroke-opacity="0.75"/>')
    for p, (px, py, lbl), (lx, ly, anchor, _) in zip(shown, pts, placements):
        col = TIER_COLORS.get(p.get("risk_tier", "GREEN_READY"), "#2563EB")
        rad = 6.5 if p.get("risk_tier") != "GREEN_READY" else 5.0
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" fill-opacity="0.9" stroke="#FFFFFF" stroke-width="1.3"/>')
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family={FONT_STACK} font-size="9.5" font-weight="600" fill="#1E293B">{escape(lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_scoreline_forecast_svg(
    title: str,
    subtitle: str,
    our_team: str,
    opp_team: str,
    scoreline_forecast: Dict[str, Any],
    width: int = 780,
    height: int = 430,
) -> str:
    """
    Pure-SVG Pre-Match Scoreline Probability Matrix (5x5 heatmap) + W/D/L stacked bar + Top-6 scorelines.
    """
    op = scoreline_forecast.get("outcome_probs") or {}
    mk = scoreline_forecast.get("markets") or {}
    mat = scoreline_forecast.get("matrix_5x5") or [[0.0] * 5 for _ in range(5)]
    labels = scoreline_forecast.get("matrix_labels") or ["0", "1", "2", "3", "4+"]
    top6 = scoreline_forecast.get("top_scorelines") or []
    top3_coords = {(int(s["goals_for"]), int(s["goals_against"])) for s in top6[:3]}

    max_cell = max((max(row) for row in mat), default=0.15)
    max_cell = max(max_cell, 0.05)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Left panel: 5x5 Scoreline Heatmap
    gx0, gy0 = 76.0, 102.0
    cell = 52.0
    parts.append(f'<text x="{gx0 + 2.5*cell:.1f}" y="76" text-anchor="middle" font-size="12" font-weight="700" fill="#1E293B">比分联合概率矩阵 ({escape(our_team)} 竖轴 vs {escape(opp_team)} 横轴)</text>')
    for j, lbl in enumerate(labels):
        parts.append(f'<text x="{gx0 + (j + 0.5)*cell:.1f}" y="{gy0 - 8:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">{escape(lbl)}球</text>')
    for i, lbl in enumerate(labels):
        parts.append(f'<text x="{gx0 - 10:.1f}" y="{gy0 + (i + 0.5)*cell + 4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#475569">{escape(lbl)}球</text>')

    for i in range(5):
        for j in range(5):
            p = float(mat[i][j])
            intensity = min(1.0, p / max_cell)
            # Color tint by outcome: Win = blue/teal, Draw = slate, Loss = red
            if i > j:
                r_c = int(239 - intensity * 202)
                g_c = int(246 - intensity * 147)
                b_c = int(255 - intensity * 20)
            elif i == j:
                r_c = int(241 - intensity * 125)
                g_c = int(245 - intensity * 115)
                b_c = int(249 - intensity * 95)
            else:
                r_c = int(254 - intensity * 34)
                g_c = int(242 - intensity * 190)
                b_c = int(242 - intensity * 190)
            fill_hex = f"#{max(0, min(255, r_c)):02X}{max(0, min(255, g_c)):02X}{max(0, min(255, b_c)):02X}"
            txt_col = "#FFFFFF" if intensity >= 0.62 else "#0F172A"
            is_top3 = (i, j) in top3_coords
            stroke_c = "#1D4ED8" if (is_top3 and i > j) else ("#B91C1C" if (is_top3 and i < j) else ("#334155" if is_top3 else "#FFFFFF"))
            sw = 2.2 if is_top3 else 1.2
            x = gx0 + j * cell
            y = gy0 + i * cell
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell-2:.1f}" height="{cell-2:.1f}" rx="5" fill="{fill_hex}" stroke="{stroke_c}" stroke-width="{sw}"/>')
            parts.append(f'<text x="{x + (cell-2)/2:.1f}" y="{y + (cell-2)/2 + 4:.1f}" text-anchor="middle" font-size="11" font-weight="{"700" if is_top3 else "500"}" fill="{txt_col}">{p*100:.1f}%</text>')

    parts.append(f'<text x="{gx0 + 2.5*cell:.1f}" y="{gy0 + 5*cell + 18:.1f}" text-anchor="middle" font-size="10" fill="#64748B">粗框为 Top-3 最热比分｜蓝=我胜 · 灰=平 · 红=我负</text>')

    # Right panel: W/D/L Stacked Bar + Top-6 Scorelines + Market Chips
    rx0 = 382.0
    rw = width - rx0 - 28.0
    parts.append(f'<text x="{rx0:.1f}" y="76" font-size="12" font-weight="700" fill="#1E293B">胜 / 平 / 负概率分布 (W / D / L)</text>')
    wp, dp, lp = float(op.get("win_pct", 33.3)), float(op.get("draw_pct", 33.3)), float(op.get("loss_pct", 33.4))
    ww = rw * (wp / 100.0)
    dw = rw * (dp / 100.0)
    lw = max(0.0, rw - ww - dw)
    by = 88.0
    bh = 28.0
    parts.append(f'<rect x="{rx0:.1f}" y="{by:.1f}" width="{ww:.1f}" height="{bh}" rx="4" fill="#16A34A"/>')
    parts.append(f'<rect x="{rx0 + ww:.1f}" y="{by:.1f}" width="{dw:.1f}" height="{bh}" fill="#64748B"/>')
    parts.append(f'<rect x="{rx0 + ww + dw:.1f}" y="{by:.1f}" width="{lw:.1f}" height="{bh}" rx="4" fill="#DC2626"/>')
    if wp >= 14:
        parts.append(f'<text x="{rx0 + ww/2:.1f}" y="{by + 18:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">胜 {wp:.1f}%</text>')
    if dp >= 14:
        parts.append(f'<text x="{rx0 + ww + dw/2:.1f}" y="{by + 18:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">平 {dp:.1f}%</text>')
    if lp >= 14:
        parts.append(f'<text x="{rx0 + ww + dw + lw/2:.1f}" y="{by + 18:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">负 {lp:.1f}%</text>')
    parts.append(f'<text x="{rx0:.1f}" y="{by + 44:.1f}" font-size="10.5" fill="#475569">我胜 {wp:.1f}% ｜ 平局 {dp:.1f}% ｜ 对手胜 {lp:.1f}%</text>')

    # Top-6 Scorelines horizontal bars
    ty0 = 158.0
    parts.append(f'<text x="{rx0:.1f}" y="{ty0:.1f}" font-size="12" font-weight="700" fill="#1E293B">Top-6 最可能比分</text>')
    bar_x0 = rx0 + 56.0
    bar_max_w = rw - 110.0
    max_p6 = max((float(s["prob_pct"]) for s in top6), default=15.0)
    max_p6 = max(max_p6, 5.0)
    out_colors = {"W": "#2563EB", "D": "#64748B", "L": "#DC2626"}
    for idx, s in enumerate(top6[:6]):
        y = ty0 + 14.0 + idx * 28.0
        col = out_colors.get(s.get("outcome", "D"), "#64748B")
        bw = max(4.0, bar_max_w * (float(s["prob_pct"]) / max_p6))
        parts.append(f'<text x="{rx0 + 46:.1f}" y="{y + 13:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#0F172A">{escape(str(s["score"]))}</text>')
        parts.append(f'<rect x="{bar_x0:.1f}" y="{y + 2:.1f}" width="{bar_max_w:.1f}" height="15" rx="4" fill="#F1F5F9"/>')
        parts.append(f'<rect x="{bar_x0:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="15" rx="4" fill="{col}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{bar_x0 + bw + 6:.1f}" y="{y + 13:.1f}" font-size="11" font-weight="600" fill="{col}">{float(s["prob_pct"]):.1f}%</text>')

    # Bottom market summary strip
    my = 354.0
    parts.append(f'<rect x="{rx0:.1f}" y="{my:.1f}" width="{rw:.1f}" height="52" rx="8" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>')
    lam_f = float(scoreline_forecast.get("lambda_goals_for", 0.0))
    lam_a = float(scoreline_forecast.get("lambda_goals_against", 0.0))
    parts.append(f'<text x="{rx0 + 12:.1f}" y="{my + 20:.1f}" font-size="11" font-weight="600" fill="#1E293B">期望进球 λ: {lam_f:.2f} - {lam_a:.2f} (总计 {lam_f + lam_a:.2f})</text>')
    parts.append(
        f'<text x="{rx0 + 12:.1f}" y="{my + 40:.1f}" font-size="10.5" fill="#475569">'
        f'大2.5球 {mk.get("over_2_5_pct", 0):.1f}% ｜ 双方进球 {mk.get("btts_pct", 0):.1f}% ｜ 我方零封 {mk.get("clean_sheet_for_pct", 0):.1f}%</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def render_player_delta_svg(
    title: str,
    subtitle: str,
    player_rows: List[Dict[str, Any]],
    max_items: int = 16,
    width: int = 780,
) -> str:
    """
    Pure-SVG Diverging Horizontal Bar Chart for Post-Match Player Actual vs Expected Performance Delta.
    Green bars right = Overperformed (+), Red bars left = Underperformed (-).
    """
    items = player_rows[:max_items]
    row_h = 28
    top_pad, bot_pad = 78, 42
    height = max(230, top_pad + len(items) * row_h + bot_pad)
    left_label_w = 178.0
    right_pad = 24.0
    plot_w = width - left_label_w - right_pad
    zero_x = left_label_w + plot_w * 0.50

    max_abs = max([1.5] + [abs(float(x.get("perf_vs_exp_score", 0.0))) for x in items])
    scale_max = math.ceil(max_abs * 2.0) / 2.0
    half_w = (plot_w * 0.44)

    def _dx(val: float) -> float:
        return (float(val) / max(scale_max, 0.5)) * half_w

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Threshold bands & center zero axis
    x_pos_thr = zero_x + _dx(0.45)
    x_neg_thr = zero_x + _dx(-0.45)
    parts.append(f'<line x1="{zero_x:.1f}" y1="{top_pad - 12}" x2="{zero_x:.1f}" y2="{height - bot_pad + 4}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{x_pos_thr:.1f}" y1="{top_pad - 8}" x2="{x_pos_thr:.1f}" y2="{height - bot_pad + 4}" stroke="#16A34A" stroke-width="1" stroke-dasharray="4,4" stroke-opacity="0.65"/>')
    parts.append(f'<line x1="{x_neg_thr:.1f}" y1="{top_pad - 8}" x2="{x_neg_thr:.1f}" y2="{height - bot_pad + 4}" stroke="#DC2626" stroke-width="1" stroke-dasharray="4,4" stroke-opacity="0.65"/>')
    parts.append(f'<text x="{zero_x + half_w * 0.55:.1f}" y="{top_pad - 14}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#15803D">▲ 超出情境预期</text>')
    parts.append(f'<text x="{zero_x - half_w * 0.55:.1f}" y="{top_pad - 14}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#B91C1C">▼ 低于情境预期</text>')

    for idx, item in enumerate(items):
        y = top_pad + idx * row_h
        sc = float(item.get("perf_vs_exp_score", 0.0))
        if abs(sc) < 0.005:
            sc = 0.0
        st = item.get("status", "ON_EXPECTATION")
        is_cross_slip = str(item.get("role_divergence_code") or "") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"
        col = "#D97706" if is_cross_slip else ("#16A34A" if st == "OVERPERFORMED" else ("#DC2626" if st == "UNDERPERFORMED" else "#64748B"))
        lbl = f"[{item.get('line', '')}] {item.get('player_name', '')} ({item.get('minutes_played', 0)}m)"
        parts.append(f'<text x="{left_label_w - 10:.1f}" y="{y + 16:.1f}" text-anchor="end" font-size="11" fill="#1E293B">{escape(lbl)}</text>')
        parts.append(f'<line x1="{left_label_w:.1f}" y1="{y + 24:.1f}" x2="{width - right_pad:.1f}" y2="{y + 24:.1f}" stroke="#F1F5F9" stroke-width="0.8"/>')

        dx = _dx(sc)
        bw = max(3.0, abs(dx))
        bx = zero_x if sc >= 0 else (zero_x - bw)
        parts.append(f'<rect x="{bx:.1f}" y="{y + 5:.1f}" width="{bw:.1f}" height="15" rx="3.5" fill="{col}" fill-opacity="0.88"/>')

        note = str(item.get("short_note") or "")
        tag = f"{sc:+.2f} | {note}" if note else f"{sc:+.2f}"
        if sc >= 0:
            tx = min(width - right_pad - 4, bx + bw + 6)
            anchor = "start" if (bx + bw + 135) < (width - right_pad) else "end"
            if anchor == "end":
                tx = bx - 6
            parts.append(f'<text x="{tx:.1f}" y="{y + 16:.1f}" text-anchor="{anchor}" font-size="10" font-weight="600" fill="{col}">{escape(tag)}</text>')
        else:
            tx = bx - 6
            anchor = "end" if (bx - 135) > left_label_w else "start"
            if anchor == "start":
                tx = zero_x + 6
            parts.append(f'<text x="{tx:.1f}" y="{y + 16:.1f}" text-anchor="{anchor}" font-size="10" font-weight="600" fill="{col}">{escape(tag)}</text>')

    if not items:
        parts.append(f'<text x="{width/2:.1f}" y="{height/2:.1f}" text-anchor="middle" font-size="13" fill="#94A3B8">暂无可评估出场球员数据</text>')

    parts.append(f'<text x="{zero_x:.1f}" y="{height - 14:.1f}" text-anchor="middle" font-size="10" fill="#64748B">0.0 为本场情境预期线（已结合出场时段、场上比分差与赛程留力动态校正）</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_post_match_physical_svg(
    title: str,
    subtitle: str,
    audit_rows: List[Dict[str, Any]],
    max_items: int = 16,
    width: int = 780,
) -> str:
    """
    Pure-SVG Post-Match Immediate Physical Depletion Dumbbell Chart (T0 -> T_FT).
    Plots each appeared player's pre-match physiological freshness (hollow dot) ->
    frozen-window immediate full-time freshness (solid dot, strictly <= pre_freshness),
    decoupling `injured_sub_out` into a red badge instead of crushing the x-axis to 0.
    """
    def _pre_f(r: Dict[str, Any]) -> Optional[float]:
        v = r.get("pre_freshness")
        if v is None:
            v = r.get("pre_readiness")
        return float(v) if v is not None else None

    def _post_f(r: Dict[str, Any]) -> Optional[float]:
        v = r.get("immediate_post_freshness")
        if v is None:
            v = r.get("post_readiness")
        return float(v) if v is not None else None

    def _drain_f(r: Dict[str, Any]) -> float:
        if r.get("acute_freshness_drain") is not None:
            return float(r["acute_freshness_drain"])
        pv = _post_f(r)
        rv = _pre_f(r)
        return (pv - rv) if (pv is not None and rv is not None) else 0.0

    valid = [r for r in audit_rows if _post_f(r) is not None]
    valid.sort(
        key=lambda r: (
            0 if r.get("injured_sub_out") else 1,
            _drain_f(r),
            _post_f(r) if _post_f(r) is not None else 75.0,
        )
    )
    items = valid[:max_items]

    row_h = 28
    top_pad, bot_pad = 84, 44
    height = max(230, top_pad + len(items) * row_h + bot_pad)
    left_label_w = 184.0
    right_note_w = 176.0
    plot_w = width - left_label_w - right_note_w

    all_scores: List[float] = []
    for r in items:
        pv, qv = _pre_f(r), _post_f(r)
        if pv is not None:
            all_scores.append(pv)
        if qv is not None:
            all_scores.append(qv)
    x_min = max(0.0, min([40.0] + [s - 6.0 for s in all_scores]))
    x_max = min(100.0, max([96.0] + [s + 4.0 for s in all_scores]))
    x_min = math.floor(x_min / 5.0) * 5.0
    x_max = math.ceil(x_max / 5.0) * 5.0

    def sx(v: float) -> float:
        r = max(0.0, min(1.0, (float(v) - x_min) / max(x_max - x_min, 1.0)))
        return left_label_w + r * plot_w

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    plot_y0 = top_pad - 10
    plot_h = max(len(items) * row_h + 6, 60)

    # Background physiological freshness zones: Red <55, Amber 55-68, Green >=68
    zones = [
        (x_min, min(55.0, x_max), "#FEF2F2", "#B91C1C", "重度耗竭"),
        (max(55.0, x_min), min(68.0, x_max), "#FFFBEB", "#B45309", "负荷警戒"),
        (max(68.0, x_min), x_max, "#F0FDF4", "#15803D", "体能充沛"),
    ]
    for z0, z1, zfill, ztxt, zlbl in zones:
        if z1 > z0 + 1.0:
            x0, x1 = sx(z0), sx(z1)
            parts.append(f'<rect x="{x0:.1f}" y="{plot_y0:.1f}" width="{x1 - x0:.1f}" height="{plot_h:.1f}" fill="{zfill}" fill-opacity="0.72"/>')
            if (x1 - x0) >= 48:
                parts.append(f'<text x="{(x0 + x1)/2:.1f}" y="{plot_y0 - 4:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{ztxt}">{zlbl}</text>')

    for cut, col in ((55.0, "#DC2626"), (68.0, "#D97706")):
        if x_min < cut < x_max:
            cx = sx(cut)
            parts.append(f'<line x1="{cx:.1f}" y1="{plot_y0:.1f}" x2="{cx:.1f}" y2="{plot_y0 + plot_h:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="4,4" stroke-opacity="0.55"/>')

    # Legend top-right
    leg_x = width - right_note_w + 10
    parts.append(f'<circle cx="{leg_x:.1f}" cy="64" r="4" fill="#FFFFFF" stroke="#64748B" stroke-width="1.8"/>')
    parts.append(f'<text x="{leg_x + 8:.1f}" y="68" font-size="10" fill="#475569">赛前开球</text>')
    parts.append(f'<circle cx="{leg_x + 68:.1f}" cy="64" r="4.5" fill="#2563EB"/>')
    parts.append(f'<text x="{leg_x + 76:.1f}" y="68" font-size="10" fill="#475569">终场即时</text>')

    for idx, r in enumerate(items):
        y = top_pad + idx * row_h
        cy = y + 12.0
        post_v = float(_post_f(r))
        pre_v = float(_pre_f(r)) if _pre_f(r) is not None else post_v
        dlt = _drain_f(r)
        inj = bool(r.get("injured_sub_out"))

        if inj or post_v < 55.0:
            col = "#DC2626"
        elif post_v < 68.0 or dlt <= -10.0:
            col = "#D97706"
        else:
            col = "#2563EB"

        lbl = f"{r.get('player_name', '')} ({int(r.get('minutes_played', 0))}m)"
        parts.append(f'<text x="{left_label_w - 10:.1f}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if inj else "500"}" fill="{"#B91C1C" if inj else "#1E293B"}">{escape(lbl)}</text>')
        parts.append(f'<line x1="{left_label_w:.1f}" y1="{y + 24:.1f}" x2="{left_label_w + plot_w:.1f}" y2="{y + 24:.1f}" stroke="#E2E8F0" stroke-width="0.6" stroke-opacity="0.6"/>')

        x_pre, x_post = sx(pre_v), sx(post_v)
        parts.append(f'<line x1="{x_pre:.1f}" y1="{cy:.1f}" x2="{x_post:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.6" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x_pre:.1f}" cy="{cy:.1f}" r="4.0" fill="#FFFFFF" stroke="#64748B" stroke-width="1.6"/>')
        parts.append(f'<circle cx="{x_post:.1f}" cy="{cy:.1f}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')

        tag_extra = " 🚑伤退" if inj else ""
        note = f"{pre_v:.1f} → {post_v:.1f} ({dlt:+.1f}){tag_extra}"
        parts.append(f'<text x="{left_label_w + plot_w + 10:.1f}" y="{cy + 4:.1f}" font-size="10.2" font-weight="600" fill="{col}">{escape(note)}</text>')

    # X axis ticks
    tick_y = plot_y0 + plot_h + 16
    for tv in range(int(x_min), int(x_max) + 1, 10):
        if x_min <= tv <= x_max:
            parts.append(f'<text x="{sx(tv):.1f}" y="{tick_y:.1f}" text-anchor="middle" font-size="9.5" fill="#64748B">{tv}</text>')
    parts.append(f'<text x="{left_label_w + plot_w / 2:.1f}" y="{height - 10:.1f}" text-anchor="middle" font-size="10" fill="#64748B">生理体能新鲜度（空心点 = 赛前开球，实心点 = 终场即时；全员出场均向左消耗，伤退单独标红）</text>')

    if not items:
        parts.append(f'<text x="{width/2:.1f}" y="{height/2:.1f}" text-anchor="middle" font-size="13" fill="#94A3B8">暂无赛后体能变化记录</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_tempo_15m_svg(
    title: str,
    subtitle: str,
    our_name: str,
    opp_name: str,
    mc_timeline: Dict[str, Any],
    our_first_sub_min: Optional[float] = None,
    opp_first_sub_min: Optional[float] = None,
    width: int = 780,
    height: int = 330,
) -> str:
    """Render 6-segment 15-minute attacking tempo paired bar chart with coach substitution window markers."""
    segs = list((mc_timeline or {}).get("segments_15m") or [])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family:{FONT_STACK};background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;">'
    ]
    parts.append(f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0F172A">{escape(title)}</text>')
    parts.append(f'<text x="{width/2:.1f}" y="47" text-anchor="middle" font-size="11.2" fill="#475569">{escape(subtitle)}</text>')

    if not segs:
        parts.append(f'<text x="{width/2:.1f}" y="{height/2:.1f}" text-anchor="middle" font-size="13" fill="#94A3B8">暂无15分钟分段节奏数据</text></svg>')
        return "\n".join(parts)

    x0, y0 = 64.0, 82.0
    pw, ph = width - 96.0, height - 134.0
    max_v = max(max(float(s.get("expected_goals_for", 0.0)), float(s.get("expected_goals_against", 0.0))) for s in segs)
    y_max = max(0.35, round(max_v * 1.25, 2))

    # Legend
    parts.append(f'<rect x="{x0:.1f}" y="60" width="12" height="10" rx="2" fill="#C8102E"/>')
    parts.append(f'<text x="{x0 + 16:.1f}" y="69" font-size="10.5" fill="#1E293B">{escape(our_name)} 预期火力</text>')
    parts.append(f'<rect x="{x0 + 165:.1f}" y="60" width="12" height="10" rx="2" fill="#2563EB"/>')
    parts.append(f'<text x="{x0 + 181:.1f}" y="69" font-size="10.5" fill="#1E293B">{escape(opp_name)} 预期火力</text>')
    if our_first_sub_min:
        parts.append(f'<line x1="{x0 + 340:.1f}" y1="65" x2="{x0 + 360:.1f}" y2="65" stroke="#B91C1C" stroke-width="1.8" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{x0 + 365:.1f}" y="69" font-size="10" fill="#B91C1C">我方习惯首换 ~{our_first_sub_min:.0f}\'</text>')
    if opp_first_sub_min:
        parts.append(f'<line x1="{x0 + 505:.1f}" y1="65" x2="{x0 + 525:.1f}" y2="65" stroke="#1D4ED8" stroke-width="1.8" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{x0 + 530:.1f}" y="69" font-size="10" fill="#1D4ED8">对手习惯首换 ~{opp_first_sub_min:.0f}\'</text>')

    # Horizontal gridlines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = y0 + ph * (1.0 - frac)
        val = y_max * frac
        parts.append(f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0 + pw:.1f}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="#64748B">{val:.2f}</text>')

    # Halftime divider between bucket 2 (31-45+) and 3 (46-60)
    ht_x = x0 + pw * 0.5
    parts.append(f'<line x1="{ht_x:.1f}" y1="{y0:.1f}" x2="{ht_x:.1f}" y2="{y0 + ph:.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ht_x:.1f}" y="{y0 - 4:.1f}" text-anchor="middle" font-size="9.5" fill="#64748B">中场休息</text>')

    slot_w = pw / 6.0
    bar_w = slot_w * 0.30
    for idx, seg in enumerate(segs):
        cx = x0 + (idx + 0.5) * slot_w
        vf = float(seg.get("expected_goals_for", 0.0))
        va = float(seg.get("expected_goals_against", 0.0))
        hf = (vf / y_max) * ph
        ha = (va / y_max) * ph
        # Our bar
        parts.append(f'<rect x="{cx - bar_w - 2:.1f}" y="{y0 + ph - hf:.1f}" width="{bar_w:.1f}" height="{max(hf, 1.5):.1f}" rx="3" fill="#C8102E" fill-opacity="0.88"/>')
        parts.append(f'<text x="{cx - bar_w / 2 - 2:.1f}" y="{y0 + ph - hf - 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#991B1B">{vf:.2f}</text>')
        # Opp bar
        parts.append(f'<rect x="{cx + 2:.1f}" y="{y0 + ph - ha:.1f}" width="{bar_w:.1f}" height="{max(ha, 1.5):.1f}" rx="3" fill="#2563EB" fill-opacity="0.82"/>')
        parts.append(f'<text x="{cx + bar_w / 2 + 2:.1f}" y="{y0 + ph - ha - 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1E40AF">{va:.2f}</text>')
        # X label
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 18:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1E293B">{escape(str(seg.get("bucket", "")))}\'</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 32:.1f}" text-anchor="middle" font-size="9.2" fill="#64748B">进球率 {float(seg.get("goal_prob_pct", 0)):.0f}%</text>')

    # Coach substitution vertical markers mapped linearly across 0..90m
    def _min_x(m: float) -> float:
        return x0 + min(max(m, 0.0), 90.0) / 90.0 * pw

    if our_first_sub_min:
        sx_o = _min_x(float(our_first_sub_min))
        parts.append(f'<line x1="{sx_o:.1f}" y1="{y0:.1f}" x2="{sx_o:.1f}" y2="{y0 + ph:.1f}" stroke="#B91C1C" stroke-width="1.8" stroke-dasharray="4,3"/>')
    if opp_first_sub_min:
        sx_a = _min_x(float(opp_first_sub_min))
        parts.append(f'<line x1="{sx_a:.1f}" y1="{y0:.1f}" x2="{sx_a:.1f}" y2="{y0 + ph:.1f}" stroke="#1D4ED8" stroke-width="1.8" stroke-dasharray="4,3"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def select_focus_radar_players(
    players: List[Dict[str, Any]],
    *,
    mode: str = "review",
    mvp_id: Optional[int] = None,
    max_n: int = 6,
) -> List[Dict[str, Any]]:
    """
    Deterministic deduplicated 6-slot focus player selector for the 2x3 multi-dim radar matrix:
      - Post-match (`review`): strictly `evaluated & minutes_played >= 15 & sample_reliability != UNRATED_CAMEO`:
        1) MVP -> 2) Strongest role divergence (CROSS_ROLE_BOOST_PRIMARY_SLIP first) -> 3) Top primary_role_delta ->
        4) Worst primary_role_delta -> 5) Context-conserved / sub representative -> 6) Goalkeeper.
      - Pre-match (`preview`): strictly non-injured healthy players (Gate 1):
        1) Attacking core -> 2) Finisher/creator -> 3) Defensive anchor -> 4) Goalkeeper ->
        5) Load / conservation focus -> 6) Top impact sub.
    """
    chosen: List[Dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _pid(p: Dict[str, Any]) -> int:
        return int(p.get("player_id") or 0)

    def _add(cand: Optional[Dict[str, Any]]) -> None:
        if cand is None or len(chosen) >= max_n:
            return
        pid = _pid(cand)
        key = pid if pid > 0 else hash(str(cand.get("player_name") or ""))
        if key in seen_ids:
            return
        seen_ids.add(key)
        chosen.append(cand)

    if mode == "review":
        elig = [
            p for p in players
            if p.get("evaluated")
            and int(p.get("minutes_played") or 0) >= 15
            and isinstance(p.get("player_radar"), dict)
            and str((p.get("player_radar") or {}).get("sample_reliability") or "") != "UNRATED_CAMEO"
            and bool((p.get("player_radar") or {}).get("axes"))
        ]
        if not elig:
            return []
        outfield = [p for p in elig if str(p.get("line") or "") != "GK" and not (p.get("player_radar") or {}).get("is_gk")]
        gks = [p for p in elig if str(p.get("line") or "") == "GK" or (p.get("player_radar") or {}).get("is_gk")]

        # 1) MVP
        mvp_cand = next((p for p in elig if mvp_id is not None and _pid(p) == int(mvp_id)), None)
        if mvp_cand is None:
            mvp_cand = max(elig, key=lambda x: (float(x.get("actual_rating") or 0.0) + 0.35 * float(x.get("perf_vs_exp_score") or 0.0)))
        _add(mvp_cand)

        # 2) Strongest role divergence (CROSS_ROLE_BOOST_PRIMARY_SLIP prioritized!)
        div_slip = [p for p in outfield if str(p.get("role_divergence_code") or "") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"]
        if div_slip:
            _add(max(div_slip, key=lambda x: abs(float(x.get("cross_role_delta") or 0.0) - float(x.get("primary_role_delta") or 0.0))))
        else:
            div_any = [p for p in outfield if str(p.get("role_divergence_code") or "") in ("CROSS_ROLE_BOOST_PRIMARY_SOLID",)]
            if div_any:
                _add(max(div_any, key=lambda x: abs(float(x.get("cross_role_delta") or 0.0))))

        # 3) Top primary-role overperformer
        if outfield:
            rem_hi = [p for p in outfield if _pid(p) not in seen_ids]
            if rem_hi:
                _add(max(rem_hi, key=lambda x: (float(x.get("primary_role_delta") or 0.0), float(x.get("perf_vs_exp_score") or 0.0))))

        # 4) Worst primary-role underperformer / slip
        if outfield:
            rem_lo = [p for p in outfield if _pid(p) not in seen_ids]
            if rem_lo:
                _add(min(rem_lo, key=lambda x: (float(x.get("primary_role_delta") or 0.0), float(x.get("perf_vs_exp_score") or 0.0))))

        # 5) Conserved / sub representative
        cons_cands = [
            p for p in outfield
            if _pid(p) not in seen_ids and (bool(p.get("context_conserved_flag")) or not bool(p.get("is_starter", True)))
        ]
        if cons_cands:
            _add(max(cons_cands, key=lambda x: (float(x.get("c_sched_player") or 0.0), int(not bool(x.get("is_starter", True))), int(x.get("minutes_played") or 0))))

        # 6) Goalkeeper
        if gks:
            _add(max(gks, key=lambda x: int(x.get("minutes_played") or 0)))

        # Backfill up to max_n by impact & minutes
        for p in sorted(elig, key=lambda x: (-abs(float(x.get("perf_vs_exp_score") or 0.0)), -int(x.get("minutes_played") or 0))):
            if len(chosen) >= max_n:
                break
            _add(p)
        return chosen

    # Pre-match mode: strictly non-injured healthy pool
    elig_pre = [
        p for p in players
        if not bool(p.get("is_injured_or_unavail"))
        and isinstance(p.get("player_radar"), dict)
        and bool((p.get("player_radar") or {}).get("axes"))
    ]
    if not elig_pre:
        return []
    active_pre = [p for p in elig_pre if int(p.get("expected_mins") or 0) > 0] or elig_pre
    xi_out = [p for p in active_pre if bool(p.get("is_projected_xi")) and str(p.get("line") or "") != "GK"]
    xi_gk = [p for p in active_pre if bool(p.get("is_projected_xi")) and str(p.get("line") or "") == "GK"]
    subs_out = [p for p in active_pre if (not bool(p.get("is_projected_xi"))) and str(p.get("line") or "") != "GK"]

    # 1) Attacking core
    if xi_out:
        _add(max(xi_out, key=lambda x: (float(x.get("exp_goal_involvement") or 0.0) + 0.15 * float(x.get("eb_rating") or 6.7))))
    # 2) Finisher / creator
    rem2 = [p for p in xi_out if _pid(p) not in seen_ids]
    if rem2:
        _add(max(rem2, key=lambda x: (float(x.get("exp_xg") or 0.0) + 1.2 * float(x.get("exp_xa") or 0.0) + 0.08 * float(x.get("exp_chances_created") or 0.0))))
    # 3) Defensive anchor
    def_xi = [p for p in xi_out if _pid(p) not in seen_ids and str(p.get("line") or "") == "DEF"]
    if def_xi:
        _add(max(def_xi, key=lambda x: (float(x.get("def_actions_p90") or 0.0) + 0.5 * float(x.get("aerials_won_p90") or 0.0))))
    # 4) Goalkeeper
    if xi_gk:
        _add(xi_gk[0])
    # 5) Load / conservation focus
    load_cands = [p for p in active_pre if _pid(p) not in seen_ids and str(p.get("line") or "") != "GK"]
    if load_cands:
        _add(max(
            load_cands,
            key=lambda x: (
                int(str(x.get("ml_quadrant") or "") in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")),
                float(x.get("c_sched_player") or 0.0),
                -(float(x.get("expected_physical_score") or x.get("ml_readiness_score") or 75.0) / 100.0),
            ),
        ))
    # 6) Top active non-CB impact sub (aligned with Spotlight Card!)
    rem_sub = [p for p in subs_out if _pid(p) not in seen_ids]
    rem_sub_att = [
        p for p in rem_sub
        if str(p.get("ml_tactical_role") or "") != "CB" and str(p.get("line") or "") != "DEF"
    ] or [p for p in rem_sub if str(p.get("ml_tactical_role") or "") != "CB"] or rem_sub
    if rem_sub_att:
        _add(max(rem_sub_att, key=lambda x: (int(bool(x.get("is_strategic_rotated_starter"))), float(x.get("exp_goal_involvement") or 0.0), int(x.get("expected_mins") or 0))))

    for p in sorted(active_pre, key=lambda x: (-int(bool(x.get("is_projected_xi"))), -int(x.get("expected_mins") or 0), -float(x.get("eb_rating") or 6.5))):
        if len(chosen) >= max_n:
            break
        _add(p)
    return chosen


def render_player_radar_matrix_svg(
    title: str,
    subtitle: str,
    players: List[Dict[str, Any]],
    *,
    mode: str = "review",
    mvp_id: Optional[int] = None,
    width: int = 1260,
    height: int = 880,
) -> str:
    """
    Pure-SVG 2x3 Focus Player Multi-Dimensional Radar Matrix (8-dim outfield / 5-dim GK).
    Color-blind-friendly 3-layer overlay:
      - Season baseline: dotted slate gray
      - Context-conditional expected: dashed blue with light translucent fill
      - Actual (post-match): solid crimson (or solid amber for CROSS_ROLE_BOOST_PRIMARY_SLIP)
    """
    selected = select_focus_radar_players(players, mode=mode, mvp_id=mvp_id, max_n=6)
    n_cards = len(selected)
    n_rows = 1 if n_cards <= 3 else 2
    eff_h = 490 if n_rows == 1 else height

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {eff_h}" width="{width}" height="{eff_h}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{eff_h}" rx="14" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="50" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Shared top legend (color-blind-friendly line styles)
    leg_y = 74.0
    if mode == "review":
        leg_items = [
            (250.0, "#94A3B8", "2,3", 1.8, "赛季常态基线（点线）"),
            (465.0, "#2563EB", "6,3", 2.1, "本场情境期望（虚线）"),
            (680.0, "#C8102E", "", 2.4, "本场实测（红实线）"),
            (885.0, "#D97706", "", 2.4, "功过并存·攻强守漏（琥珀实线）"),
        ]
    else:
        leg_items = [
            (370.0, "#94A3B8", "2,3", 1.8, "赛季常态基线（点线）"),
            (610.0, "#2563EB", "6,3", 2.2, "本场赛程×对位情境期望（虚线）"),
        ]
    for lx0, col, dash, sw, lbl in leg_items:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx0:.1f}" y1="{leg_y:.1f}" x2="{lx0 + 26:.1f}" y2="{leg_y:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>')
        parts.append(f'<text x="{lx0 + 32:.1f}" y="{leg_y + 4:.1f}" font-size="11" font-weight="600" fill="#1E293B">{escape(lbl)}</text>')

    if not selected:
        parts.append(f'<text x="{width/2:.1f}" y="{eff_h/2:.1f}" text-anchor="middle" font-size="14" fill="#94A3B8">暂无可绘制的焦点球员多维雷达数据</text>')
        parts.append("</svg>")
        return "\n".join(parts)

    pad_x, pad_top, gap_x, gap_y = 20.0, 92.0, 16.0, 16.0
    cell_w = (width - 2 * pad_x - 2 * gap_x) / 3.0
    cell_h = (eff_h - pad_top - 22.0 - (gap_y if n_rows == 2 else 0.0)) / n_rows

    for idx, p in enumerate(selected):
        r_i, c_i = idx // 3, idx % 3
        x0 = pad_x + c_i * (cell_w + gap_x)
        y0 = pad_top + r_i * (cell_h + gap_y)
        rad = p.get("player_radar") or {}
        axes = list(rad.get("axes") or [])
        n_ax = len(axes)
        if n_ax < 3:
            continue

        fine_role = str(rad.get("fine_role") or p.get("fine_tactical_role") or p.get("tactical_role") or "")
        is_gk = bool(rad.get("is_gk")) or (fine_role == "GK")
        pri_axes = set((ROLE_PRIMARY_WEIGHTS.get(fine_role) or {}).keys())
        div_code = str(rad.get("role_divergence_code") or p.get("role_divergence_code") or "")
        is_contrast = (mode == "review" and div_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP")
        card_border = "#F59E0B" if is_contrast else "#E2E8F0"
        card_bg = "#FFFDF7" if is_contrast else "#FAFCFF"
        parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" rx="10" fill="{card_bg}" stroke="{card_border}" stroke-width="{"1.6" if is_contrast else "1"}"/>')

        if is_gk:
            badge_txt, b_bg, b_fg = "门将专项5维", "#EFF6FF", "#1D4ED8"
        elif mode == "review":
            if div_code == "CROSS_ROLE_BOOST_PRIMARY_SLIP":
                badge_txt, b_bg, b_fg = "攻强守漏", "#FEF3C7", "#B45309"
            elif div_code == "CROSS_ROLE_BOOST_PRIMARY_SOLID":
                badge_txt, b_bg, b_fg = "兼顾跨责", "#DCFCE7", "#15803D"
            elif div_code == "PRIMARY_OVERPERFORM":
                badge_txt, b_bg, b_fg = "主责超预期", "#DCFCE7", "#15803D"
            elif div_code == "PRIMARY_UNDERPERFORM":
                badge_txt, b_bg, b_fg = "主责吃紧", "#FEE2E2", "#B91C1C"
            elif div_code == "PRIMARY_TIGHT_PRESSURE":
                badge_txt, b_bg, b_fg = "局部承压", "#FEF3C7", "#92400E"
            elif div_code == "CONTEXT_CONSERVED_ON_PLAN":
                badge_txt, b_bg, b_fg = "留力控场达标", "#E0F2FE", "#0369A1"
            else:
                badge_txt, b_bg, b_fg = "主责稳健", "#F1F5F9", "#334155"
        else:
            cs_val = float(p.get("c_sched_player") or 0.0)
            if cs_val >= 0.22:
                badge_txt, b_bg, b_fg = "赛程留力控速", "#E0F2FE", "#0369A1"
            elif not bool(p.get("is_projected_xi")):
                badge_txt, b_bg, b_fg = "替补冲击牌", "#F3E8FF", "#7E22CE"
            else:
                badge_txt, b_bg, b_fg = "预计首发核心", "#ECFDF5", "#047857"

        bw = max(64.0, sum(10.0 if ord(ch) > 127 else 6.0 for ch in badge_txt) + 14.0)
        bx = x0 + cell_w - bw - 10.0

        # Card header: Player Name + Fine Role (auto-trim if very long so never collides with badge)
        pname = str(p.get("player_name") or "")
        role_zh = fmt_role_zh(fine_role)
        max_name_chars = 18 if bw <= 90 else 15
        if len(pname) > max_name_chars:
            pname = pname[: max_name_chars - 1] + "…"
        parts.append(f'<text x="{x0 + 12:.1f}" y="{y0 + 22:.1f}" font-size="13.0" font-weight="700" fill="#0F172A">{escape(pname)} <tspan font-size="10.2" font-weight="600" fill="#475569">({escape(role_zh)})</tspan></text>')
        parts.append(f'<rect x="{bx:.1f}" y="{y0 + 8:.1f}" width="{bw:.1f}" height="19" rx="9" fill="{b_bg}"/>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{y0 + 21:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{b_fg}">{escape(badge_txt)}</text>')

        # Card subtitle line (compact, strictly localized Chinese, zero jargon!)
        ch_short = "门将豁免" if is_gk else ("光学实测" if str(rad.get("effort_channel") or "") == "OPTICAL_DIRECT" else "动作估算")
        rel_note = "·短时收缩" if str(rad.get("sample_reliability") or "") == "LOW_SUB_SHRUNK" else ""
        ctx_tag = str(p.get("context_tag_zh") or "")
        if len(ctx_tag) > 18:
            ctx_tag = ctx_tag[:17] + "…"
        if mode == "review":
            mins_v = int(p.get("minutes_played") or 0)
            pri_d = float(rad.get("primary_role_delta") or 0.0)
            crs_d = float(rad.get("cross_role_delta") or 0.0)
            if abs(pri_d) < 0.05:
                pri_d = 0.0
            if abs(crs_d) < 0.05:
                crs_d = 0.0
            sub_line = f"{mins_v}m｜主责 {pri_d:+.1f} · 跨责 {crs_d:+.1f}｜{ch_short}{rel_note}"
        else:
            emins = int(p.get("expected_mins") or 0)
            er = p.get("exp_rating")
            er_s = f"期评{float(er):.2f}" if er is not None else "待命"
            sub_line = f"预计{emins}m｜{er_s}｜{ctx_tag or '常规节奏'}｜{ch_short}"
        parts.append(f'<text x="{x0 + 12:.1f}" y="{y0 + 40:.1f}" font-size="9.8" fill="#475569">{escape(sub_line)}</text>')

        # Polar radar inside card
        cx = x0 + cell_w / 2.0
        cy = y0 + 54.0 + (cell_h - 68.0) / 2.0
        max_r = min(cell_w, cell_h - 68.0) * 0.355
        inner_r = 11.0

        def _sr(v: float) -> float:
            return inner_r + (max(0.0, min(100.0, float(v))) / 100.0) * (max_r - inner_r)

        for ring in (20, 40, 60, 80, 100):
            rr = _sr(ring)
            rpts = " ".join(f"{_polar_xy(cx, cy, rr, i, n_ax)[0]:.1f},{_polar_xy(cx, cy, rr, i, n_ax)[1]:.1f}" for i in range(n_ax))
            parts.append(f'<polygon points="{rpts}" fill="none" stroke="{"#CBD5E1" if ring == 100 else "#E2E8F0"}" stroke-width="{"1.0" if ring == 100 else "0.7"}"/>')

        for i, ax_k in enumerate(axes):
            xs, ys = _polar_xy(cx, cy, inner_r, i, n_ax)
            xe, ye = _polar_xy(cx, cy, max_r, i, n_ax)
            parts.append(f'<line x1="{xs:.1f}" y1="{ys:.1f}" x2="{xe:.1f}" y2="{ye:.1f}" stroke="#E2E8F0" stroke-width="0.8"/>')
            lx, ly = _polar_xy(cx, cy, max_r + 16.5, i, n_ax)
            cos_a = (xe - cx) / max(max_r, 1.0)
            sin_a = (ye - cy) / max(max_r, 1.0)
            anch = "middle" if abs(cos_a) < 0.22 else ("start" if cos_a > 0 else "end")
            dy = -2.0 if sin_a < -0.55 else (6.0 if sin_a > 0.55 else 3.0)
            is_pri = ax_k in pri_axes
            lbl_2c = fmt_radar_axis_zh(ax_k, is_gk=is_gk, compact=True)
            if is_pri:
                lbl_2c = f"{lbl_2c}★"
            parts.append(
                f'<text x="{lx:.1f}" y="{ly + dy:.1f}" text-anchor="{anch}" font-size="10.2" '
                f'font-weight="{"700" if is_pri else "500"}" fill="{"#0F172A" if is_pri else "#64748B"}">{escape(lbl_2c)}</text>'
            )

        base_sc = rad.get("season_baseline_scores") or {}
        exp_sc = rad.get("context_expected_scores") or {}
        act_sc = rad.get("actual_scores") or {}

        # Layer 1: Season baseline (dotted gray)
        b_pts = " ".join(f"{_polar_xy(cx, cy, _sr(float(base_sc.get(ax_k, 50.0))), i, n_ax)[0]:.1f},{_polar_xy(cx, cy, _sr(float(base_sc.get(ax_k, 50.0))), i, n_ax)[1]:.1f}" for i, ax_k in enumerate(axes))
        parts.append(f'<polygon points="{b_pts}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="2,3"/>')

        # Layer 2: Context-expected (dashed blue + soft fill)
        e_pts = " ".join(f"{_polar_xy(cx, cy, _sr(float(exp_sc.get(ax_k, 50.0))), i, n_ax)[0]:.1f},{_polar_xy(cx, cy, _sr(float(exp_sc.get(ax_k, 50.0))), i, n_ax)[1]:.1f}" for i, ax_k in enumerate(axes))
        parts.append(f'<polygon points="{e_pts}" fill="#2563EB" fill-opacity="0.11" stroke="#2563EB" stroke-width="1.9" stroke-dasharray="5,3"/>')

        # Layer 3: Actual (post-match solid crimson or amber)
        if mode == "review" and act_sc:
            a_col = "#D97706" if is_contrast else "#C8102E"
            a_coords = [_polar_xy(cx, cy, _sr(float(act_sc.get(ax_k, 50.0))), i, n_ax) for i, ax_k in enumerate(axes)]
            a_pts = " ".join(f"{ax_x:.1f},{ax_y:.1f}" for ax_x, ax_y in a_coords)
            parts.append(f'<polygon points="{a_pts}" fill="{a_col}" fill-opacity="0.18" stroke="{a_col}" stroke-width="2.2"/>')
            for ax_x, ax_y in a_coords:
                parts.append(f'<circle cx="{ax_x:.1f}" cy="{ax_y:.1f}" r="2.6" fill="#FFFFFF" stroke="{a_col}" stroke-width="1.6"/>')

        # Bottom subtle legend note inside card
        parts.append(f'<text x="{x0 + cell_w / 2:.1f}" y="{y0 + cell_h - 8:.1f}" text-anchor="middle" font-size="8.8" fill="#94A3B8">★ 为该位置核心主责维度（轴标分值 0–100，同位置分层标化）</text>')

    parts.append("</svg>")
    return "\n".join(parts)



