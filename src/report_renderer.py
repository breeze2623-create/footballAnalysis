from html import escape
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STYLE_MAP: Dict[str, Dict[str, Any]] = {
    "baseline": {"stroke": "#64748B", "fill": "#64748B", "fill_opacity": 0.08, "width": 2.0, "dash": "6,4", "marker": "none"},
    "expected_ref": {"stroke": "#64748B", "fill": "#64748B", "fill_opacity": 0.06, "width": 1.8, "dash": "6,4", "marker": "none"},
    "expected": {"stroke": "#2563EB", "fill": "#2563EB", "fill_opacity": 0.18, "width": 2.6, "dash": "", "marker": "circle"},
    "actual": {"stroke": "#C8102E", "fill": "#C8102E", "fill_opacity": 0.18, "width": 2.6, "dash": "", "marker": "circle"},
    "adjusted": {"stroke": "#0D9488", "fill": "#0D9488", "fill_opacity": 0.15, "width": 2.6, "dash": "", "marker": "diamond"},
    "conceded": {"stroke": "#D97706", "fill": "#D97706", "fill_opacity": 0.15, "width": 2.2, "dash": "5,3", "marker": "circle"},
    "player_0": {"stroke": "#C8102E", "fill": "#C8102E", "fill_opacity": 0.14, "width": 2.4, "dash": "", "marker": "circle"},
    "player_1": {"stroke": "#2563EB", "fill": "#2563EB", "fill_opacity": 0.12, "width": 2.2, "dash": "", "marker": "circle"},
    "player_2": {"stroke": "#0D9488", "fill": "#0D9488", "fill_opacity": 0.12, "width": 2.2, "dash": "", "marker": "diamond"},
    "player_3": {"stroke": "#D97706", "fill": "#D97706", "fill_opacity": 0.10, "width": 2.0, "dash": "5,3", "marker": "circle"},
    "player_4": {"stroke": "#7C3AED", "fill": "#7C3AED", "fill_opacity": 0.10, "width": 2.0, "dash": "3,3", "marker": "circle"},
}

FONT_STACK = "'Noto Sans CJK SC', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'WenQuanYi Zen Hei', sans-serif"


def _fmt_val(val: Any, fmt: str = "{:.2f}") -> str:
    if val is None:
        return "—"
    try:
        return fmt.format(float(val))
    except Exception:
        return str(val)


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

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        f'<style>text {{ font-family: {FONT_STACK}; }}</style>',
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{cx}" y="32" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{cx}" y="53" text-anchor="middle" font-size="12" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Concentric grid polygons (20, 40, 60, 80, 100)
    for ring in (20, 40, 60, 80, 100):
        r = max_r * (ring / 100.0)
        pts = " ".join(f"{_polar_xy(cx, cy, r, i, n)[0]:.1f},{_polar_xy(cx, cy, r, i, n)[1]:.1f}" for i in range(n))
        stroke_c = "#CBD5E1" if ring == 100 else "#E2E8F0"
        sw = 1.3 if ring == 100 else 0.9
        parts.append(f'<polygon points="{pts}" fill="none" stroke="{stroke_c}" stroke-width="{sw}"/>')
        parts.append(
            f'<text x="{cx + 4:.1f}" y="{cy - r + 11:.1f}" font-size="9.5" fill="#94A3B8">{ring}</text>'
        )

    # Spokes and axis labels
    for i, ax in enumerate(axes):
        x_end, y_end = _polar_xy(cx, cy, max_r, i, n)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#E2E8F0" stroke-width="1"/>')

        lx, ly = _polar_xy(cx, cy, max_r + 24.0, i, n)
        cos_a = (x_end - cx) / max(max_r, 1.0)
        sin_a = (y_end - cy) / max(max_r, 1.0)
        if abs(cos_a) < 0.18:
            anchor = "middle"
        elif cos_a > 0:
            anchor = "start"
        else:
            anchor = "end"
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

    # Data series polygons
    for s_idx, s in enumerate(series):
        vals = s.get("values", [])
        if len(vals) != n:
            continue
        st = STYLE_MAP.get(s.get("style", f"player_{s_idx % 5}"), STYLE_MAP["actual"])
        coords = [_polar_xy(cx, cy, max_r * (max(0.0, min(100.0, float(v))) / 100.0), i, n) for i, v in enumerate(vals)]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(
            f'<polygon points="{pts}" fill="{st["fill"]}" fill-opacity="{st["fill_opacity"]}" '
            f'stroke="{st["stroke"]}" stroke-width="{st["width"]}" stroke-linejoin="round"{dash_attr}/>'
        )
        # Vertex markers
        if st["marker"] == "circle":
            for x, y in coords:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="2"/>')
        elif st["marker"] == "diamond":
            for x, y in coords:
                d_pts = f"{x:.1f},{y-4.5:.1f} {x+4.5:.1f},{y:.1f} {x:.1f},{y+4.5:.1f} {x-4.5:.1f},{y:.1f}"
                parts.append(f'<polygon points="{d_pts}" fill="#FFFFFF" stroke="{st["stroke"]}" stroke-width="2"/>')

    # Legend area (2 columns or centered row depending on series count)
    if series:
        leg_y_start = 488.0
        cols = 2 if len(series) > 3 else len(series)
        cols = max(cols, 1)
        col_w = (width - 80.0) / cols
        for idx, s in enumerate(series):
            st = STYLE_MAP.get(s.get("style", f"player_{idx % 5}"), STYLE_MAP["actual"])
            r_idx = idx // cols
            c_idx = idx % cols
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
    top_pad = 78
    bot_pad = 44
    height = max(220, top_pad + len(items) * row_h + bot_pad)
    left_pad = 175
    right_pad = 90
    plot_w = width - left_pad - right_pad
    max_mins = max([420] + [int(x.get("mins_14d", 0)) + 30 for x in items])

    light_colors = {
        "RED_HIGH_RISK": "#DC2626",
        "AMBER_WATCH": "#D97706",
        "GREEN_OK": "#16A34A",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<defs><style>text {{ font-family: {FONT_STACK}; }}</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-size="17" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="50" text-anchor="middle" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Threshold vertical dashed lines at 225m (Amber) and 315m (Red)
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
        color = light_colors.get(item.get("load_light", "GREEN_OK"), "#16A34A")
        bar_w = max(2.0, plot_w * (mins / max_mins))
        label = f"[{line}] {item.get('player_name', '')}"
        parts.append(f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" fill="#1E293B">{escape(label)}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y + 4}" width="{plot_w}" height="16" rx="4" fill="#F1F5F9"/>')
        parts.append(f'<rect x="{left_pad}" y="{y + 4}" width="{bar_w:.1f}" height="16" rx="4" fill="{color}" fill-opacity="0.88"/>')
        parts.append(
            f'<text x="{left_pad + bar_w + 8:.1f}" y="{y + 15}" font-size="11" font-weight="600" fill="{color}">{mins}m ({games}场)</text>'
        )

    if not items:
        parts.append(f'<text x="{width/2:.1f}" y="{height/2:.1f}" text-anchor="middle" font-size="13" fill="#94A3B8">过去14天无出场负荷记录</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _configure_matplotlib_cjk():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Prioritize CJK-capable sans-serif fonts so Chinese + English labels render cleanly.
    preferred = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "PingFang SC",
        "Hiragino Sans GB",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in preferred if f in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_radar_png(
    out_path: Path,
    title: str,
    subtitle: str,
    axes: List[Dict[str, Any]],
    series: List[Dict[str, Any]],
) -> bool:
    """Render high-DPI PNG twin of radar chart via Matplotlib (fails gracefully if unavailable)."""
    try:
        plt = _configure_matplotlib_cjk()
        import numpy as np
    except Exception:
        return False

    n = len(axes)
    if n < 3:
        return False

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(8.4, 7.0), subplot_kw={"polar": True}, dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8, color="#94A3B8")
    ax.set_rlabel_position(14)
    ax.grid(color="#E2E8F0", linewidth=0.9)
    ax.spines["polar"].set_color("#CBD5E1")

    labels = [f"{a.get('label_zh', a.get('key', ''))}\n({a.get('label_en', '')})" if a.get("label_en") else str(a.get("label_zh", "")) for a in axes]
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=9.5, color="#1E293B", fontweight="normal")
    ax.tick_params(axis="x", pad=22)

    for s_idx, s in enumerate(series):
        vals = s.get("values", [])
        if len(vals) != n:
            continue
        st = STYLE_MAP.get(s.get("style", f"player_{s_idx % 5}"), STYLE_MAP["actual"])
        v_closed = [float(v) for v in vals] + [float(vals[0])]
        ls = "--" if st["dash"] else "-"
        marker = "D" if st["marker"] == "diamond" else ("o" if st["marker"] == "circle" else None)
        ax.plot(
            angles_closed,
            v_closed,
            color=st["stroke"],
            linewidth=st["width"] * 0.85,
            linestyle=ls,
            marker=marker,
            markersize=4.5,
            markerfacecolor="#FFFFFF",
            markeredgewidth=1.5,
            label=s["name"],
        )
        ax.fill(angles_closed, v_closed, color=st["fill"], alpha=st["fill_opacity"])

    fig.suptitle(title, fontsize=13.5, fontweight="bold", color="#0F172A", y=0.97)
    ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=34)
    if series:
        ncol = 2 if len(series) > 2 else len(series)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=ncol, frameon=False, fontsize=9)

    fig.tight_layout(rect=[0.04, 0.04, 0.96, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def save_workload_png(out_path: Path, title: str, subtitle: str, workload: List[Dict[str, Any]], max_items: int = 16) -> bool:
    try:
        plt = _configure_matplotlib_cjk()
    except Exception:
        return False

    items = workload[:max_items]
    if not items:
        return False

    light_colors = {"RED_HIGH_RISK": "#DC2626", "AMBER_WATCH": "#D97706", "GREEN_OK": "#16A34A"}
    labels = [f"[{x.get('line', '')}] {x.get('player_name', '')}" for x in items][::-1]
    vals = [int(x.get("mins_14d", 0)) for x in items][::-1]
    colors = [light_colors.get(x.get("load_light", "GREEN_OK"), "#16A34A") for x in items][::-1]
    games = [int(x.get("games_14d", 0)) for x in items][::-1]

    fig_h = max(3.6, 0.36 * len(items) + 1.8)
    fig, ax = plt.subplots(figsize=(8.2, fig_h), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, vals, color=colors, height=0.64, alpha=0.9)
    ax.axvline(225, color="#D97706", linestyle="--", linewidth=1.2, label="225m 黄灯警戒")
    ax.axvline(315, color="#DC2626", linestyle="--", linewidth=1.2, label="315m 红灯高危")
    max_x = max([420] + [v + 45 for v in vals])
    ax.set_xlim(0, max_x)

    for bar, v, g, c in zip(bars, vals, games, colors):
        ax.text(v + 6, bar.get_y() + bar.get_height() / 2, f"{v}m ({g}场)", va="center", fontsize=8.5, fontweight="bold", color=c)

    ax.set_xlabel("过去14天全赛事累计出场分钟", fontsize=9.5, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="y", labelsize=9, colors="#1E293B")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def _select_quadrant_players(players: List[Dict[str, Any]], max_n: int = 16) -> List[Dict[str, Any]]:
    """Select active rotation players & all flagged risk/Q4 players so 1m cameos do not clutter Q1."""
    shown = [
        p for p in players
        if p.get("risk_tier") != "GREEN_READY"
        or p.get("quadrant") != "Q1_FRESH_STRONG"
        or int(p.get("raw_mins_14d") or 0) >= 30
    ]
    if not shown:
        shown = list(players)
    # Keep highest-risk / flagged players first, then highest 14d load, capped cleanly at max_n
    shown.sort(key=lambda p: (
        0 if p.get("risk_tier") == "RED_HIGH_RISK" else (1 if p.get("risk_tier") == "AMBER_WATCH" else (2 if p.get("quadrant") != "Q1_FRESH_STRONG" else 3)),
        p.get("readiness_score", 100.0),
    ))
    return shown[:max_n]


def _short_quadrant_label(p: Dict[str, Any]) -> str:
    parts = str(p["player_name"]).split()
    short_name = parts[-1] if parts else str(p["player_name"])
    if len(short_name) <= 3 and len(parts) >= 2:
        short_name = f"{parts[0][0]}.{short_name}"
    return f"{short_name}({p['tactical_role']})"


def _compute_quadrant_bounds(shown: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    xs = [float(p["physiological_freshness"]) for p in shown] if shown else [68.0]
    ys = [float(p["athletic_trend_score"]) for p in shown] if shown else [65.0]
    x_min = max(15.0, min(40.0, math.floor((min(xs) - 7.0) / 5.0) * 5.0))
    x_max = 100.0
    y_min = max(20.0, min(45.0, math.floor((min(ys) - 7.0) / 5.0) * 5.0))
    y_max = min(100.0, max(92.0, math.ceil((max(ys) + 6.0) / 5.0) * 5.0))
    return x_min, x_max, y_min, y_max


def _place_non_overlapping_labels(
    points: List[Tuple[float, float, str]],
    box_x0: float,
    box_y0: float,
    box_x1: float,
    box_y1: float,
    char_w: float,
    lbl_h: float,
) -> List[Tuple[float, float, str, bool]]:
    """
    Deterministic greedy 2D label placement in pixel/data coordinates (y increases downward for SVG or upward if inverted).
    Returns list of (lx, ly, anchor['start'|'end'], needs_leader).
    """
    placed_boxes: List[Tuple[float, float, float, float]] = []
    # Reserve the 4 corner quadrant titles so player labels never collide with them
    corner_h = lbl_h * 1.9
    corner_w = char_w * 20.0
    placed_boxes.extend([
        (box_x0, box_y0, box_x0 + corner_w, box_y0 + corner_h),
        (box_x1 - corner_w, box_y0, box_x1, box_y0 + corner_h),
        (box_x0, box_y1 - corner_h, box_x0 + corner_w, box_y1),
        (box_x1 - corner_w, box_y1 - corner_h, box_x1, box_y1),
    ])

    def _overlap_area(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ox * oy

    # Candidate offsets (dx_sign, dy_px, radius_mult) around each dot
    offsets = [
        (1, -lbl_h * 0.8, 1.0),
        (-1, -lbl_h * 0.8, 1.0),
        (1, lbl_h * 1.15, 1.0),
        (-1, lbl_h * 1.15, 1.0),
        (1, -lbl_h * 1.95, 1.4),
        (-1, -lbl_h * 1.95, 1.4),
        (1, lbl_h * 2.25, 1.4),
        (-1, lbl_h * 2.25, 1.4),
        (1, -lbl_h * 3.1, 2.0),
        (-1, -lbl_h * 3.1, 2.0),
        (1, lbl_h * 3.35, 2.0),
        (-1, lbl_h * 3.35, 2.0),
        (1, 0.0, 2.5),
        (-1, 0.0, 2.5),
        (1, -lbl_h * 4.3, 2.8),
        (-1, -lbl_h * 4.3, 2.8),
        (1, lbl_h * 4.5, 2.8),
        (-1, lbl_h * 4.5, 2.8),
    ]

    results: List[Tuple[float, float, str, bool]] = []
    # Also avoid placing labels directly over other dots
    dot_pad = lbl_h * 0.55
    for px, py, lbl in points:
        w = max(len(lbl) * char_w, char_w * 5.0)
        best_cost = float("inf")
        best_choice = (px + 8.0, py - lbl_h * 0.6, "start", False, (px + 8.0, py - lbl_h, px + 8.0 + w, py))

        for sgn, dy, rmult in offsets:
            dx_base = (8.0 if rmult <= 1.2 else 14.0 * rmult) * sgn
            lx = px + dx_base
            ly = py + dy
            anchor = "start" if sgn > 0 else "end"
            bx0 = lx if anchor == "start" else lx - w
            bx1 = lx + w if anchor == "start" else lx
            by0 = ly - lbl_h * 0.85
            by1 = ly + lbl_h * 0.25

            # Clamp softly within plot bounds
            out_pen = 0.0
            if bx0 < box_x0 + 3.0:
                out_pen += (box_x0 + 3.0 - bx0) * 80.0
            if bx1 > box_x1 - 3.0:
                out_pen += (bx1 - (box_x1 - 3.0)) * 80.0
            if by0 < box_y0 + 3.0:
                out_pen += (box_y0 + 3.0 - by0) * 80.0
            if by1 > box_y1 - 3.0:
                out_pen += (by1 - (box_y1 - 3.0)) * 80.0

            cand_box = (bx0 - 2.0, by0 - 1.5, bx1 + 2.0, by1 + 1.5)
            ov = sum(_overlap_area(cand_box, pb) for pb in placed_boxes)
            dot_ov = sum(
                _overlap_area(cand_box, (ox - dot_pad, oy - dot_pad, ox + dot_pad, oy + dot_pad))
                for ox, oy, _ in points
                if (ox != px or oy != py)
            )
            dist_cost = math.hypot(lx - px, ly - py) * 0.45
            cost = ov * 12.0 + dot_ov * 6.0 + out_pen + dist_cost
            if cost < best_cost:
                best_cost = cost
                needs_leader = math.hypot(lx - px, ly - py) > lbl_h * 1.45
                best_choice = (lx, ly, anchor, needs_leader, cand_box)

        lx, ly, anchor, needs_leader, chosen_box = best_choice
        placed_boxes.append(chosen_box)
        results.append((lx, ly, anchor, needs_leader))
    return results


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
    shown = _select_quadrant_players(players, max_n=16)
    x_min, x_max, y_min, y_max = _compute_quadrant_bounds(shown)

    def sx(v: float) -> float:
        r = max(0.0, min(1.0, (float(v) - x_min) / max(x_max - x_min, 1.0)))
        return pad_l + r * plot_w

    def sy(v: float) -> float:
        r = max(0.0, min(1.0, (float(v) - y_min) / max(y_max - y_min, 1.0)))
        return pad_t + (1.0 - r) * plot_h

    x_cut = sx(68.0)
    y_cut = sy(65.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="100%" height="100%" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{width/2:.1f}" y="27" text-anchor="middle" font-family={FONT_STACK} font-size="15.5" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="47" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" fill="#64748B">{escape(subtitle)}</text>',
        # 4 Quadrant subtle backgrounds
        f'<rect x="{x_cut:.1f}" y="{pad_t}" width="{pad_l + plot_w - x_cut:.1f}" height="{y_cut - pad_t:.1f}" fill="#F0FDF4"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{x_cut - pad_l:.1f}" height="{y_cut - pad_t:.1f}" fill="#FFFBEB"/>',
        f'<rect x="{pad_l}" y="{y_cut:.1f}" width="{x_cut - pad_l:.1f}" height="{pad_t + plot_h - y_cut:.1f}" fill="#FEF2F2"/>',
        f'<rect x="{x_cut:.1f}" y="{y_cut:.1f}" width="{pad_l + plot_w - x_cut:.1f}" height="{pad_t + plot_h - y_cut:.1f}" fill="#FFF7ED"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#CBD5E1" stroke-width="1"/>',
        f'<line x1="{x_cut:.1f}" y1="{pad_t}" x2="{x_cut:.1f}" y2="{pad_t + plot_h}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        f'<line x1="{pad_l}" y1="{y_cut:.1f}" x2="{pad_l + plot_w}" y2="{y_cut:.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        # Quadrant corner labels
        f'<text x="{pad_l + plot_w - 8}" y="{pad_t + 16}" text-anchor="end" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#15803D">Q1 充沛稳健 (正常首发)</text>',
        f'<text x="{pad_l + 8}" y="{pad_t + 16}" text-anchor="start" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#B45309">Q2 负荷过载 (60m保护换人)</text>',
        f'<text x="{pad_l + 8}" y="{pad_t + plot_h - 8}" text-anchor="start" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#B91C1C">Q3 疲劳崩盘 (高危/轮休)</text>',
        f'<text x="{pad_l + plot_w - 8}" y="{pad_t + plot_h - 8}" text-anchor="end" font-family={FONT_STACK} font-size="10.5" font-weight="600" fill="#C2410C">Q4 非赛程滑坡 (触发第10项核查)</text>',
    ]

    # Adaptive axis ticks
    x_ticks = sorted({int(x_min), 68, 100} | {v for v in range(20, 101, 10) if x_min <= v <= x_max and abs(v - 68) >= 5})
    for xv in x_ticks:
        px = sx(xv)
        parts.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-family={FONT_STACK} font-size="10" fill="#64748B">{xv}</text>')
    y_ticks = sorted({int(y_min), 65, int(y_max)} | {v for v in range(20, 101, 10) if y_min <= v <= y_max and abs(v - 65) >= 4})
    for yv in y_ticks:
        py = sy(yv)
        parts.append(f'<text x="{pad_l - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-family={FONT_STACK} font-size="10" fill="#64748B">{yv}</text>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" font-weight="600" fill="#334155">生理负荷充沛度 (Banister 分位置/年龄/强度, 0-100 →)</text>')
    parts.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family={FONT_STACK} font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">个体运动机能趋势 (Kalman/对抗/跑动, 0-100 →)</text>')

    tier_colors = {"RED_HIGH_RISK": "#DC2626", "AMBER_WATCH": "#D97706", "GREEN_READY": "#16A34A"}
    pts = [(sx(p["physiological_freshness"]), sy(p["athletic_trend_score"]), _short_quadrant_label(p)) for p in shown]
    placements = _place_non_overlapping_labels(pts, pad_l, pad_t, pad_l + plot_w, pad_t + plot_h, char_w=5.8, lbl_h=12.5)

    for p, (px, py, lbl), (lx, ly, anchor, needs_leader) in zip(shown, pts, placements):
        if needs_leader:
            parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{lx:.1f}" y2="{ly - 3.0:.1f}" stroke="#94A3B8" stroke-width="0.9" stroke-opacity="0.75"/>')
    for p, (px, py, lbl), (lx, ly, anchor, _) in zip(shown, pts, placements):
        col = tier_colors.get(p.get("risk_tier", "GREEN_READY"), "#2563EB")
        rad = 6.5 if p.get("risk_tier") != "GREEN_READY" else 5.0
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" fill-opacity="0.9" stroke="#FFFFFF" stroke-width="1.3"/>')
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family={FONT_STACK} font-size="9.5" font-weight="600" fill="#1E293B">{escape(lbl)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def save_readiness_quadrant_png(
    out_path: Path,
    title: str,
    subtitle: str,
    players: List[Dict[str, Any]],
) -> bool:
    """Render 160-DPI PNG twin of the Engine 2.5 4-quadrant ML readiness scatter chart with collision-free labels."""
    try:
        plt = _configure_matplotlib_cjk()
    except Exception:
        return False

    shown = _select_quadrant_players(players, max_n=16)
    x_min, x_max, y_min, y_max = _compute_quadrant_bounds(shown)
    y_span = max(y_max - y_min, 1.0)
    y_cut_frac = max(0.0, min(1.0, (65.0 - y_min) / y_span))

    fig, ax = plt.subplots(figsize=(8.6, 5.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Quadrant backgrounds
    ax.axvspan(68, x_max, ymin=y_cut_frac, ymax=1.0, color="#F0FDF4", alpha=0.85, zorder=0)
    ax.axvspan(x_min, 68, ymin=y_cut_frac, ymax=1.0, color="#FFFBEB", alpha=0.85, zorder=0)
    ax.axvspan(x_min, 68, ymin=0.0, ymax=y_cut_frac, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvspan(68, x_max, ymin=0.0, ymax=y_cut_frac, color="#FFF7ED", alpha=0.85, zorder=0)
    ax.axvline(68, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
    ax.axhline(65, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)

    ax.text(x_max - 0.8, y_max - 1.0, "Q1 充沛稳健", ha="right", va="top", fontsize=9, fontweight="bold", color="#15803D")
    ax.text(x_min + 0.8, y_max - 1.0, "Q2 负荷过载 (60m保护)", ha="left", va="top", fontsize=9, fontweight="bold", color="#B45309")
    ax.text(x_min + 0.8, y_min + 1.0, "Q3 疲劳崩盘 (高危/轮休)", ha="left", va="bottom", fontsize=9, fontweight="bold", color="#B91C1C")
    ax.text(x_max - 0.8, y_min + 1.0, "Q4 非赛程滑坡 (第10项核查)", ha="right", va="bottom", fontsize=9, fontweight="bold", color="#C2410C")

    # Project to virtual pixel canvas (700x400) for collision-free label placement, then invert back to data coords
    vw, vh = 700.0, 400.0
    def _to_px(x_val: float, y_val: float) -> Tuple[float, float]:
        px = (x_val - x_min) / max(x_max - x_min, 1.0) * vw
        py = (1.0 - (y_val - y_min) / y_span) * vh
        return px, py

    def _to_data(px: float, py: float) -> Tuple[float, float]:
        x_val = x_min + (px / vw) * (x_max - x_min)
        y_val = y_min + (1.0 - py / vh) * y_span
        return x_val, y_val

    tier_colors = {"RED_HIGH_RISK": "#DC2626", "AMBER_WATCH": "#D97706", "GREEN_READY": "#16A34A"}
    pts_px = []
    coords_data = []
    for p in shown:
        x = max(x_min + 0.5, min(x_max - 0.5, float(p["physiological_freshness"])))
        y = max(y_min + 0.5, min(y_max - 0.5, float(p["athletic_trend_score"])))
        lbl = _short_quadrant_label(p)
        px, py = _to_px(x, y)
        pts_px.append((px, py, lbl))
        coords_data.append((x, y, lbl))

    placements = _place_non_overlapping_labels(pts_px, 0.0, 0.0, vw, vh, char_w=5.9, lbl_h=13.5)

    for p, (x, y, lbl), (lx_px, ly_px, anchor, needs_leader) in zip(shown, coords_data, placements):
        col = tier_colors.get(p.get("risk_tier", "GREEN_READY"), "#2563EB")
        sz = 88 if p.get("risk_tier") != "GREEN_READY" else 56
        ax.scatter([x], [y], s=sz, color=col, edgecolors="#FFFFFF", linewidths=1.2, zorder=3)
        lx, ly = _to_data(lx_px, ly_px - 3.0)
        ha = "left" if anchor == "start" else "right"
        if needs_leader:
            ax.plot([x, lx], [y, ly], color="#94A3B8", linewidth=0.85, alpha=0.75, zorder=2)
        ax.text(
            lx, ly, lbl,
            fontsize=8.2,
            fontweight="bold" if p.get("risk_tier") != "GREEN_READY" else "normal",
            color="#1E293B",
            ha=ha,
            va="center",
            zorder=4,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.65},
        )

    ax.set_xlabel("生理负荷充沛度 (Banister 分位置/年龄/强度, 0-100)", fontsize=9.5, color="#334155")
    ax.set_ylabel("个体运动机能趋势 (Kalman/对抗/跑动代理, 0-100)", fontsize=9.5, color="#334155")
    ax.spines["top"].set_color("#CBD5E1")
    ax.spines["right"].set_color("#CBD5E1")
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(labelsize=8.5, colors="#475569")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=9, color="#64748B", pad=8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def generate_all_charts(report: Dict[str, Any], charts_dir: Path, team_key: str) -> Dict[str, Dict[str, Any]]:
    """Generate SVG + PNG charts for Team, Five Channels, Pre-Match Preview, Post-Match Review, 4 Lines, and Engine 2 Fatigue."""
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

    # 1. Team 7-Axis Radar
    tr = radars.get("team_radar")
    if tr:
        e1t = report.get("engine1", {}).get("team_engine1", {})
        sub = f"覆盖 {e1t.get('matches_total', 0)} 场 (含xG {e1t.get('matches_with_xg', 0)} 场) | 贝叶斯平滑NPxG {e1t.get('bayesian_smoothed_npxg_pm', 0)} vs NPxGA {e1t.get('bayesian_smoothed_npxga_pm', 0)}"
        _emit_radar("team_radar", f"{team_key}_team_radar", f"{team_name} 赛季技战术 7 维雷达图", sub, tr["axes"], tr["radar_series"])

    # 2. Five-Channel Spatial Radar
    fcr = radars.get("five_channels_radar")
    if fcr:
        sub = f"11v11 非点球射门横向五通道切片 | 满标尺 = {fcr.get('scale_max_npxg', 1.0)} NPxG"
        _emit_radar("five_channels_radar", f"{team_key}_channels_radar", f"{team_name} 横向五通道攻防切片雷达图", sub, fcr["axes"], fcr["radar_series"])

    # 3. Pre-Match Preview Radar (Expected Value)
    prev = report.get("match_preview", {})
    if prev.get("available"):
        fx = prev["fixture"]
        hl = prev["match_expected"]["headline"]
        sub = (
            f"{fx['competition']} | {fx['venue_label']} vs {fx['opponent']} | "
            f"期望NPxG {hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f} (净值 {hl['expected_net_npxg']:+.2f})"
        )
        _emit_radar("match_preview_radar", f"{team_key}_match_preview_radar", f"{team_name} 赛前预测雷达图：本场期望值 vs 赛季基准", sub, prev["axes"], prev["radar_series"])

    # 4. Post-Match Review Radar (Actual + Post-Match Adjusted + Pre-Match Expected)
    rev = report.get("match_review", {})
    if rev.get("available"):
        mi = rev["match_info"]
        hl = rev["headline"]
        sub = (
            f"{mi['competition']} | {mi['venue_label']} vs {mi['opponent']} ({mi['score']}) | "
            f"实际NPxG {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 赛后修正 {hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}"
        )
        _emit_radar("match_review_radar", f"{team_key}_match_review_radar", f"{team_name} 赛后复盘雷达图：本场实际值 vs 赛后修正值", sub, rev["axes"], rev["radar_series"])

    # 5. Four-Line Player Radars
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

    # 6. Engine 2 Fatigue Workload Chart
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

    # 7. Engine 2.5 ML Athletic Readiness Quadrant Chart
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


def _chart_md_block(art: Optional[Dict[str, Any]], prefer_png: bool = True) -> str:
    if not art:
        return ""
    img_path = art["png_rel"] if (prefer_png and art.get("png_rel")) else art["svg_rel"]
    alt = art.get("title", "Radar Chart")
    links = [f"[SVG矢量图]({art['svg_rel']})"]
    if art.get("png_rel"):
        links.append(f"[PNG高清图]({art['png_rel']})")
    return f"![{alt}]({img_path})\n\n> 图表文件：{' | '.join(links)}\n"


def _fmt_axis_raw(ax_key: str, val: float) -> str:
    if ax_key == "half_pitch_tilt":
        return f"{val:.1%}"
    if ax_key in ("set_play_xg_diff", "finishing_edge", "gk_goals_prevented"):
        return f"{val:+.2f}"
    return f"{val:.2f}"


def _fmt_axis_delta(ax_key: str, val: float) -> str:
    if ax_key == "half_pitch_tilt":
        return f"{val:+.1%}"
    return f"{val:+.2f}"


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
        f"| 数据源铁律 | FotMob 单源（含 xG/xGOT/Shotmap/Lineup） + Transfermarkt 伤病辅源 |",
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

    def _fmt_ml_badge_md(p: Dict[str, Any]) -> str:
        sc = p.get("ml_readiness_score")
        if sc is None:
            return "—"
        tier = p.get("ml_risk_tier", "GREEN_READY")
        quad = p.get("ml_quadrant", "")
        icon = "🔴" if tier == "RED_HIGH_RISK" else ("🟡" if tier == "AMBER_WATCH" else "🟢")
        qtag = quad.split("_")[0] if quad else ""
        return f"{sc:.1f} {icon}{qtag}"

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
                f"{_fmt_axis_raw(ak, r['baseline_raw'])} / {r['baseline_score']:.1f} | "
                f"**{_fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f}** | "
                f"{_fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f}分) |"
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
                f"| {r['axis_zh']} | {_fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f} | "
                f"**{_fmt_axis_raw(ak, r['actual_raw'])} / {r['actual_score']:.1f}** | "
                f"**{_fmt_axis_raw(ak, r['adjusted_raw'])} / {r['adjusted_score']:.1f}** | "
                f"{_fmt_axis_delta(ak, r['actual_vs_expected_raw'])} | {_fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])} | {r['attribution']} |"
            )

        # Post-Match Engine 2.5 Player Physical Audit table (strictly causal Pre -> In-Match -> Post)
        pa = review.get("post_match_physical_audit")
        if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
            pas = pa.get("summary", {})
            inj_list = ", ".join(pas.get("injured_sub_outs", [])) or "无"
            down_list = ", ".join(pas.get("quadrant_downgrades", [])) or "无"
            lines.extend([
                "",
                "#### 3.2.1 引擎 2.5 单场球员体能与运动机能迁移审计（赛前无泄露 → 场内消耗/实测 → 赛后更新）",
                "",
                f"- **审计摘要**：本场出场 `{pas.get('players_appeared', 0)}` 人 ｜ 伤退事件：`{inj_list}` ｜ 象限降级：`{down_list}` ｜ 外场≥30m 均态 `y_ath = {pas.get('avg_outfield_y_ath_30m', 0):+.3f}`",
                "",
                "| 球员 | 角色 | 分钟 | 等效负荷 | 当场 y_ath | 伤退 | 赛前就绪 | 赛后就绪 (Δ) | 象限迁移 |",
                "|---|---|---:|---:|---:|---|---:|---:|---|",
            ])
            for ar in pa["player_audit_rows"]:
                pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
                post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
                dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
                lines.append(
                    f"| **{ar['player_name']}** | {ar['tactical_role']} | {ar['minutes_played']}m | {ar['eq_load_this_match']:.1f}m | "
                    f"{ar['observed_y_ath']:+.2f} | {'⚠️ 是' if ar['injured_sub_out'] else '否'} | {pre_s} | **{post_s}**{dlt_s} | {ar['quadrant_shift']} |"
                )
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
                        f"{_fmt_val(p['consistency_cv'], '{:.4f}')} | {p['gk_goals_prevented']:+.2f} | {p['pass_acc_pct']:.1f}% | "
                        f"{p['progression_passes_p90']:.2f} | {_fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')} | {p['cards_p90']:.2f} | {_fmt_ml_badge_md(p)} | {inj} |"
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
                        f"{_fmt_val(p['consistency_cv'], '{:.3f}')} | {_fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')} | "
                        f"{p['gs_weighted_xg_p90']:.2f} | {p['finishing_xgot_minus_xg']:+.2f} | {p['gs_weighted_xa_p90']:.2f} | {p['chances_created_p90']:.2f} | "
                        f"{p['pass_acc_pct']:.1f}% | {p['progression_passes_p90']:.2f} | {p['dribbles_succ_p90']:.2f} | {p['possession_lost_p90']:.2f} | "
                        f"{p['def_actions_p90']:.2f} | {p['dribbled_past_p90']:.2f} | {p['aerials_won_p90']:.2f} | {p['fouls_drawn_p90']:.2f} | "
                        f"{p['errors_led_shot']} | {phys} | {_fmt_ml_badge_md(p)} | {inj} |"
                    )
            lines.append("")

    # Section 5: Engine 2 Fatigue & Workload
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
        f"| 相对对手休息差 (`Rest Diff`) | `{_fmt_val(up.get('rest_diff_vs_opponent_hours'), '{:+.1f} h')}` | 正值我方占优，负值对手体能占优 |",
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

    # Section 5.3: Engine 2.5 ML Individual Athletic Readiness (Public-Data Driven)
    ml2 = report.get("engine2_ml_readiness", {})
    gate10_triggers: List[str] = []
    if isinstance(ml2, dict) and ml2.get("available") and ml2.get("players"):
        lines.extend([
            "",
            "### 5.3 引擎 2.5：个体体能就绪度与运动机能衰减 ML 评估（100% 公开连贯数据）",
            "",
        ])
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

        # Section 5.4: Deterministic Rotation & 60m Protection Action Plan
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

    # Section 6: Mandatory 10th Manual Veto Gate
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


def render_html_report(report: Dict[str, Any], artifacts: Dict[str, Dict[str, Any]]) -> str:
    """Render standalone, zero-CDN, interactive-ready HTML executive dashboard with inline SVG radars & MECE tables."""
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

    def _fmt_ml_badge_html(p: Dict[str, Any]) -> str:
        sc = p.get("ml_readiness_score")
        if sc is None:
            return "<span class='muted'>—</span>"
        tier = p.get("ml_risk_tier", "GREEN_READY")
        quad = str(p.get("ml_quadrant", "")).split("_")[0]
        cls = "badge-red" if tier == "RED_HIGH_RISK" else ("badge-amber" if tier == "AMBER_WATCH" else "badge-green")
        return f"<span class='badge {cls}'>{sc:.1f} {escape(quad)}</span>"

    # Build Pre-Match section HTML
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
                f"<td>{_fmt_axis_raw(ak, r['baseline_raw'])} <span class='score-pill'>{r['baseline_score']:.1f}</span></td>"
                f"<td class='highlight-blue'><strong>{_fmt_axis_raw(ak, r['expected_raw'])}</strong> <span class='score-pill blue'>{r['expected_score']:.1f}</span></td>"
                f"<td>{_fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f})</td></tr>"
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
        """
    else:
        preview_html = f"<div class='empty'>{escape(preview.get('reason', '暂无下轮赛程'))}</div>"

    # Build Post-Match Review HTML
    if review.get("available"):
        mi = review["match_info"]
        hl = review["headline"]
        bp = review["bayesian_posterior_update"]
        rev_rows = []
        for r in review.get("comparison_table", []):
            ak = r["axis_key"]
            rev_rows.append(
                f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
                f"<td>{_fmt_axis_raw(ak, r['expected_raw'])} <span class='score-pill'>{r['expected_score']:.1f}</span></td>"
                f"<td class='highlight-red'><strong>{_fmt_axis_raw(ak, r['actual_raw'])}</strong> <span class='score-pill red'>{r['actual_score']:.1f}</span></td>"
                f"<td class='highlight-teal'><strong>{_fmt_axis_raw(ak, r['adjusted_raw'])}</strong> <span class='score-pill teal'>{r['adjusted_score']:.1f}</span></td>"
                f"<td>{_fmt_axis_delta(ak, r['actual_vs_expected_raw'])}</td>"
                f"<td>{_fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])}</td>"
                f"<td class='muted-sm'>{escape(r['attribution'])}</td></tr>"
            )
        audit_html = ""
        pa = review.get("post_match_physical_audit")
        if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
            arows = []
            for ar in pa["player_audit_rows"]:
                pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
                post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
                dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
                cls = "badge-red" if ar.get("post_risk_tier") == "RED_HIGH_RISK" else ("badge-amber" if ar.get("post_risk_tier") == "AMBER_WATCH" else "badge-green")
                arows.append(
                    f"<tr><td><strong>{escape(ar['player_name'])}</strong></td><td>{escape(ar['tactical_role'])}</td>"
                    f"<td>{ar['minutes_played']}m</td><td>{ar['eq_load_this_match']:.1f}m</td>"
                    f"<td>{ar['observed_y_ath']:+.2f}</td><td>{'⚠️ 伤退' if ar['injured_sub_out'] else '正常'}</td>"
                    f"<td>{pre_s}</td><td><strong>{post_s}</strong><span class='muted'>{dlt_s}</span></td>"
                    f"<td><span class='badge {cls}'>{escape(ar['quadrant_shift'])}</span></td></tr>"
                )
            audit_html = f"""
            <div class="table-card" style="margin-top:16px">
              <h3>引擎 2.5 单场球员体能与运动机能迁移审计（赛前无泄露 → 场内实测 → 赛后更新）</h3>
              <div class="table-scroll">
                <table>
                  <thead><tr><th>球员</th><th>角色</th><th>分钟</th><th>等效负荷</th><th>实测 y_ath</th><th>伤退</th><th>赛前就绪</th><th>赛后就绪(Δ)</th><th>象限迁移</th></tr></thead>
                  <tbody>{''.join(arows)}</tbody>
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
        {audit_html}
        """
    else:
        review_html = f"<div class='empty'>{escape(review.get('reason', '暂无赛后复盘数据'))}</div>"

    # Five channels table
    ch_rows = []
    for ch in radars.get("five_channels_radar", {}).get("table_rows", []):
        net_cls = "pos" if ch["net_npxg"] >= 0 else "neg"
        ch_rows.append(
            f"<tr><td><strong>{escape(ch['channel_zh'])}</strong> ({escape(ch['channel_en'])})</td>"
            f"<td>{ch['npxg_for']:.2f}</td><td>{ch['shots_for']}</td><td>{ch['npxg_per_shot_for']:.3f}</td>"
            f"<td>{ch['npxg_against']:.2f}</td><td>{ch['shots_against']}</td>"
            f"<td class='{net_cls}'><strong>{ch['net_npxg']:+.2f}</strong></td></tr>"
        )

    # Four-line players HTML
    line_blocks = []
    plines = radars.get("player_line_radars", {})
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
                inj = f"{escape(str(p['current_tm_injury']))}" if p["current_tm_injury"] != "None" else "健康"
                if line == "GK":
                    p_rows.append(
                        f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{p['window_mins']}</td><td>{p['availability_squad_pct']:.1f}%</td>"
                        f"<td>{p['rating_avg_15m']:.2f}</td><td>{_fmt_val(p['consistency_cv'], '{:.4f}')}</td><td>{p['gk_goals_prevented']:+.2f}</td>"
                        f"<td>{p['pass_acc_pct']:.1f}%</td><td>{p['progression_passes_p90']:.2f}</td><td>{_fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')}</td>"
                        f"<td>{_fmt_ml_badge_html(p)}</td><td>{inj}</td></tr>"
                    )
                else:
                    phys = f"{p['distance_km_p90']:.1f}km" if p["physical_mode"] == "tracking" and p["distance_km_p90"] is not None else f"{p['high_intensity_events_p90']:.1f}事件"
                    p_rows.append(
                        f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{p['window_mins']}</td><td>{p['availability_squad_pct']:.0f}%</td>"
                        f"<td>{p['rating_avg_15m']:.2f}</td><td>{_fmt_val(p['consistency_cv'], '{:.3f}')}</td><td>{_fmt_val(p['on_off_npxg_diff_p90'], '{:+.2f}')}</td>"
                        f"<td>{p['gs_weighted_xg_p90']:.2f}</td><td>{p['finishing_xgot_minus_xg']:+.2f}</td><td>{p['gs_weighted_xa_p90']:.2f}</td>"
                        f"<td>{p['pass_acc_pct']:.1f}%</td><td>{p['progression_passes_p90']:.2f}</td><td>{p['dribbles_succ_p90']:.2f}/{p['possession_lost_p90']:.1f}</td>"
                        f"<td>{p['def_actions_p90']:.2f}/{p['dribbled_past_p90']:.2f}</td><td>{p['aerials_won_p90']:.2f}</td><td>{phys}</td>"
                        f"<td>{_fmt_ml_badge_html(p)}</td><td>{inj}</td></tr>"
                    )
            if line == "GK":
                thead = "<tr><th>球员</th><th>分钟</th><th>出勤%</th><th>评分</th><th>CV</th><th>拯救</th><th>传球%</th><th>推进</th><th>On-Off</th><th>ML就绪</th><th>伤病</th></tr>"
            else:
                thead = "<tr><th>球员</th><th>分钟</th><th>出勤%</th><th>评分</th><th>CV</th><th>On-Off</th><th>xG/90</th><th>射术</th><th>xA/90</th><th>传球%</th><th>推进</th><th>过人/丢球</th><th>防守/被过</th><th>争顶</th><th>体能</th><th>ML就绪</th><th>伤病</th></tr>"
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

    # Workload rows
    wl_rows = []
    for w in e2.get("player_14d_workload_board", []) if isinstance(e2, dict) else []:
        cls = "badge-red" if w["load_light"] == "RED_HIGH_RISK" else ("badge-amber" if w["load_light"] == "AMBER_WATCH" else "badge-green")
        wl_rows.append(
            f"<tr><td><strong>{escape(w['player_name'])}</strong></td><td>{escape(w['line'])}</td>"
            f"<td>{w['mins_14d']}</td><td>{w['games_14d']}</td><td><span class='badge {cls}'>{escape(w['load_light'])}</span></td></tr>"
        )

    # Engine 2.5 ML Athletic Readiness HTML + KPI Card + Rotation Action Plan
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
            cls = "badge-red" if p["risk_tier"] == "RED_HIGH_RISK" else ("badge-amber" if p["risk_tier"] == "AMBER_WATCH" else "badge-green")
            ci = p.get("readiness_ci80", [0, 100])
            drv = escape("；".join(p.get("top_drivers", [])[:2]))
            ml_rows.append(
                f"<tr><td><strong>{escape(p['player_name'])}</strong></td>"
                f"<td>{escape(p['tactical_role'])} ({p['role_metabolic_weight']:.2f}×)</td>"
                f"<td>{p['age']}</td>"
                f"<td>{p['raw_mins_14d']}m / {p['eq_mins_14d']:.0f}m</td>"
                f"<td>{p['atl_eq']:.0f} / {p['acwr']:.2f}</td>"
                f"<td>{p['physiological_freshness']:.1f}</td>"
                f"<td>{p['athletic_trend_score']:.1f}</td>"
                f"<td><strong>{p['readiness_score']:.1f}</strong> <span class='muted'>[{ci[0]:.0f},{ci[1]:.0f}]</span></td>"
                f"<td><span class='badge {cls}'>{escape(p['quadrant'])}</span></td>"
                f"<td class='muted-sm'>{drv}</td>"
                f"<td class='muted-sm'>{escape(p['recommended_minutes_cap'])}</td></tr>"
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

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{team} 现代足球技战术与双引擎量化分析报告</title>
<style>
  :root {{
    --bg: #F8FAFC; --card: #FFFFFF; --text: #0F172A; --muted: #64748B; --border: #E2E8F0;
    --red: #C8102E; --blue: #2563EB; --teal: #0D9488; --amber: #D97706; --green: #16A34A;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: {FONT_STACK}; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .container {{ max-width: 1440px; margin: 0 auto; padding: 24px 20px 60px; }}
  header {{ background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #7F1D1D 100%); color: #FFF; padding: 28px 32px; border-radius: 16px; margin-bottom: 24px; }}
  header h1 {{ margin: 0 0 8px; font-size: 24px; }}
  header .sub {{ color: #CBD5E1; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 21px; font-weight: 700; margin-top: 4px; }}
  section {{ margin-bottom: 32px; }}
  h2 {{ font-size: 19px; border-left: 4px solid var(--red); padding-left: 10px; margin: 0 0 14px; }}
  h3 {{ font-size: 15.5px; margin: 0 0 10px; color: #1E293B; }}
  h4 {{ font-size: 13.5px; margin: 12px 0 6px; color: #334155; }}
  .grid-2 {{ display: grid; grid-template-columns: minmax(340px, 1fr) minmax(380px, 1.15fr); gap: 18px; align-items: start; }}
  .grid-2-wide {{ display: grid; grid-template-columns: minmax(340px, 0.95fr) minmax(420px, 1.35fr); gap: 18px; align-items: start; }}
  @media (max-width: 1020px) {{ .grid-2, .grid-2-wide {{ grid-template-columns: 1fr; }} }}
  .chart-card, .table-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .chart-card svg {{ width: 100%; height: auto; display: block; }}
  .table-scroll {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #F1F5F9; text-align: left; white-space: nowrap; }}
  th {{ background: #F8FAFC; color: #475569; font-weight: 600; position: sticky; top: 0; }}
  .muted {{ color: var(--muted); font-size: 11px; }}
  .muted-sm {{ color: var(--muted); font-size: 11px; white-space: normal; min-width: 180px; }}
  .note {{ font-size: 12px; color: #475569; margin: 10px 0 0; }}
  .match-banner {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; padding: 12px 16px; border-radius: 10px; margin-bottom: 14px; font-size: 13.5px; }}
  .blue-banner {{ background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A; }}
  .red-banner {{ background: #FEF2F2; border: 1px solid #FECACA; color: #7F1D1D; }}
  .score-pill {{ display: inline-block; padding: 1px 6px; border-radius: 99px; font-size: 11px; background: #F1F5F9; color: #475569; }}
  .score-pill.blue {{ background: #DBEAFE; color: #1D4ED8; }}
  .score-pill.red {{ background: #FEE2E2; color: #B91C1C; }}
  .score-pill.teal {{ background: #CCFBF1; color: #0F766E; }}
  .pos {{ color: var(--green); }} .neg {{ color: var(--red); }}
  .badge {{ padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600; }}
  .badge-red {{ background: #FEE2E2; color: #B91C1C; }}
  .badge-amber {{ background: #FEF3C7; color: #B45309; }}
  .badge-green {{ background: #DCFCE7; color: #15803D; }}
  .line-section {{ margin-bottom: 20px; }}
  .gate-card {{ background: #FFFBEB; border: 1px solid #FDE68A; border-radius: 12px; padding: 16px 20px; }}
  .empty {{ padding: 20px; text-align: center; color: var(--muted); background: #F8FAFC; border-radius: 10px; }}
</style>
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


def render_match_preview_markdown(
    team_name: str,
    preview: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    chart_files: Optional[Dict[str, Any]] = None,
) -> str:
    """Render standalone MECE Pre-Match Briefing Markdown (Radar + Engine 2.5 Readiness + Rotation + Gate 10)."""
    if not preview.get("available"):
        return f"# {team_name} 赛前预测简报\n\n> {preview.get('reason', '暂无下轮赛程数据。')}\n"

    fx = preview["fixture"]
    exp = preview["match_expected"]
    hl = exp["headline"]
    opp_b = exp["opponent_baseline"]
    fat = exp["fatigue_adjustment"]
    pm_ctx = preview.get("pre_match_readiness_context")
    cf = chart_files or {}

    lines = [
        f"# {team_name}（{fx['venue_label']}）vs {fx['opponent']} — 赛前量化预测简报（MECE 雷达 + 引擎 2.5）",
        "",
        f"- **赛事与开球 UTC**：{fx['competition']} ｜ `{fx.get('kickoff_utc') or '待定'}`",
        f"- **本场期望核心指标**：期望 NPxG **`{hl['expected_npxg_for']:.2f}`** vs 期望 NPxGA **`{hl['expected_npxg_against']:.2f}`**（期望净 NPxG **`{hl['expected_net_npxg']:+.2f}`**）",
        f"- **对手平滑基准**：场均进攻 `{opp_b['opp_smoothed_xg_for']:.3f}` / 场均失防 `{opp_b['opp_smoothed_xg_against']:.3f}`（来源：`{opp_b['source']}`）",
    ]
    if fat.get("ml_bridge_applied"):
        v21m = fat.get("v21_multipliers", {})
        mlod = fat.get("ml_orthogonal_deltas", {})
        lines.append(
            f"- **双层正交体能乘数（V2.1 宏观 → 引擎 2.5 个体融合）**："
            f"进攻 `×{v21m.get('attack_multiplier', 1.0):.3f} → ×{fat['attack_multiplier']:.3f}` (`ML {mlod.get('ml_attack_delta', 0):+.1%}`) ｜ "
            f"防守受压 `×{v21m.get('defense_concede_multiplier', 1.0):.3f} → ×{fat['defense_concede_multiplier']:.3f}` (`ML {mlod.get('ml_defense_delta', 0):+.1%}`) ｜ "
            f"压迫PPDA `×{v21m.get('ppda_multiplier', 1.0):.3f} → ×{fat['ppda_multiplier']:.3f}` (`ML {mlod.get('ml_press_delta', 0):+.1%}`)"
        )
    else:
        lines.append(
            f"- **体能乘数**：进攻 `×{fat['attack_multiplier']:.3f}` / 防守受压 `×{fat['defense_concede_multiplier']:.3f}` / 压迫PPDA `×{fat['ppda_multiplier']:.3f}`"
        )
    lines.append(f"- **体能修正归因**：{'；'.join(fat['reasons'])}")
    lines.append("")

    if cf.get("png") or cf.get("svg"):
        img = cf.get("png") or cf.get("svg")
        lines.extend([
            "## 1. 本场期望值 vs 赛季基准（7 维 MECE 雷达 + 明细表）",
            "",
            f"![{team_name} 赛前预测雷达图]({img})",
            "",
        ])
    else:
        lines.extend(["## 1. 本场期望值 vs 赛季基准（7 维明细表）", ""])

    lines.extend([
        "| MECE 雷达维度 | 单位 | 球队赛季基准 (实值 / 雷达分) | **本场期望值 (实值 / 雷达分)** | 相对基准变化 |",
        "|---|---|---:|---:|---:|",
    ])
    for r in preview.get("comparison_table", []):
        ak = r["axis_key"]
        lines.append(
            f"| {r['axis_zh']} ({r['axis_en']}) | {r['unit']} | "
            f"{_fmt_axis_raw(ak, r['baseline_raw'])} / {r['baseline_score']:.1f} | "
            f"**{_fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f}** | "
            f"{_fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f}分) |"
        )

    triggers: List[str] = []
    if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
        lines.extend(["", "## 2. 引擎 2.5 赛前个体体能就绪度与轮换方案", ""])
        if cf.get("readiness_png") or cf.get("readiness_svg"):
            qimg = cf.get("readiness_png") or cf.get("readiness_svg")
            lines.extend([f"![{team_name} 引擎2.5 四象限就绪图]({qimg})", ""])
        if isinstance(pm_ctx, dict) and pm_ctx.get("available"):
            lr = pm_ctx.get("line_readiness", {})
            line_str = " ｜ ".join(
                f"{ln} `{lr[ln]['weighted_readiness']:.1f}`(趋势 `{lr[ln]['weighted_trend']:.1f}`)"
                for ln in ("GK", "DEF", "MID", "FWD")
                if ln in lr and lr[ln].get("count", 0) > 0
            )
            lines.append(f"- **四线加权就绪度**：{line_str}（外场核心均值 `{pm_ctx['core_outfield_readiness']:.1f}`）")
            lines.append("")
        lines.extend([
            "| 球员 | 角色(系数) | 龄(τ) | 原/等效14d | 生理充沛 | 机能趋势 | ML就绪 (80%CI) | 象限 | 核心归因 | 出场建议 |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for p in engine2_ml["players"][:18]:
            ci = p.get("readiness_ci80", [0, 100])
            drv = "；".join(p.get("top_drivers", [])[:2])
            lines.append(
                f"| **{p['player_name']}** | {p['tactical_role']} (`{p['role_metabolic_weight']:.2f}×`) | "
                f"{p['age']} (`{p['recovery_tau_days']:.1f}d`) | {p['raw_mins_14d']}m/{p['eq_mins_14d']:.0f}m | "
                f"{p['physiological_freshness']:.1f} | {p['athletic_trend_score']:.1f} | "
                f"**{p['readiness_score']:.1f}** (`[{ci[0]:.0f},{ci[1]:.0f}]`) | {p['quadrant']} | {drv} | {p['recommended_minutes_cap']} |"
            )
        triggers = engine2_ml.get("summary_counts", {}).get("manual_gate_10_triggers", [])

    gate_note = f"重点核查名单：`{', '.join(triggers)}`。" if triggers else "本期按常规赛前流程核验。"
    lines.extend([
        "",
        "## 3. 【必附】第 10 项人工一票否决核查清单（严禁入模）",
        "",
        f"> 第10项人工一票否决闸门（更衣室关系/续约心态/主帅信任度/隐性伤病）严禁入模，须赛前线下核验。{gate_note}",
        "",
    ])
    return "\n".join(lines)


def render_match_preview_html(
    team_name: str,
    preview: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    svg_radar: str = "",
    svg_quadrant: str = "",
) -> str:
    """Render standalone, zero-CDN HTML Pre-Match Briefing."""
    team = escape(team_name)
    if not preview.get("available"):
        return f"<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>{escape(str(preview.get('reason', '暂无赛程')))}</p></body></html>"

    fx = preview["fixture"]
    exp = preview["match_expected"]
    hl = exp["headline"]
    fat = exp["fatigue_adjustment"]
    rows_html = []
    for r in preview.get("comparison_table", []):
        ak = r["axis_key"]
        rows_html.append(
            f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
            f"<td>{_fmt_axis_raw(ak, r['baseline_raw'])} ({r['baseline_score']:.1f})</td>"
            f"<td><strong>{_fmt_axis_raw(ak, r['expected_raw'])}</strong> ({r['expected_score']:.1f})</td>"
            f"<td>{_fmt_axis_delta(ak, r['delta_raw'])} ({r['delta_score']:+.1f})</td></tr>"
        )

    ml_section = ""
    triggers: List[str] = []
    if isinstance(engine2_ml, dict) and engine2_ml.get("available") and engine2_ml.get("players"):
        triggers = engine2_ml.get("summary_counts", {}).get("manual_gate_10_triggers", [])
        mrows = []
        for p in engine2_ml["players"][:18]:
            cls = "badge-red" if p["risk_tier"] == "RED_HIGH_RISK" else ("badge-amber" if p["risk_tier"] == "AMBER_WATCH" else "badge-green")
            mrows.append(
                f"<tr><td><strong>{escape(p['player_name'])}</strong></td><td>{escape(p['tactical_role'])}</td>"
                f"<td>{p['raw_mins_14d']}m / {p['eq_mins_14d']:.0f}m</td><td>{p['physiological_freshness']:.1f}</td>"
                f"<td>{p['athletic_trend_score']:.1f}</td><td><strong>{p['readiness_score']:.1f}</strong></td>"
                f"<td><span class='badge {cls}'>{escape(p['quadrant'])}</span></td>"
                f"<td class='muted-sm'>{escape(p['recommended_minutes_cap'])}</td></tr>"
            )
        ml_section = f"""
        <section>
          <h2>2. 引擎 2.5 赛前个体体能就绪度与轮换预警</h2>
          <div class="grid-2">
            <div class="card">{svg_quadrant or '<div class="muted">暂无四象限图</div>'}</div>
            <div class="card table-scroll">
              <table>
                <thead><tr><th>球员</th><th>角色</th><th>原/等效14d</th><th>充沛</th><th>趋势</th><th>ML就绪</th><th>象限</th><th>建议</th></tr></thead>
                <tbody>{''.join(mrows)}</tbody>
              </table>
            </div>
          </div>
        </section>
        """

    trig_p = f"<p><strong>⚠️ 自动触发核查名单</strong>：{escape(', '.join(triggers))}</p>" if triggers else ""
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{team} vs {escape(fx['opponent'])} 赛前预测简报</title>
<style>
  body{{margin:0;font-family:{FONT_STACK};background:#F8FAFC;color:#0F172A;line-height:1.5}}
  .wrap{{max-width:1360px;margin:0 auto;padding:24px 20px 50px}}
  header{{background:linear-gradient(135deg,#0F172A,#1E3A8A);color:#FFF;padding:22px 28px;border-radius:14px;margin-bottom:20px}}
  header h1{{margin:0 0 6px;font-size:22px}} .sub{{color:#CBD5E1;font-size:13px}}
  h2{{font-size:18px;border-left:4px solid #2563EB;padding-left:10px;margin:22px 0 12px}}
  .grid-2{{display:grid;grid-template-columns:1fr 1.15fr;gap:16px;align-items:start}}
  @media(max-width:980px){{.grid-2{{grid-template-columns:1fr}}}}
  .card{{background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px}}
  .card svg{{width:100%;height:auto;display:block}}
  .table-scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-size:12.5px}}
  th,td{{padding:7px 8px;border-bottom:1px solid #F1F5F9;text-align:left;white-space:nowrap}} th{{background:#F8FAFC;color:#475569}}
  .muted{{color:#64748B;font-size:12px}} .muted-sm{{color:#64748B;font-size:11px;white-space:normal;min-width:160px}}
  .badge{{padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600}}
  .badge-red{{background:#FEE2E2;color:#B91C1C}} .badge-amber{{background:#FEF3C7;color:#B45309}} .badge-green{{background:#DCFCE7;color:#15803D}}
  .gate{{background:#FFFBEB;border:1px solid #FDE68A;border-radius:12px;padding:16px;margin-top:20px}}
</style></head><body><div class="wrap">
<header>
  <h1>{team}（{escape(fx['venue_label'])}）vs {escape(fx['opponent'])} — 赛前量化预测简报</h1>
  <div class="sub">{escape(fx['competition'])} ｜ 期望 NPxG <strong>{hl['expected_npxg_for']:.2f} - {hl['expected_npxg_against']:.2f}</strong> (净 {hl['expected_net_npxg']:+.2f}) ｜ 体能乘数 攻×{fat['attack_multiplier']:.3f} / 防×{fat['defense_concede_multiplier']:.3f} / 压迫×{fat['ppda_multiplier']:.3f}</div>
</header>
<section>
  <h2>1. 本场期望值 vs 赛季基准（7 维 MECE 雷达）</h2>
  <div class="grid-2">
    <div class="card">{svg_radar}</div>
    <div class="card table-scroll">
      <table><thead><tr><th>MECE 维度</th><th>赛季基准</th><th>本场期望</th><th>变化</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>
      <p class="muted">体能依据：{escape('；'.join(fat['reasons']))}</p>
    </div>
  </div>
</section>
{ml_section}
<div class="gate">
  <h2>3. 【必附】第 10 项人工一票否决核查清单（严禁入模）</h2>
  {trig_p}
  <p class="muted">赛前 48h 务必结合队医与更衣室渠道复核更衣室氛围、合同心态、战术执行意愿与隐性伤病。</p>
</div>
</div></body></html>"""


def render_match_review_markdown(
    team_name: str,
    review: Dict[str, Any],
    chart_files: Optional[Dict[str, Any]] = None,
) -> str:
    """Render standalone MECE Post-Match Review Markdown (3-State Radar + Denoising + Physical Audit + Gate 10)."""
    if not review.get("available"):
        return f"# {team_name} 赛后复盘简报\n\n> {review.get('reason', '暂无完赛复盘数据。')}\n"

    mi = review["match_info"]
    hl = review["headline"]
    bp = review["bayesian_posterior_update"]
    cf = chart_files or {}

    lines = [
        f"# {team_name}（{mi['venue_label']}）{mi['score']} {mi['opponent']} — 赛后量化复盘简报（实际值 + 修正值 + 体能审计）",
        "",
        f"- **赛事与场次**：{mi['competition']} ｜ `match_id={mi['match_id']}` ｜ UTC `{mi['kickoff_utc']}`",
        f"- **三态核心总览**：赛前期望 `{hl['expected_npxg_for']:.2f}-{hl['expected_npxg_against']:.2f}` ｜ **本场实际** `{hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f}` (净 `{hl['actual_net_npxg']:+.2f}`) ｜ **赛后修正** `{hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}` (净 `{hl['adjusted_net_npxg']:+.2f}`)",
        f"- **赛季贝叶斯后验更新**：平滑 NPxG `{bp['prior_smoothed_npxg_for']:.3f} → {bp['posterior_smoothed_npxg_for']:.3f}` (`{bp['delta_npxg_for']:+.3f}`) ｜ 平滑 NPxGA `{bp['prior_smoothed_npxg_against']:.3f} → {bp['posterior_smoothed_npxg_against']:.3f}` (`{bp['delta_npxg_against']:+.3f}`)",
        "",
        "## 1. 三态技战术复盘（赛前期望 vs 本场实际 vs 赛后修正）",
        "",
    ]
    if cf.get("png") or cf.get("svg"):
        lines.extend([f"![{team_name} 赛后复盘雷达图]({cf.get('png') or cf.get('svg')})", ""])

    lines.extend([
        "| MECE 雷达维度 | 赛前期望 (实值/分) | **本场实际 (实值/分)** | **赛后修正 (实值/分)** | 实绩偏差 | 去噪修正 | 修正归因 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in review.get("comparison_table", []):
        ak = r["axis_key"]
        lines.append(
            f"| {r['axis_zh']} | {_fmt_axis_raw(ak, r['expected_raw'])} / {r['expected_score']:.1f} | "
            f"**{_fmt_axis_raw(ak, r['actual_raw'])} / {r['actual_score']:.1f}** | "
            f"**{_fmt_axis_raw(ak, r['adjusted_raw'])} / {r['adjusted_score']:.1f}** | "
            f"{_fmt_axis_delta(ak, r['actual_vs_expected_raw'])} | {_fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])} | {r['attribution']} |"
        )

    triggers: List[str] = []
    pa = review.get("post_match_physical_audit")
    if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
        pas = pa.get("summary", {})
        triggers = pas.get("manual_gate_10_triggers", [])
        lines.extend([
            "",
            "## 2. 引擎 2.5 单场球员体能与运动机能迁移审计（赛前无泄露 → 场内实测 → 赛后更新）",
            "",
            f"- **伤退事件**：`{', '.join(pas.get('injured_sub_outs', [])) or '无'}` ｜ **象限降级**：`{', '.join(pas.get('quadrant_downgrades', [])) or '无'}` ｜ 外场≥30m 均态 `y_ath = {pas.get('avg_outfield_y_ath_30m', 0):+.3f}`",
            "",
            "| 球员 | 角色 | 分钟 | 等效负荷 | 当场 y_ath | 伤退 | 赛前就绪 | 赛后就绪 (Δ) | 象限迁移 |",
            "|---|---|---:|---:|---:|---|---:|---:|---|",
        ])
        for ar in pa["player_audit_rows"]:
            pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
            post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
            dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
            lines.append(
                f"| **{ar['player_name']}** | {ar['tactical_role']} | {ar['minutes_played']}m | {ar['eq_load_this_match']:.1f}m | "
                f"{ar['observed_y_ath']:+.2f} | {'⚠️ 是' if ar['injured_sub_out'] else '否'} | {pre_s} | **{post_s}**{dlt_s} | {ar['quadrant_shift']} |"
            )

    gate_note = f"赛后重点线下复核名单：`{', '.join(triggers)}`。" if triggers else "赛后按常规康复流程核验。"
    lines.extend([
        "",
        "## 3. 【必附】第 10 项人工一票否决核查清单（严禁入模）",
        "",
        f"> 第10项人工一票否决闸门（更衣室关系/续约心态/主帅信任度/隐性伤病）严禁入模，须结合队医与更衣室信息核验。{gate_note}",
        "",
    ])
    return "\n".join(lines)


def render_match_review_html(
    team_name: str,
    review: Dict[str, Any],
    svg_radar: str = "",
) -> str:
    """Render standalone, zero-CDN HTML Post-Match Review Briefing."""
    team = escape(team_name)
    if not review.get("available"):
        return f"<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>{escape(str(review.get('reason', '暂无复盘数据')))}</p></body></html>"

    mi = review["match_info"]
    hl = review["headline"]
    bp = review["bayesian_posterior_update"]
    rows_html = []
    for r in review.get("comparison_table", []):
        ak = r["axis_key"]
        rows_html.append(
            f"<tr><td><strong>{escape(r['axis_zh'])}</strong></td>"
            f"<td>{_fmt_axis_raw(ak, r['expected_raw'])} ({r['expected_score']:.1f})</td>"
            f"<td><strong>{_fmt_axis_raw(ak, r['actual_raw'])}</strong> ({r['actual_score']:.1f})</td>"
            f"<td><strong>{_fmt_axis_raw(ak, r['adjusted_raw'])}</strong> ({r['adjusted_score']:.1f})</td>"
            f"<td>{_fmt_axis_delta(ak, r['actual_vs_expected_raw'])}</td>"
            f"<td>{_fmt_axis_delta(ak, r['adjusted_minus_actual_raw'])}</td>"
            f"<td class='muted-sm'>{escape(r['attribution'])}</td></tr>"
        )

    audit_section = ""
    triggers: List[str] = []
    pa = review.get("post_match_physical_audit")
    if isinstance(pa, dict) and pa.get("available") and pa.get("player_audit_rows"):
        triggers = pa.get("summary", {}).get("manual_gate_10_triggers", [])
        arows = []
        for ar in pa["player_audit_rows"]:
            pre_s = f"{ar['pre_readiness']:.1f}" if ar["pre_readiness"] is not None else "—"
            post_s = f"{ar['post_readiness']:.1f}" if ar["post_readiness"] is not None else "—"
            dlt_s = f" ({ar['delta_readiness']:+.1f})" if ar["delta_readiness"] is not None else ""
            cls = "badge-red" if ar.get("post_risk_tier") == "RED_HIGH_RISK" else ("badge-amber" if ar.get("post_risk_tier") == "AMBER_WATCH" else "badge-green")
            arows.append(
                f"<tr><td><strong>{escape(ar['player_name'])}</strong></td><td>{escape(ar['tactical_role'])}</td>"
                f"<td>{ar['minutes_played']}m</td><td>{ar['eq_load_this_match']:.1f}m</td>"
                f"<td>{ar['observed_y_ath']:+.2f}</td><td>{'⚠️ 伤退' if ar['injured_sub_out'] else '正常'}</td>"
                f"<td>{pre_s}</td><td><strong>{post_s}</strong><span class='muted'>{dlt_s}</span></td>"
                f"<td><span class='badge {cls}'>{escape(ar['quadrant_shift'])}</span></td></tr>"
            )
        audit_section = f"""
        <section>
          <h2>2. 引擎 2.5 单场球员体能与运动机能迁移审计</h2>
          <div class="card table-scroll">
            <table>
              <thead><tr><th>球员</th><th>角色</th><th>分钟</th><th>等效负荷</th><th>实测 y_ath</th><th>伤退</th><th>赛前就绪</th><th>赛后就绪(Δ)</th><th>象限迁移</th></tr></thead>
              <tbody>{''.join(arows)}</tbody>
            </table>
          </div>
        </section>
        """

    trig_p = f"<p><strong>⚠️ 赛后触发线下核查名单</strong>：{escape(', '.join(triggers))}</p>" if triggers else ""
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{team} {escape(mi['score'])} {escape(mi['opponent'])} 赛后复盘简报</title>
<style>
  body{{margin:0;font-family:{FONT_STACK};background:#F8FAFC;color:#0F172A;line-height:1.5}}
  .wrap{{max-width:1360px;margin:0 auto;padding:24px 20px 50px}}
  header{{background:linear-gradient(135deg,#0F172A,#7F1D1D);color:#FFF;padding:22px 28px;border-radius:14px;margin-bottom:20px}}
  header h1{{margin:0 0 6px;font-size:22px}} .sub{{color:#CBD5E1;font-size:13px}}
  h2{{font-size:18px;border-left:4px solid #C8102E;padding-left:10px;margin:22px 0 12px}}
  .grid-2{{display:grid;grid-template-columns:1fr 1.2fr;gap:16px;align-items:start}}
  @media(max-width:980px){{.grid-2{{grid-template-columns:1fr}}}}
  .card{{background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:16px}}
  .card svg{{width:100%;height:auto;display:block}}
  .table-scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-size:12.5px}}
  th,td{{padding:7px 8px;border-bottom:1px solid #F1F5F9;text-align:left;white-space:nowrap}} th{{background:#F8FAFC;color:#475569}}
  .muted{{color:#64748B;font-size:12px}} .muted-sm{{color:#64748B;font-size:11px;white-space:normal;min-width:170px}}
  .badge{{padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600}}
  .badge-red{{background:#FEE2E2;color:#B91C1C}} .badge-amber{{background:#FEF3C7;color:#B45309}} .badge-green{{background:#DCFCE7;color:#15803D}}
  .gate{{background:#FFFBEB;border:1px solid #FDE68A;border-radius:12px;padding:16px;margin-top:20px}}
</style></head><body><div class="wrap">
<header>
  <h1>{team}（{escape(mi['venue_label'])}）{escape(mi['score'])} {escape(mi['opponent'])} — 赛后量化复盘简报</h1>
  <div class="sub">{escape(mi['competition'])} (match_id={mi['match_id']}) ｜ 实际 {hl['actual_npxg_for']:.2f}-{hl['actual_npxg_against']:.2f} → 赛后修正 <strong>{hl['adjusted_npxg_for']:.2f}-{hl['adjusted_npxg_against']:.2f}</strong> ｜ 赛季后验 NPxG {bp['prior_smoothed_npxg_for']:.3f}→{bp['posterior_smoothed_npxg_for']:.3f} ({bp['delta_npxg_for']:+.3f})</div>
</header>
<section>
  <h2>1. 三态技战术复盘（赛前期望 vs 本场实际 vs 赛后修正）</h2>
  <div class="grid-2">
    <div class="card">{svg_radar}</div>
    <div class="card table-scroll">
      <table><thead><tr><th>维度</th><th>期望</th><th>实际</th><th>赛后修正</th><th>实-期</th><th>修-实</th><th>修正归因</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>
    </div>
  </div>
</section>
{audit_section}
<div class="gate">
  <h2>3. 【必附】第 10 项人工一票否决核查清单（严禁入模）</h2>
  {trig_p}
  <p class="muted">请结合队医伤情复诊、更衣室反馈与训练恢复状态做最终轮换决策。</p>
</div>
</div></body></html>"""

