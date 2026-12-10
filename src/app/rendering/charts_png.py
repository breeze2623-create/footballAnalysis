from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.app.rendering.label_layout import (
    compute_quadrant_bounds,
    place_non_overlapping_labels,
    select_quadrant_players,
    short_quadrant_label,
)
from src.app.rendering.theme import LIGHT_COLORS, STYLE_MAP, TIER_COLORS


@lru_cache(maxsize=1)
def _configure_matplotlib_cjk():
    """Process-cached Matplotlib CJK font discovery (avoids rescanning ttflist on every PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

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
    ax.set_rorigin(-14)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["", "20", "40", "60", "80", "100"], fontsize=8, color="#94A3B8")
    ax.set_rlabel_position(14)
    ax.grid(color="#E2E8F0", linewidth=0.9)
    ax.spines["polar"].set_color("#CBD5E1")

    labels = [
        f"{a.get('label_zh', a.get('key', ''))}\n({a.get('label_en', '')})" if a.get("label_en") else str(a.get("label_zh", ""))
        for a in axes
    ]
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

    labels = [f"[{x.get('line', '')}] {x.get('player_name', '')}" for x in items][::-1]
    vals = [int(x.get("mins_14d", 0)) for x in items][::-1]
    colors = [LIGHT_COLORS.get(x.get("load_light", "GREEN_OK"), "#16A34A") for x in items][::-1]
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

    shown = select_quadrant_players(players, max_n=16)
    x_min, x_max, y_min, y_max = compute_quadrant_bounds(shown)
    y_span = max(y_max - y_min, 1.0)
    y_cut_l_frac = max(0.0, min(1.0, (65.0 - y_min) / y_span))
    y_cut_r_frac = max(0.0, min(1.0, (60.0 - y_min) / y_span))

    fig, ax = plt.subplots(figsize=(8.6, 5.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.axvspan(68, x_max, ymin=y_cut_r_frac, ymax=1.0, color="#F0FDF4", alpha=0.85, zorder=0)
    ax.axvspan(x_min, 68, ymin=y_cut_l_frac, ymax=1.0, color="#FFFBEB", alpha=0.85, zorder=0)
    ax.axvspan(x_min, 68, ymin=0.0, ymax=y_cut_l_frac, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvspan(68, x_max, ymin=0.0, ymax=y_cut_r_frac, color="#FFF7ED", alpha=0.85, zorder=0)
    ax.axvline(68, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
    ax.plot([x_min, 68], [65.0, 65.0], color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
    ax.plot([68, x_max], [60.0, 60.0], color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)

    ax.text(x_max - 0.8, y_max - 1.0, "充沛稳健（↗为反弹豁免）", ha="right", va="top", fontsize=9, fontweight="bold", color="#15803D")
    ax.text(x_min + 0.8, y_max - 1.0, "负荷偏高（60分钟保护）", ha="left", va="top", fontsize=9, fontweight="bold", color="#B45309")
    ax.text(x_min + 0.8, y_min + 1.0, "疲劳高危（建议轮休）", ha="left", va="bottom", fontsize=9, fontweight="bold", color="#B91C1C")
    ax.text(x_max - 0.8, y_min + 1.0, "状态异常下滑（赛前核实）", ha="right", va="bottom", fontsize=9, fontweight="bold", color="#C2410C")

    vw, vh = 700.0, 400.0

    def _to_px(x_val: float, y_val: float) -> Tuple[float, float]:
        return (x_val - x_min) / max(x_max - x_min, 1.0) * vw, (1.0 - (y_val - y_min) / y_span) * vh

    def _to_data(px: float, py: float) -> Tuple[float, float]:
        return x_min + (px / vw) * (x_max - x_min), y_min + (1.0 - py / vh) * y_span

    pts_px = []
    coords_data = []
    for p in shown:
        x = max(x_min + 0.5, min(x_max - 0.5, float(p["physiological_freshness"])))
        y = max(y_min + 0.5, min(y_max - 0.5, float(p["athletic_trend_score"])))
        lbl = short_quadrant_label(p)
        pts_px.append((*_to_px(x, y), lbl))
        coords_data.append((x, y, lbl))

    placements = place_non_overlapping_labels(pts_px, 0.0, 0.0, vw, vh, char_w=5.9, lbl_h=13.5)

    for p, (x, y, lbl), (lx_px, ly_px, anchor, needs_leader) in zip(shown, coords_data, placements):
        col = TIER_COLORS.get(p.get("risk_tier", "GREEN_READY"), "#2563EB")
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

    ax.set_xlabel("生理负荷充沛度（0-100，越靠右体能越充沛）", fontsize=9.5, color="#334155")
    ax.set_ylabel("近期竞技与跑动状态（0-100，越靠上越活跃）", fontsize=9.5, color="#334155")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_color("#CBD5E1")
    ax.tick_params(labelsize=8.5, colors="#475569")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=9, color="#64748B", pad=8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def save_scoreline_forecast_png(
    out_path: Path,
    title: str,
    subtitle: str,
    our_team: str,
    opp_team: str,
    scoreline_forecast: Dict[str, Any],
) -> bool:
    """Render 160-DPI PNG twin of the Pre-Match Scoreline Probability Matrix + W/D/L & Top-6 chart."""
    try:
        plt = _configure_matplotlib_cjk()
        import numpy as np
    except Exception:
        return False

    mat = np.asarray(scoreline_forecast.get("matrix_5x5") or [[0.0] * 5 for _ in range(5)], dtype=float) * 100.0
    labels = scoreline_forecast.get("matrix_labels") or ["0", "1", "2", "3", "4+"]
    op = scoreline_forecast.get("outcome_probs") or {}
    mk = scoreline_forecast.get("markets") or {}
    top6 = scoreline_forecast.get("top_scorelines") or []

    fig = plt.figure(figsize=(9.2, 5.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[0.32, 1.0], wspace=0.28, hspace=0.32)

    ax_hm = fig.add_subplot(gs[:, 0])
    ax_wdl = fig.add_subplot(gs[0, 1])
    ax_top = fig.add_subplot(gs[1, 1])

    # Left: Heatmap
    vmax = max(float(mat.max()), 5.0)
    ax_hm.imshow(mat, cmap="Blues", vmin=0.0, vmax=vmax, aspect="equal")
    ax_hm.set_xticks(range(5))
    ax_hm.set_xticklabels([f"{x}球" for x in labels], fontsize=8.5, color="#334155")
    ax_hm.set_yticks(range(5))
    ax_hm.set_yticklabels([f"{x}球" for x in labels], fontsize=8.5, color="#334155")
    ax_hm.set_xlabel(f"{opp_team} 进球数", fontsize=9, color="#334155")
    ax_hm.set_ylabel(f"{our_team} 进球数", fontsize=9, color="#334155")
    ax_hm.set_title("5×5 比分联合概率矩阵 (%)", fontsize=10, fontweight="bold", color="#1E293B", pad=8)

    top3_coords = {(int(s["goals_for"]), int(s["goals_against"])) for s in top6[:3]}
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            col = "#FFFFFF" if v >= vmax * 0.58 else "#0F172A"
            is_t3 = (i, j) in top3_coords
            ax_hm.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold" if is_t3 else "normal", color=col)

    # Top right: W/D/L stacked bar
    wp, dp, lp = float(op.get("win_pct", 33.3)), float(op.get("draw_pct", 33.3)), float(op.get("loss_pct", 33.4))
    ax_wdl.barh([0], [wp], color="#16A34A", height=0.55)
    ax_wdl.barh([0], [dp], left=[wp], color="#64748B", height=0.55)
    ax_wdl.barh([0], [lp], left=[wp + dp], color="#DC2626", height=0.55)
    if wp >= 14:
        ax_wdl.text(wp / 2, 0, f"胜 {wp:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    if dp >= 14:
        ax_wdl.text(wp + dp / 2, 0, f"平 {dp:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    if lp >= 14:
        ax_wdl.text(wp + dp + lp / 2, 0, f"负 {lp:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    ax_wdl.set_xlim(0, 100)
    ax_wdl.set_yticks([])
    ax_wdl.set_xticks([])
    for sp in ax_wdl.spines.values():
        sp.set_visible(False)
    ax_wdl.set_title(
        f"胜平负分布｜大2.5球 {mk.get('over_2_5_pct', 0):.1f}% · BTTS {mk.get('btts_pct', 0):.1f}%",
        fontsize=9.2,
        fontweight="bold",
        color="#1E293B",
        pad=4,
    )

    # Bottom right: Top-6 scorelines
    if top6:
        t_lbls = [str(s["score"]) for s in top6[:6]][::-1]
        t_vals = [float(s["prob_pct"]) for s in top6[:6]][::-1]
        out_c = {"W": "#2563EB", "D": "#64748B", "L": "#DC2626"}
        t_cols = [out_c.get(s.get("outcome", "D"), "#64748B") for s in top6[:6]][::-1]
        bars = ax_top.barh(t_lbls, t_vals, color=t_cols, height=0.62, alpha=0.88)
        ax_top.set_xlim(0, max(t_vals) * 1.32)
        for bar, v, c in zip(bars, t_vals, t_cols):
            ax_top.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=c)
    ax_top.set_title("Top-6 最可能比分 (%)", fontsize=9.8, fontweight="bold", color="#1E293B", pad=6)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color("#CBD5E1")
    ax_top.spines["bottom"].set_color("#CBD5E1")
    ax_top.tick_params(labelsize=8.5, colors="#1E293B")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=8.8, color="#475569")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.11, wspace=0.28, hspace=0.38)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def save_player_delta_png(
    out_path: Path,
    title: str,
    subtitle: str,
    player_rows: List[Dict[str, Any]],
    max_items: int = 16,
) -> bool:
    """Render 160-DPI PNG twin of the Post-Match Player Actual vs Expected Performance Diverging Bar Chart."""
    try:
        plt = _configure_matplotlib_cjk()
    except Exception:
        return False

    items = player_rows[:max_items]
    if not items:
        return False

    labels = [f"[{x.get('line', '')}] {x.get('player_name', '')} ({x.get('minutes_played', 0)}m)" for x in items][::-1]
    vals = [float(x.get("perf_vs_exp_score", 0.0)) for x in items][::-1]
    notes = [str(x.get("short_note") or "") for x in items][::-1]
    colors = [
        "#16A34A" if x.get("status") == "OVERPERFORMED" else ("#DC2626" if x.get("status") == "UNDERPERFORMED" else "#64748B")
        for x in items
    ][::-1]

    fig_h = max(3.8, 0.38 * len(items) + 1.9)
    fig, ax = plt.subplots(figsize=(9.0, fig_h), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, vals, color=colors, height=0.62, alpha=0.88)
    ax.axvline(0.0, color="#334155", linewidth=1.2)
    ax.axvline(0.45, color="#16A34A", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axvline(-0.45, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.6)

    lim = max([2.2] + [abs(v) * 1.78 for v in vals])
    ax.set_xlim(-lim, lim)

    for bar, v, note, c in zip(bars, vals, notes, colors):
        tag = f"{v:+.2f} | {note}" if note else f"{v:+.2f}"
        if v >= 0:
            ax.text(v + lim * 0.02, bar.get_y() + bar.get_height() / 2, tag, va="center", ha="left", fontsize=7.8, fontweight="bold", color=c)
        else:
            ax.text(v - lim * 0.02, bar.get_y() + bar.get_height() / 2, tag, va="center", ha="right", fontsize=7.8, fontweight="bold", color=c)

    ax.set_xlabel("综合表现与赛前预期偏差（向右 = 超出预期 ｜ 向左 = 低于预期）", fontsize=9, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="y", labelsize=8.6, colors="#1E293B")
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=8.8, color="#475569", pad=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def save_post_match_physical_png(
    out_path: Path,
    title: str,
    subtitle: str,
    audit_rows: List[Dict[str, Any]],
    max_items: int = 16,
) -> bool:
    """Render 160-DPI PNG twin of Post-Match Immediate Physical Depletion (T0 -> T_FT) Dumbbell Chart."""
    try:
        plt = _configure_matplotlib_cjk()
        import math as _math
    except Exception:
        return False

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
    if not items:
        return False

    items_rev = list(reversed(items))
    all_scores: List[float] = []
    for r in items_rev:
        pv, qv = _pre_f(r), _post_f(r)
        if pv is not None:
            all_scores.append(pv)
        if qv is not None:
            all_scores.append(qv)

    x_min = max(0.0, _math.floor(min([40.0] + [s - 6.0 for s in all_scores]) / 5.0) * 5.0)
    x_max = min(100.0, _math.ceil(max([96.0] + [s + 4.0 for s in all_scores]) / 5.0) * 5.0)
    x_right = x_max + (x_max - x_min) * 0.36

    fig_h = max(4.0, 0.38 * len(items_rev) + 1.9)
    fig, ax = plt.subplots(figsize=(9.2, fig_h), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.axvspan(x_min, min(55.0, x_max), color="#FEF2F2", alpha=0.75, zorder=0)
    ax.axvspan(max(55.0, x_min), min(68.0, x_max), color="#FFFBEB", alpha=0.75, zorder=0)
    ax.axvspan(max(68.0, x_min), x_max, color="#F0FDF4", alpha=0.75, zorder=0)
    if x_min < 55.0 < x_max:
        ax.axvline(55.0, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)
    if x_min < 68.0 < x_max:
        ax.axvline(68.0, color="#D97706", linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)

    y_pos = list(range(len(items_rev)))
    labels = [f"{r.get('player_name', '')} ({int(r.get('minutes_played', 0))}m)" for r in items_rev]

    for idx, r in enumerate(items_rev):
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

        ax.plot([pre_v, post_v], [idx, idx], color=col, linewidth=2.6, solid_capstyle="round", zorder=2)
        ax.scatter([pre_v], [idx], s=42, facecolors="#FFFFFF", edgecolors="#64748B", linewidths=1.5, zorder=3)
        ax.scatter([post_v], [idx], s=66, color=col, edgecolors="#FFFFFF", linewidths=1.1, zorder=4)

        tag_extra = " [伤退]" if inj else ""
        note = f"{pre_v:.1f} → {post_v:.1f} ({dlt:+.1f}){tag_extra}"
        ax.text(x_max + (x_max - x_min) * 0.03, idx, note, va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    # Zone header labels
    y_top = len(items_rev) - 0.35
    if min(55.0, x_max) - x_min >= 8:
        ax.text((x_min + min(55.0, x_max)) / 2, y_top, "重度耗竭", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#B91C1C")
    if min(68.0, x_max) - max(55.0, x_min) >= 8:
        ax.text((max(55.0, x_min) + min(68.0, x_max)) / 2, y_top, "负荷警戒", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#B45309")
    if x_max - max(68.0, x_min) >= 8:
        ax.text((max(68.0, x_min) + x_max) / 2, y_top, "体能充沛", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#15803D")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.6, color="#1E293B")
    ax.set_xticks([t for t in range(int(x_min), int(x_max) + 1, 10) if t <= 100])
    ax.set_xlim(x_min, x_right)
    ax.set_ylim(-0.7, len(items_rev) + 0.2)
    ax.set_xlabel("生理体能新鲜度（空心点 = 赛前开球 ｜ 实心点 = 终场即时，全员出场均向左消耗）", fontsize=8.8, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=8.8, color="#475569", pad=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


def save_tempo_15m_png(
    out_path: Path,
    title: str,
    subtitle: str,
    our_name: str,
    opp_name: str,
    mc_timeline: Dict[str, Any],
    our_first_sub_min: Optional[float] = None,
    opp_first_sub_min: Optional[float] = None,
) -> bool:
    """Save 160-DPI PNG paired bar chart of 15-minute tempo windows + coach substitution timing markers."""
    segs = list((mc_timeline or {}).get("segments_15m") or [])
    if not segs:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return False

    _configure_matplotlib_cjk()
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    idx = np.arange(len(segs))
    w = 0.34
    vf = [float(s.get("expected_goals_for", 0.0)) for s in segs]
    va = [float(s.get("expected_goals_against", 0.0)) for s in segs]
    labels = [f"{s.get('bucket', '')}'\n(进球率{float(s.get('goal_prob_pct', 0)):.0f}%)" for s in segs]

    b1 = ax.bar(idx - w / 2 - 0.02, vf, width=w, color="#C8102E", alpha=0.88, label=f"{our_name} 预期火力")
    b2 = ax.bar(idx + w / 2 + 0.02, va, width=w, color="#2563EB", alpha=0.82, label=f"{opp_name} 预期火力")

    y_max = max(0.35, max(max(vf), max(va)) * 1.28)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + y_max * 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + y_max * 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E40AF")

    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax.text(2.5, y_max * 0.96, "中场休息", ha="center", va="top", fontsize=8.0, color="#64748B", bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="none"))

    if our_first_sub_min:
        x_o = (min(max(float(our_first_sub_min), 0.0), 90.0) / 15.0) - 0.5
        ax.axvline(x_o, color="#B91C1C", linestyle=":", linewidth=1.7, label=f"我方习惯首换 ~{our_first_sub_min:.0f}'")
    if opp_first_sub_min:
        x_a = (min(max(float(opp_first_sub_min), 0.0), 90.0) / 15.0) - 0.5
        ax.axvline(x_a, color="#1D4ED8", linestyle=":", linewidth=1.7, label=f"对手习惯首换 ~{opp_first_sub_min:.0f}'")

    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=8.4, color="#1E293B")
    ax.set_ylabel("单15分钟分段预期进球", fontsize=8.8, color="#334155")
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.2)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    ax.set_title(subtitle, fontsize=8.8, color="#475569", pad=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return True


