from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def select_quadrant_players(players: List[Dict[str, Any]], max_n: int = 16) -> List[Dict[str, Any]]:
    """Select active available rotation players & all flagged risk/Q4 players (excluding UNAVAILABLE_OUT)."""
    avail = [
        p for p in players
        if p.get("is_available_for_selection", True) and p.get("risk_tier") != "UNAVAILABLE_OUT"
    ]
    pool = avail if avail else list(players)
    shown = [
        p for p in pool
        if p.get("risk_tier") != "GREEN_READY"
        or p.get("quadrant") != "Q1_FRESH_STRONG"
        or int(p.get("raw_mins_14d") or 0) >= 30
    ]
    if not shown:
        shown = list(pool)
    shown.sort(key=lambda p: (
        0 if p.get("risk_tier") == "RED_HIGH_RISK" else (1 if p.get("risk_tier") == "AMBER_WATCH" else (2 if p.get("quadrant") != "Q1_FRESH_STRONG" else 3)),
        p.get("readiness_score", 100.0),
    ))
    return shown[:max_n]


_SHORT_ROLE_ZH: Dict[str, str] = {
    "GK": "门将",
    "CB": "中卫",
    "WB_FB": "边卫",
    "FB_WB": "边卫",
    "FB_4BACK": "边卫",
    "WB_3BACK": "翼卫",
    "CM_DM": "中场",
    "DM_ANCHOR": "后腰",
    "CM_B2B": "中场",
    "DM": "后腰",
    "B2B_CM": "中场",
    "AM_W": "边前",
    "WING_AM": "边前",
    "ST": "中锋",
    "CF": "中锋",
}


_NOBILIARY_PREFIXES = {"de", "del", "della", "di", "da", "van", "von", "le", "la", "al", "el", "st", "san", "dos", "das"}


def get_quadrant_y_score(p: Dict[str, Any]) -> float:
    """V6.0 Y-axis: context-aware next-match physical expectation score (fallback athletic_trend_score)."""
    v = p.get("expected_physical_score")
    if v is not None and float(v) > 0.0:
        return float(v)
    return float(p.get("athletic_trend_score", 65.0))


def short_quadrant_label(p: Dict[str, Any]) -> str:
    parts = str(p["player_name"]).split()
    if len(parts) >= 2 and parts[-2].lower().rstrip(".") in _NOBILIARY_PREFIXES:
        short_name = f"{parts[-2]} {parts[-1]}"
    else:
        short_name = parts[-1] if parts else str(p["player_name"])
        if len(short_name) <= 3 and len(parts) >= 2:
            short_name = f"{parts[0][0]}.{short_name}"
    role_zh = _SHORT_ROLE_ZH.get(str(p.get("tactical_role", "")), str(p.get("tactical_role", "")))
    is_rebound = (
        float(p.get("physiological_freshness", 100.0)) >= 68.0
        and get_quadrant_y_score(p) < 60.0
        and str(p.get("quadrant") or "") == "Q1_FRESH_STRONG"
    )
    tag = "↗" if is_rebound else ""
    return f"{short_name}({role_zh}){tag}"


def compute_quadrant_bounds(shown: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    xs = [float(p["physiological_freshness"]) for p in shown] if shown else [68.0]
    ys = [get_quadrant_y_score(p) for p in shown] if shown else [65.0]
    x_min = max(15.0, min(40.0, math.floor((min(xs) - 7.0) / 5.0) * 5.0))
    x_max = 100.0
    y_min = max(20.0, min(45.0, math.floor((min(ys) - 7.0) / 5.0) * 5.0))
    y_max = min(100.0, max(92.0, math.ceil((max(ys) + 6.0) / 5.0) * 5.0))
    return x_min, x_max, y_min, y_max


def _visual_text_width(lbl: str, char_w: float) -> float:
    """Estimate rendered text width accounting for wider CJK glyphs (~1.65x ASCII)."""
    eff_chars = sum(1.65 if ord(ch) > 127 else 1.0 for ch in lbl)
    return max(eff_chars * char_w, char_w * 5.0)


def place_non_overlapping_labels(
    points: List[Tuple[float, float, str]],
    box_x0: float,
    box_y0: float,
    box_x1: float,
    box_y1: float,
    char_w: float,
    lbl_h: float,
) -> List[Tuple[float, float, str, bool]]:
    """Deterministic greedy 2D label placement shared by both SVG and PNG quadrant charts."""
    placed_boxes: List[Tuple[float, float, float, float]] = []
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

    offsets = [
        (1, -lbl_h * 0.85, 1.0), (-1, -lbl_h * 0.85, 1.0),
        (1, lbl_h * 1.2, 1.0), (-1, lbl_h * 1.2, 1.0),
        (1, -lbl_h * 2.05, 1.4), (-1, -lbl_h * 2.05, 1.4),
        (1, lbl_h * 2.35, 1.4), (-1, lbl_h * 2.35, 1.4),
        (1, -lbl_h * 3.25, 2.0), (-1, -lbl_h * 3.25, 2.0),
        (1, lbl_h * 3.5, 2.0), (-1, lbl_h * 3.5, 2.0),
        (1, 0.0, 2.5), (-1, 0.0, 2.5),
        (1, -lbl_h * 4.45, 2.8), (-1, -lbl_h * 4.45, 2.8),
        (1, lbl_h * 4.65, 2.8), (-1, lbl_h * 4.65, 2.8),
    ]

    results: List[Tuple[float, float, str, bool]] = []
    dot_pad = lbl_h * 0.60
    for px, py, lbl in points:
        w = _visual_text_width(lbl, char_w)
        best_cost = float("inf")
        best_choice = (px + 8.0, py - lbl_h * 0.6, "start", False, (px + 8.0, py - lbl_h, px + 8.0 + w, py))

        for sgn, dy, rmult in offsets:
            dx_base = (8.0 if rmult <= 1.2 else 14.0 * rmult) * sgn
            lx = px + dx_base
            ly = py + dy
            anchor = "start" if sgn > 0 else "end"
            bx0 = lx if anchor == "start" else lx - w
            bx1 = lx + w if anchor == "start" else lx
            by0 = ly - lbl_h * 0.90
            by1 = ly + lbl_h * 0.30

            out_pen = 0.0
            if bx0 < box_x0 + 3.0:
                out_pen += (box_x0 + 3.0 - bx0) * 80.0
            if bx1 > box_x1 - 3.0:
                out_pen += (bx1 - (box_x1 - 3.0)) * 80.0
            if by0 < box_y0 + 3.0:
                out_pen += (box_y0 + 3.0 - by0) * 80.0
            if by1 > box_y1 - 3.0:
                out_pen += (by1 - (box_y1 - 3.0)) * 80.0

            cand_box = (bx0 - 3.5, by0 - 2.5, bx1 + 3.5, by1 + 2.5)
            ov = sum(_overlap_area(cand_box, pb) for pb in placed_boxes)
            dot_ov = sum(
                _overlap_area(cand_box, (ox - dot_pad, oy - dot_pad, ox + dot_pad, oy + dot_pad))
                for ox, oy, _ in points
                if (ox != px or oy != py)
            )
            dist_cost = math.hypot(lx - px, ly - py) * 0.45
            cost = ov * 16.0 + dot_ov * 8.0 + out_pen + dist_cost
            if cost < best_cost:
                best_cost = cost
                needs_leader = math.hypot(lx - px, ly - py) > lbl_h * 1.45
                best_choice = (lx, ly, anchor, needs_leader, cand_box)

        lx, ly, anchor, needs_leader, chosen_box = best_choice
        placed_boxes.append(chosen_box)
        results.append((lx, ly, anchor, needs_leader))
    return results
