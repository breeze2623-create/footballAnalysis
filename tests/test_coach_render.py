"""Coach HTML must expose radar polygons and MetricCard detail — not JSON-only."""
from __future__ import annotations

import json
from pathlib import Path

from src.briefing.pre import build_pre_brief
from src.briefing.render import render_brief_html, render_brief_markdown


def test_pre_coach_html_contains_radar_and_metrics():
    brief = build_pre_brief("ac_milan", "parma")
    html = render_brief_html(brief)
    md = render_brief_markdown(brief)

    assert "<svg" in html and "<polygon" in html
    assert "球队雷达墙" in html
    assert "MetricCard 明细" in html
    assert "radars.players" in html
    assert "Adrien Rabiot" in html
    assert "rating_avg_15m" in html
    assert "评分" in html

    assert "球员雷达 / MetricCard" in md
    assert "Adrien Rabiot" in md
    assert len((brief.get("radars") or {}).get("players") or {}) >= 8

    arts = brief.get("coach_artifacts") or {}
    assert arts.get("html") and Path(arts["html"]).exists()
    assert arts.get("markdown") and Path(arts["markdown"]).exists()
    written = Path(arts["html"]).read_text(encoding="utf-8")
    assert written.count("<polygon") >= 4
    assert "Koni De Winter" in written


def test_render_rejects_empty_brief_surface():
    empty = {
        "phase": "pre",
        "fixture": "x vs y",
        "validation": {"STATUS": "FAIL", "APPROVED": False},
        "sections": {},
        "players": {"home": [], "away": []},
        "radars": {"teams": {}, "players": {}},
        "insights": [],
    }
    html = render_brief_html(empty)
    assert "球队雷达缺失" in html or "无球员卡" in html
