"""Detailed-report HTML must expose full radar polygons and MetricCard detail."""
from __future__ import annotations

from pathlib import Path

from src.briefing.pre import build_pre_brief
from src.briefing.render import render_brief_html, render_brief_markdown


def test_pre_detailed_report_html_contains_radar_and_metrics():
    report = build_pre_brief("ac_milan", "parma")
    html = render_brief_html(report)
    md = render_brief_markdown(report)

    assert report.get("document_kind") == "detailed_report"
    assert len(report.get("players", {}).get("home") or []) >= 15  # full core, not 11-cap
    assert len(report.get("insights") or []) >= 12
    assert report.get("executive_summary")
    assert "<svg" in html and "<polygon" in html
    assert "详细报告" in html
    assert "汇总" in html
    assert "MetricCard 明细" in html
    assert "radars.players" in html
    assert "Adrien Rabiot" in html
    assert "rating_avg_15m" in html
    assert "评分" in html
    assert "不略缩" in html

    assert "详细报告" in md
    assert "Adrien Rabiot" in md
    assert len((report.get("radars") or {}).get("players") or {}) >= 8

    arts = report.get("coach_artifacts") or {}
    assert arts.get("html") and Path(arts["html"]).exists()
    assert str(arts["html"]).startswith("outputs/reports/")
    written = Path(arts["html"]).read_text(encoding="utf-8")
    assert written.count("<polygon") >= 4
    assert "Koni De Winter" in written


def test_render_rejects_empty_report_surface():
    empty = {
        "phase": "pre",
        "document_kind": "detailed_report",
        "fixture": "x vs y",
        "validation": {"STATUS": "FAIL", "APPROVED": False},
        "sections": {},
        "players": {"home": [], "away": []},
        "radars": {"teams": {}, "players": {}},
        "insights": [],
    }
    html = render_brief_html(empty)
    assert "球队雷达缺失" in html or "无球员卡" in html
