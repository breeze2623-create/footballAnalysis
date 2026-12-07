"""Coach-facing HTML / Markdown renderer for dual-engine briefs.

JSON alone is not a deliverable: this module materializes radar polygons,
axis raw/score tables, and player MetricCard detail so a sporting director
can read the brief without opening raw JSON.
"""
from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

OUT_BRIEFS = Path("outputs/briefs")


def _esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        if not math.isfinite(float(v)):
            return "—"
        if abs(float(v) - round(float(v))) < 1e-9:
            return str(int(round(float(v))))
        return f"{float(v):.{digits}f}"
    return str(v)


def _radar_points(scores: Sequence[Optional[float]], cx: float, cy: float, r: float) -> str:
    n = len(scores)
    if n < 3:
        return ""
    pts = []
    for i, sc in enumerate(scores):
        # missing axis collapses to center (explicit hole), never invented 50
        t = 0.0 if sc is None or not math.isfinite(float(sc)) else max(0.0, min(100.0, float(sc))) / 100.0
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        x = cx + r * t * math.cos(ang)
        y = cy + r * t * math.sin(ang)
        pts.append(f"{x:.2f},{y:.2f}")
    return " ".join(pts)


def _radar_svg(
    labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[Optional[float]], str]],
    size: int = 280,
) -> str:
    """series: list of (name, scores_0_100, stroke_color)."""
    if not labels:
        return "<p class='muted'>无雷达轴</p>"
    cx = cy = size / 2
    r = size * 0.34
    n = len(labels)
    rings = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        pts = _radar_points([100 * frac] * n, cx, cy, r)
        rings.append(f'<polygon points="{pts}" fill="none" stroke="#c9cdd4" stroke-width="1" />')
    spokes = []
    label_nodes = []
    for i, lab in enumerate(labels):
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        x = cx + r * math.cos(ang)
        y = cy + r * math.sin(ang)
        lx = cx + (r + 22) * math.cos(ang)
        ly = cy + (r + 22) * math.sin(ang)
        spokes.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.2f}" y2="{y:.2f}" stroke="#c9cdd4" stroke-width="1" />')
        anchor = "middle"
        if math.cos(ang) > 0.25:
            anchor = "start"
        elif math.cos(ang) < -0.25:
            anchor = "end"
        label_nodes.append(
            f'<text x="{lx:.2f}" y="{ly:.2f}" text-anchor="{anchor}" font-size="11" fill="#444">{_esc(lab)}</text>'
        )
    polys = []
    legend = []
    for name, scores, color in series:
        if len(scores) != n:
            continue
        pts = _radar_points(scores, cx, cy, r)
        polys.append(
            f'<polygon points="{pts}" fill="{color}" fill-opacity="0.18" stroke="{color}" stroke-width="2" />'
        )
        legend.append(
            f'<span style="display:inline-block;margin-right:12px"><span style="display:inline-block;width:10px;height:10px;background:{color};margin-right:4px"></span>{_esc(name)}</span>'
        )
    return (
        f'<div class="radar-wrap"><svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img">'
        + "".join(rings + spokes + polys + label_nodes)
        + "</svg>"
        + f'<div class="legend">{"".join(legend)}</div></div>'
    )


def _axis_table(labels: Sequence[str], rows: Sequence[Tuple[str, Sequence[Any]]]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h, _ in [("轴", None)] + [(n, None) for n, _ in rows])
    body = []
    for i, lab in enumerate(labels):
        cells = [f"<td>{_esc(lab)}</td>"]
        for _, vals in rows:
            cells.append(f"<td>{_esc(_fmt(vals[i] if i < len(vals) else None))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="axis"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def _player_metric_table(metrics: Dict[str, Any]) -> str:
    rows = []
    for key, mv in sorted(metrics.items()):
        if not isinstance(mv, dict):
            continue
        long_v = mv.get("long")
        exp_v = mv.get("expected")
        act_v = mv.get("actual")
        upd_v = mv.get("updated_long")
        if all(v is None for v in (long_v, exp_v, act_v, upd_v)):
            continue
        quality = mv.get("quality") or ""
        missing = mv.get("missing_reason") or ""
        note = missing if quality == "missing" else quality
        rows.append(
            "<tr>"
            f"<td>{_esc(key)}</td>"
            f"<td>{_esc(_fmt(long_v))}</td>"
            f"<td>{_esc(_fmt(exp_v))}</td>"
            f"<td>{_esc(_fmt(act_v))}</td>"
            f"<td>{_esc(_fmt(upd_v))}</td>"
            f"<td>{_esc(mv.get('unit') or '')}</td>"
            f"<td>{_esc(note)}</td>"
            "</tr>"
        )
    if not rows:
        return "<p class='muted'>无可用 MetricCard 数值</p>"
    return (
        '<table class="metrics"><thead><tr>'
        "<th>指标</th><th>Long</th><th>Expected</th><th>Actual</th><th>UpdatedLong</th><th>单位</th><th>质量</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _overlay_scores(overlay: Optional[Dict[str, Any]]) -> Tuple[List[str], List[Optional[float]], List[Any]]:
    if not overlay:
        return [], [], []
    axes = overlay.get("axes") or []
    labels = [a.get("label") or a.get("key") or "?" for a in axes]
    scores = [a.get("score_0_100") for a in axes]
    raws = [a.get("raw") for a in axes]
    return labels, scores, raws


def render_brief_html(brief: Dict[str, Any]) -> str:
    phase = brief.get("phase") or "?"
    fixture = brief.get("fixture") or "?"
    val = brief.get("validation") or {}
    ability = (brief.get("sections") or {}).get("2_ability_gap") or {}
    insights = brief.get("insights") or []
    players = brief.get("players") or {}
    radars = brief.get("radars") or {}
    wall = ((brief.get("sections") or {}).get("4_radar_wall") or {})
    team_wall = wall.get("teams") or radars.get("teams") or {}
    player_radars = (wall.get("players") or radars.get("players") or {})
    appendix = brief.get("appendix") or {}
    sim = appendix.get("matchup_sim_summary") or {}

    css = """
    body{font-family:ui-sans-serif,system-ui,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1b1f24}
    main{max-width:1100px;margin:0 auto;padding:24px}
    h1,h2,h3{margin:0 0 8px}
    .muted{color:#667085}
    .pill{display:inline-block;padding:2px 8px;border:1px solid #d0d5dd;border-radius:999px;font-size:12px;margin-right:6px;background:#fff}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
    .card{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px}
    table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
    th,td{border:1px solid #e4e7ec;padding:6px 8px;text-align:left}
    th{background:#f2f4f7}
    .player{margin:14px 0;background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px}
    .radar-wrap{display:flex;flex-direction:column;align-items:center}
    .legend{font-size:12px;color:#444;margin-top:4px}
    .axis td:nth-child(n+2),.metrics td:nth-child(n+2){font-variant-numeric:tabular-nums}
    @media (max-width:800px){.grid{grid-template-columns:1fr}}
    """

    team_blocks = []
    # Prefer long overlays for both teams side by side
    home_long = None
    away_long = None
    home_exp = None
    away_exp = None
    for k, v in team_wall.items():
        st = v.get("state")
        if k.endswith("_expected") or st == "expected":
            if "milan" in k or (v.get("team_key") == "ac_milan"):
                home_exp = v
            elif "parma" in k or (v.get("team_key") == "parma"):
                away_exp = v
        else:
            if v.get("team_key") == "ac_milan" or k == "ac_milan":
                home_long = v
            elif v.get("team_key") == "parma" or k == "parma":
                away_long = v

    if home_long and away_long:
        labs = [a.get("label") for a in home_long.get("axes") or []]
        hs = [a.get("score_0_100") for a in home_long.get("axes") or []]
        as_ = [a.get("score_0_100") for a in away_long.get("axes") or []]
        hr = [a.get("raw") for a in home_long.get("axes") or []]
        ar = [a.get("raw") for a in away_long.get("axes") or []]
        series = [("AC Milan Long", hs, "#b3202a"), ("Parma Long", as_, "#1f4e79")]
        if home_exp and away_exp:
            series.append(("AC Milan Expected", [a.get("score_0_100") for a in home_exp.get("axes") or []], "#f08a24"))
            series.append(("Parma Expected", [a.get("score_0_100") for a in away_exp.get("axes") or []], "#5b8def"))
        team_blocks.append(
            "<div class='card'><h3>球队雷达墙（Long / Expected）</h3>"
            + _radar_svg(labs, series, size=340)
            + _axis_table(
                labs,
                [
                    ("米兰 Long score", hs),
                    ("米兰 Long raw", hr),
                    ("帕尔马 Long score", as_),
                    ("帕尔马 Long raw", ar),
                ],
            )
            + "</div>"
        )

    insight_lis = "".join(
        f"<li><strong>{_esc(i.get('kind') or '')}</strong> {_esc(i.get('text') or '')} "
        f"<span class='muted'>{_esc(json.dumps(i.get('evidence') or {}, ensure_ascii=False))}</span></li>"
        for i in insights
    )

    player_blocks = []
    for side in ("home", "away"):
        for card in players.get(side) or []:
            name = card.get("player_name")
            team_key = card.get("team_key")
            key = f"{team_key}:{name}"
            radar = player_radars.get(key) or {}
            overlays = radar.get("overlays") or {}
            long_ov = overlays.get("long")
            exp_ov = overlays.get("expected")
            act_ov = overlays.get("actual")
            upd_ov = overlays.get("updated_long")
            labels, long_s, long_r = _overlay_scores(long_ov)
            _, exp_s, exp_r = _overlay_scores(exp_ov)
            _, act_s, act_r = _overlay_scores(act_ov)
            _, upd_s, upd_r = _overlay_scores(upd_ov)
            series = []
            if labels:
                series.append(("Long", long_s, "#b3202a" if side == "home" else "#1f4e79"))
                if exp_ov:
                    series.append(("Expected", exp_s, "#f08a24"))
                if act_ov:
                    series.append(("Actual", act_s, "#0f7b3a"))
                if upd_ov:
                    series.append(("UpdatedLong", upd_s, "#6b21a8"))
            axis_rows = [("Long score", long_s), ("Long raw", long_r)]
            if exp_ov:
                axis_rows += [("Expected score", exp_s), ("Expected raw", exp_r)]
            if act_ov:
                axis_rows += [("Actual score", act_s), ("Actual raw", act_r)]
            if upd_ov:
                axis_rows += [("UpdatedLong score", upd_s), ("UpdatedLong raw", upd_r)]
            player_blocks.append(
                "<section class='player' id='"
                + _esc(key)
                + "'>"
                f"<h3>{_esc(name)} · {_esc(card.get('line'))} · {_esc(side)}</h3>"
                f"<p class='muted'>mins={_esc(card.get('window_mins'))} · tier={_esc(card.get('sample_tier'))} · "
                f"load={_esc(card.get('load_light_14d'))} · injury={_esc(card.get('current_tm_injury'))} · "
                f"conf={_esc(_fmt(card.get('confidence'), 3))} · radar_path=radars.players['{_esc(key)}']</p>"
                + ( _radar_svg(labels, series) if labels else "<p class='muted'>缺雷达 overlay</p>" )
                + (_axis_table(labels, axis_rows) if labels else "")
                + "<h4>MetricCard 明细（禁止 missing→0）</h4>"
                + _player_metric_table(card.get("metrics") or {})
                + "</section>"
            )

    sim_html = ""
    if sim:
        probs = sim.get("probs_1x2_pct") or {}
        tops = sim.get("top_scorelines") or []
        sim_html = (
            "<div class='card'><h3>附录概率（非能力主轴）</h3>"
            f"<p>主胜 {_esc(_fmt(probs.get('home_win')))}% · 平 {_esc(_fmt(probs.get('draw')))}% · 客胜 {_esc(_fmt(probs.get('away_win')))}%</p>"
            "<ul>"
            + "".join(f"<li>{_esc(t.get('score'))}: {_esc(_fmt(t.get('prob_pct')))}%</li>" for t in tops[:5])
            + f"</ul><p class='muted'>{_esc(sim.get('disclaimer') or '')}</p></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(phase.upper())} · {_esc(fixture)}</title>
<style>{css}</style>
</head>
<body>
<main>
  <p>
    <span class="pill">{_esc(phase.upper())}</span>
    <span class="pill">STATUS={_esc(val.get('STATUS'))}</span>
    <span class="pill">APPROVED={_esc(val.get('APPROVED'))}</span>
  </p>
  <h1>{_esc(fixture)}</h1>
  <p class="muted">generated_utc={_esc(brief.get('generated_utc'))} · 雷达路径 radars.players / radars.teams / sections.4_radar_wall</p>

  <div class="grid" style="margin:16px 0">
    <div class="card">
      <h3>能力差</h3>
      <p>主攻 Long {_esc(_fmt(ability.get('home_attack_long')))} → Expected {_esc(_fmt(ability.get('home_attack_expected')))}</p>
      <p>客防 Long {_esc(_fmt(ability.get('away_defense_long')))}</p>
      <p>客攻 Long {_esc(_fmt(ability.get('away_attack_long')))} → Expected {_esc(_fmt(ability.get('away_attack_expected')))}</p>
      <p>主防 Long {_esc(_fmt(ability.get('home_defense_long')))}</p>
      <p>射术 主 {_esc(_fmt(ability.get('home_finishing_long')))} / 客 {_esc(_fmt(ability.get('away_finishing_long')))}</p>
      <p class="muted">{_esc(ability.get('reading_order') or '')}</p>
    </div>
    {sim_html or "<div class='card'><h3>附录</h3><p class='muted'>无 sim 附录</p></div>"}
  </div>

  {"".join(team_blocks) or "<div class='card'><p class='muted'>球队雷达缺失</p></div>"}

  <h2>洞察</h2>
  <div class="card"><ol>{insight_lis or '<li class="muted">无洞察</li>'}</ol></div>

  <h2>球员雷达墙 + MetricCard 明细</h2>
  <p class="muted">共 {len(player_blocks)} 名球员；每张含 Long/Expected（及 live/post 的 Actual/UpdatedLong）雷达与全量指标表。</p>
  {"".join(player_blocks) or "<p class='muted'>无球员卡</p>"}
</main>
</body>
</html>
"""


def render_brief_markdown(brief: Dict[str, Any]) -> str:
    phase = brief.get("phase") or "?"
    fixture = brief.get("fixture") or "?"
    val = brief.get("validation") or {}
    lines = [
        f"# {fixture} — {phase.upper()} coach brief",
        "",
        f"- validation: {val.get('STATUS')} fail={val.get('fail_count')} APPROVED={val.get('APPROVED')}",
        "- JSON paths: `radars.players` · `radars.teams` · `sections.4_radar_wall` · `insights` · `crosscheck`",
        "",
        "## 球队雷达",
    ]
    wall = ((brief.get("sections") or {}).get("4_radar_wall") or {}).get("teams") or {}
    for key, radar in wall.items():
        axes = radar.get("axes") or []
        parts = [f"{a.get('label')}={_fmt(a.get('score_0_100'))}(raw={_fmt(a.get('raw'))})" for a in axes]
        lines.append(f"- **{key}** ({radar.get('state')}): " + ", ".join(parts))
    lines.append("")
    lines.append("## 球员雷达 / MetricCard")
    player_radars = ((brief.get("sections") or {}).get("4_radar_wall") or {}).get("players") or brief.get("radars", {}).get("players") or {}
    players = brief.get("players") or {}
    for side in ("home", "away"):
        for card in players.get(side) or []:
            key = f"{card.get('team_key')}:{card.get('player_name')}"
            radar = player_radars.get(key) or {}
            overlays = radar.get("overlays") or {}
            rating = (card.get("metrics") or {}).get("rating_avg_15m") or {}
            lines.append(
                f"- **{card.get('player_name')}** ({card.get('line')}) "
                f"L/E/A/U={_fmt(rating.get('long'))}/{_fmt(rating.get('expected'))}/{_fmt(rating.get('actual'))}/{_fmt(rating.get('updated_long'))} "
                f"overlays={list(overlays.keys())} path=`radars.players['{key}']`"
            )
            for st, ov in overlays.items():
                axes = ov.get("axes") or []
                parts = [f"{a.get('label')}={_fmt(a.get('score_0_100'))}" for a in axes if a.get("score_0_100") is not None]
                lines.append(f"  - {st}: " + ", ".join(parts))
            # compact metric dump
            mets = []
            for mk, mv in sorted((card.get("metrics") or {}).items()):
                if not isinstance(mv, dict):
                    continue
                if mv.get("long") is None and mv.get("expected") is None:
                    continue
                mets.append(f"{mk}={_fmt(mv.get('long'))}/{_fmt(mv.get('expected'))}")
            if mets:
                lines.append("  - metrics Long/Expected: " + "; ".join(mets))
    lines.append("")
    lines.append("## 洞察")
    for i in brief.get("insights") or []:
        lines.append(f"- [{i.get('kind')}] {i.get('text')} evidence={json.dumps(i.get('evidence') or {}, ensure_ascii=False)}")
    lines.append("")
    return "\n".join(lines)


def write_coach_artifacts(brief: Dict[str, Any], home_key: str, away_key: str, phase: str) -> Dict[str, str]:
    OUT_BRIEFS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    html_path = OUT_BRIEFS / f"{phase}_{home_key}_vs_{away_key}_{stamp}.html"
    md_path = OUT_BRIEFS / f"{phase}_{home_key}_vs_{away_key}_{stamp}.md"
    full_md = OUT_BRIEFS / "AC_Milan_vs_Parma_FULL_REPORT.md"
    html_path.write_text(render_brief_html(brief), encoding="utf-8")
    md_path.write_text(render_brief_markdown(brief), encoding="utf-8")
    # Keep the known FULL_REPORT path fresh for Milan-Parma offline fixture.
    if {home_key, away_key} == {"ac_milan", "parma"}:
        existing = full_md.read_text(encoding="utf-8") if full_md.exists() else ""
        marker = f"## {'①' if phase == 'pre' else '②' if phase == 'live' else '③'} {phase.capitalize()}"
        # Always rewrite/append a phase section for pre by regenerating a composite when only pre is written.
        if phase == "pre":
            # Preserve live/post sections if present.
            keep = []
            for tag in ("## ② Live", "## ③ Post"):
                idx = existing.find(tag)
                if idx >= 0:
                    # find next section or end
                    nxt = len(existing)
                    for other in ("## ② Live", "## ③ Post"):
                        if other == tag:
                            continue
                        j = existing.find(other, idx + 1)
                        if j >= 0:
                            nxt = min(nxt, j)
                    keep.append(existing[idx:nxt].rstrip() + "\n")
            body = (
                "# AC Milan vs Parma — Framework FULL REPORT\n\n"
                "Radar data paths: `radars.players`, `radars.teams`, `sections.4_radar_wall`.\n\n"
                + render_brief_markdown(brief).replace(f"# {brief.get('fixture')} — PRE coach brief", "## ① Pre")
                + "\n"
                + "".join(keep)
            )
            full_md.write_text(body, encoding="utf-8")
    return {"html": str(html_path), "markdown": str(md_path)}
