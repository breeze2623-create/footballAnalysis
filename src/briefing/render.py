"""HTML and Markdown renderers for detailed match reports.

Both renderers draw the same view model (``src/briefing/report_view.py``), so
the two files always carry the same sections, numbers and wording. JSON alone
is not a deliverable: the HTML report is what a fan, a coach or a sporting
director actually opens.

The HTML is one self-contained file (inline CSS, inline SVG radar charts, a few
lines of script for the optional reading-mode switch). With scripting off, or
on paper, every section is visible.
"""
from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.briefing.audience import AUDIENCE_LABELS
from src.briefing.report_view import build_report_view

OUT_REPORTS = Path("outputs/reports")


def _esc(v: Any) -> str:
    return html.escape("" if v is None else str(v), quote=True)


# ---------------------------------------------------------------------- radar SVG


def _radar_points(scores: Sequence[Any], cx: float, cy: float, r: float) -> str:
    n = len(scores)
    pts = []
    for i, sc in enumerate(scores):
        # A missing axis collapses to the centre: an explicit hole, never an invented mid value.
        ok = isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(float(sc))
        t = max(0.0, min(100.0, float(sc))) / 100.0 if ok else 0.0
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        pts.append(f"{cx + r * t * math.cos(ang):.1f},{cy + r * t * math.sin(ang):.1f}")
    return " ".join(pts)


def _radar_svg(block: Dict[str, Any]) -> str:
    labels: List[str] = block.get("labels") or []
    n = len(labels)
    if n < 3:
        return "<p class='muted'>没有可画的雷达图。</p>"
    size = int(block.get("size") or 300)
    width = size + 120  # room for axis labels on both sides
    cx, cy, r = width / 2, size / 2, size * 0.34
    parts = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        pts = _radar_points([100 * frac] * n, cx, cy, r)
        parts.append(f'<polygon points="{pts}" fill="none" stroke="#d5d9e0" stroke-width="1"/>')
    for i, lab in enumerate(labels):
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
        lx, ly = cx + (r + 16) * math.cos(ang), cy + (r + 16) * math.sin(ang) + 4
        anchor = "start" if math.cos(ang) > 0.25 else "end" if math.cos(ang) < -0.25 else "middle"
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="#d5d9e0" stroke-width="1"/>')
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="12" fill="#3b4350">{_esc(lab)}</text>')
    legend = []
    for s in block.get("series") or []:
        scores = s.get("scores") or []
        if len(scores) != n:
            continue
        color = _esc(s.get("color") or "#555")
        dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        fill = "0.06" if s.get("dash") else "0.16"
        parts.append(
            f'<polygon points="{_radar_points(scores, cx, cy, r)}" fill="{color}" fill-opacity="{fill}" '
            f'stroke="{color}" stroke-width="2"{dash}/>'
        )
        swatch = (
            f'<svg width="22" height="8" aria-hidden="true"><line x1="0" y1="4" x2="22" y2="4" stroke="{color}" '
            f'stroke-width="3"{dash}/></svg>'
        )
        legend.append(f'<span class="lg">{swatch}{_esc(s.get("name"))}</span>')
    names = "、".join(str(s.get("name")) for s in block.get("series") or [])
    out = (
        f'<figure class="radar"><svg viewBox="0 0 {width} {size}" role="img" aria-label="雷达图：{_esc(names)}">'
        + "".join(parts)
        + f'</svg><div class="legend">{"".join(legend)}</div>'
    )
    if block.get("caption"):
        out += f"<figcaption>{_esc(block['caption'])}</figcaption>"
    return out + "</figure>"


# -------------------------------------------------------------------- HTML blocks


def _aud_attr(aud: Sequence[str]) -> str:
    return f' data-aud="{_esc(" ".join(aud))}"' if aud else ""


def _cell_html(c: Dict[str, Any], tag: str = "td") -> str:
    cls = f' class="t-{_esc(c["tone"])}"' if c.get("tone") else ""
    tip = f' title="{_esc(c["tip"])}"' if c.get("tip") else ""
    body = f"<code>{_esc(c.get('v'))}</code>" if c.get("raw") else _esc(c.get("v"))
    if c.get("sub"):
        body += f'<small>{_esc(c["sub"])}</small>'
    return f"<{tag}{cls}{tip}>{body}</{tag}>"


def _table_html(b: Dict[str, Any]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in b.get("headers") or [])
    body = "".join("<tr>" + "".join(_cell_html(c) for c in row) + "</tr>" for row in b.get("rows") or [])
    out = f'<div class="tw{" wide" if b.get("wide") else ""}"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    if b.get("caption"):
        out += f'<p class="caption">{_esc(b["caption"])}</p>'
    return out


def _groups_html(groups: Sequence[Dict[str, Any]]) -> str:
    out = []
    for g in groups:
        if g.get("head"):
            out.append(f'<p class="gh">{_esc(g["head"])}</p>')
        if g.get("items"):
            out.append("<ul>" + "".join(f"<li>{_esc(i)}</li>" for i in g["items"]) + "</ul>")
    return "".join(out)


def _block_html(b: Dict[str, Any]) -> str:
    t = b.get("t")
    if t == "p":
        cls = ' class="muted"' if b.get("muted") else ""
        return f"<p{cls}>{_esc(b.get('text'))}</p>"
    if t == "note":
        items = "".join(f"<li>{_esc(i)}</li>" for i in b.get("items") or [])
        return (
            f'<div class="note note-{_esc(b.get("tone"))}"><strong>{_esc(b.get("title"))}</strong>'
            + (f"<p>{_esc(b['text'])}</p>" if b.get("text") else "")
            + (f"<ul>{items}</ul>" if items else "")
            + "</div>"
        )
    if t == "h":
        level = 4 if int(b.get("level") or 3) >= 4 else 3
        anchor = f' id="{_esc(b["id"])}"' if b.get("id") else ""
        return f"<h{level}{anchor}>{_esc(b.get('text'))}</h{level}>"
    if t == "table":
        return _table_html(b)
    if t == "chips":
        return '<div class="chips">' + "".join(
            f'<span class="chip{(" c-" + _esc(i["tone"])) if i.get("tone") else ""}">{_esc(i["text"])}</span>' for i in b.get("items") or []
        ) + "</div>"
    if t == "radar":
        return _radar_svg(b)
    if t == "list":
        return "<ul>" + "".join(f"<li>{_esc(i)}</li>" for i in b.get("items") or []) + "</ul>"
    if t == "kv":
        return '<dl class="kv">' + "".join(f"<div><dt>{_esc(k)}</dt><dd>{_esc(v)}</dd></div>" for k, v in b.get("items") or []) + "</dl>"
    if t == "links":
        return '<p class="links">' + "".join(f'<a href="{_esc(i["href"])}">{_esc(i["text"])}</a>' for i in b.get("items") or []) + "</p>"
    if t == "cols":
        return '<div class="cols">' + "".join("<div>" + "".join(_block_html(x) for x in col) + "</div>" for col in b.get("cols") or []) + "</div>"
    if t == "aud":
        return f'<div class="aud-block"{_aud_attr(b.get("aud") or [])}>' + "".join(_block_html(x) for x in b.get("blocks") or []) + "</div>"
    if t == "details":
        anchor = f' id="{_esc(b["id"])}"' if b.get("id") else ""
        return (
            f'<details class="card" open{anchor}><summary>{_esc(b.get("summary"))}</summary>'
            + "".join(_block_html(x) for x in b.get("blocks") or [])
            + "</details>"
        )
    if t == "notes3":
        return '<div class="notes3">' + "".join(
            f'<p class="n n-{_esc(aud)}" data-aud="{_esc(aud)}"><span class="tag tag-{_esc(aud)}">{_esc(label)}</span>{_esc(text)}</p>'
            for aud, label, text in b.get("notes") or []
        ) + "</div>"
    if t == "finding":
        see = b.get("see")
        return (
            f'<article class="finding"><h3>{_esc(b.get("title"))}</h3>'
            + (f"<p>{_esc(b['text'])}</p>" if b.get("text") else "")
            + _groups_html(b.get("groups") or [])
            + (f'<p class="see"><a href="{_esc(see["href"])}">明细见“{_esc(see["text"])}”一节</a></p>' if see else "")
            + "</article>"
        )
    return ""


_CSS = """
:root{--bg:#f4f5f7;--card:#fff;--ink:#1c2128;--muted:#5d6877;--line:#e2e5ea;--home:#b3202a;--away:#1f4e79;
--good:#0b7a3e;--bad:#c0392b;--warn:#a05a00;--info:#1d4ed8;--fan:#0e7490;--coach:#b45309;--director:#6d28d9}
*{box-sizing:border-box}
html{scroll-padding-top:132px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC",sans-serif;-webkit-text-size-adjust:100%}
.wrap{max-width:1120px;margin:0 auto;padding:0 20px}
.hero{background:#111827;color:#fff;padding:28px 0 24px}
.hero .kicker{font-size:14px;letter-spacing:.06em;color:#cbd5e1}
.hero h1{margin:4px 0 6px;font-size:30px;line-height:1.3}
.hero .score{font-size:20px;font-weight:600;margin:2px 0 8px}
.hero .headline{margin:8px 0 14px;font-size:17px;color:#e5e7eb}
.facts{display:flex;flex-wrap:wrap;gap:6px 22px;margin:0;font-size:14px;color:#cbd5e1}
.facts div{display:flex;gap:6px}.facts dt{color:#94a3b8}.facts dd{margin:0}
.status{margin:18px 0 0;padding:14px 16px;border-radius:10px;border:1px solid var(--line);border-left-width:6px;background:var(--card)}
.status strong{font-size:17px}.status p{margin:4px 0}.status ul{margin:4px 0 0;padding-left:20px}
.s-warn{border-left-color:var(--warn)}.s-danger{border-left-color:var(--bad)}.s-ok{border-left-color:var(--good)}.s-info{border-left-color:var(--info)}
.toc{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;margin-top:14px;border-bottom:1px solid var(--line)}
.lensbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:14px}
.lensbar button{font:inherit;font-size:14px;padding:5px 14px;border-radius:999px;border:1px solid #c5cad3;background:#fff;color:var(--ink);cursor:pointer}
.lensbar button.on{background:#111827;color:#fff;border-color:#111827}
.toc nav{display:flex;gap:4px 14px;flex-wrap:wrap;margin-top:8px;font-size:14px}
.toc nav a{color:#334155;text-decoration:none;white-space:nowrap}.toc nav a:hover{text-decoration:underline}
#lens-hint{margin:8px 0 0;font-size:14px;color:var(--warn)}
section.sec{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:18px 0}
section.sec>h2{margin:0 0 4px;font-size:22px;line-height:1.4;display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.intro{margin:0 0 12px;color:var(--muted)}
h3{font-size:18px;margin:20px 0 8px}h4{font-size:16px;margin:16px 0 6px}
p{margin:8px 0}.muted{color:var(--muted)}
.for{display:inline-flex;gap:6px;font-size:12px;font-weight:400}
.tag{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;line-height:1.7;color:#fff;margin-right:8px;white-space:nowrap}
.tag-fan{background:var(--fan)}.tag-coach{background:var(--coach)}.tag-director{background:var(--director)}
#lens-fan{border-top:5px solid var(--fan)}#lens-coach{border-top:5px solid var(--coach)}#lens-director{border-top:5px solid var(--director)}
.finding{padding:12px 0;border-top:1px solid var(--line)}.finding:first-of-type{border-top:0}
.finding h3{margin:0 0 4px;font-size:17px}
.finding ul,.note ul,section ul{margin:4px 0 8px;padding-left:22px}
.gh{margin:8px 0 2px;font-weight:600}
.see{font-size:14px;margin:4px 0 0}.see a,.links a{color:var(--info)}
.note{margin:12px 0;padding:10px 14px;border-radius:8px;border:1px solid var(--line);border-left-width:5px;background:#fafbfc}
.note p{margin:2px 0}.note-warn{border-left-color:var(--warn)}.note-danger{border-left-color:var(--bad)}.note-info{border-left-color:var(--info)}.note-ok{border-left-color:var(--good)}
.tw{overflow-x:auto;margin:8px 0 2px;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.5}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#f1f3f6;font-weight:600;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}tbody tr:nth-child(even) td{background:#fbfcfd}
td{font-variant-numeric:tabular-nums}td small{display:block;color:var(--muted);font-size:12px}td:first-child{min-width:7em}
.tw.wide table{min-width:980px}
td code{font-size:12px;color:var(--muted)}
.caption{margin:2px 0 12px;font-size:13px;color:var(--muted)}
.t-good{color:var(--good);font-weight:600}.t-bad{color:var(--bad);font-weight:600}.t-ok{color:var(--good)}.t-warn{color:var(--warn)}.t-danger{color:var(--bad);font-weight:600}.t-muted{color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.chip{font-size:13px;padding:2px 10px;border-radius:999px;border:1px solid var(--line);background:#f6f7f9}
.c-ok{border-color:#9bd3b3;background:#eefaf3;color:var(--good)}.c-warn{border-color:#e8c98c;background:#fff8ea;color:var(--warn)}.c-danger{border-color:#eab0a8;background:#fdf0ee;color:var(--bad)}.c-muted{color:var(--muted)}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:4px 24px;margin:8px 0}
.kv div{display:flex;gap:10px;padding:4px 0;border-bottom:1px dashed var(--line);min-width:0}.kv dt{color:var(--muted);min-width:7em}.kv dd{margin:0;min-width:0;overflow-wrap:anywhere}
.cols{display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:18px;align-items:start}.cols>div{min-width:0}
.radar{margin:0;text-align:center;min-width:0}.radar>svg{display:block;width:100%;max-width:440px;height:auto;margin:0 auto}
.legend{display:flex;flex-wrap:wrap;justify-content:center;gap:4px 14px;font-size:13px}.lg{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
figcaption{font-size:13px;color:var(--muted)}
details.card{border:1px solid var(--line);border-radius:10px;margin:12px 0;padding:0 16px 12px;background:#fff}
details.card>summary{cursor:pointer;font-weight:600;font-size:17px;padding:12px 0}
.notes3 .n{margin:6px 0;padding:6px 10px;border-radius:8px;background:#f7f8fa}
.links{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:14px}
footer{color:var(--muted);font-size:13px;padding:8px 0 40px}
body[data-lens="fan"] [data-aud]:not([data-aud~="fan"]),
body[data-lens="coach"] [data-aud]:not([data-aud~="coach"]),
body[data-lens="director"] [data-aud]:not([data-aud~="director"]){display:none}
@media (max-width:820px){body{font-size:15px}.hero h1{font-size:24px}.cols{grid-template-columns:1fr}section.sec{padding:16px 14px}.wrap{padding:0 12px}.toc nav,.lensbar{flex-wrap:nowrap;overflow-x:auto;padding-bottom:4px}.lensbar button{white-space:nowrap;flex:0 0 auto}.lensbar>span{display:none}html{scroll-padding-top:104px}}
@media print{.toc{position:static}.lensbar,#lens-hint{display:none}body [data-aud]{display:revert !important}section.sec,details.card{break-inside:auto}body{background:#fff}}
"""

_JS = """
(function(){
  var btns=document.querySelectorAll('[data-set-lens]'),hint=document.getElementById('lens-hint');
  function setLens(v){
    document.body.setAttribute('data-lens',v);
    for(var i=0;i<btns.length;i++){var on=btns[i].getAttribute('data-set-lens')===v;btns[i].classList.toggle('on',on);btns[i].setAttribute('aria-pressed',on?'true':'false');}
    if(hint){hint.hidden=(v==='all');}
  }
  for(var i=0;i<btns.length;i++){(function(b){b.addEventListener('click',function(){setLens(b.getAttribute('data-set-lens'));});})(btns[i]);}
  document.addEventListener('click',function(e){
    var a=e.target.closest?e.target.closest('a[href^="#"]'):null;if(!a){return;}
    var t=document.getElementById(decodeURIComponent(a.getAttribute('href').slice(1)));if(!t){return;}
    if(t.offsetParent===null){setLens('all');}
    for(var p=t;p;p=p.parentElement){if(p.tagName==='DETAILS'){p.open=true;}}
  });
})();
"""


def render_report_html(view: Dict[str, Any]) -> str:
    hero, status = view["hero"], view["status"]
    facts = "".join(f"<div><dt>{_esc(k)}</dt><dd>{_esc(v)}</dd></div>" for k, v in hero.get("facts") or [])
    score = hero.get("score")
    status_items = "".join(f"<li>{_esc(i)}</li>" for i in status.get("items") or [])
    nav = "".join(
        f'<a href="#{_esc(s["id"])}"{_aud_attr(s["aud"])}>{_esc(s["title"])}</a>' for s in view["sections"]
    )
    lens = '<button type="button" data-set-lens="all" class="on" aria-pressed="true">全部内容</button>' + "".join(
        f'<button type="button" data-set-lens="{aud}" aria-pressed="false">只看{_esc(label)}相关</button>'
        for aud, label in AUDIENCE_LABELS.items()
    )
    sections = []
    for s in view["sections"]:
        tags = "".join(f'<span class="tag tag-{_esc(a)}">{_esc(AUDIENCE_LABELS[a])}</span>' for a in s["aud"])
        sections.append(
            f'<section class="sec" id="{_esc(s["id"])}"{_aud_attr(s["aud"])}>'
            f'<h2>{_esc(s["title"])}<span class="for" title="这一节主要写给谁看">{tags}</span></h2>'
            + (f'<p class="intro">{_esc(s["intro"])}</p>' if s.get("intro") else "")
            + "".join(_block_html(b) for b in s["blocks"])
            + "</section>"
        )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(hero["title"])} · {_esc(hero["subtitle"])}</title>
<style>{_CSS}</style>
</head>
<body data-lens="all">
<header class="hero"><div class="wrap">
<div class="kicker">{_esc(hero["subtitle"])}</div>
<h1>{_esc(hero["title"])}</h1>
{f'<div class="score">{_esc(score[0])}：{_esc(score[1])}</div>' if score else ''}
{f'<p class="headline">{_esc(hero["headline"])}</p>' if hero.get("headline") else ''}
<dl class="facts">{facts}</dl>
</div></header>
<div class="wrap">
<div class="status s-{_esc(status["tone"])}" id="status" data-status="{_esc(status["code"])}">
<strong>{_esc(status["title"])}</strong><p>{_esc(status["text"])}</p>{f'<ul>{status_items}</ul>' if status_items else ''}
</div>
<div class="toc">
<div class="lensbar" role="group" aria-label="阅读模式"><span>阅读模式：</span>{lens}</div>
<p id="lens-hint" hidden>现在只显示和所选读者相关的章节。点“全部内容”可以看完整报告。</p>
<nav aria-label="目录">{nav}</nav>
</div>
<main>
{"".join(sections)}
</main>
<footer>本报告由程序根据数据文件自动生成，没有手工填写的数字。数据状态、指标含义和阅读规则见“术语表与阅读规则”一节。</footer>
</div>
<script>{_JS}</script>
</body>
</html>
"""


# ----------------------------------------------------------------------- Markdown


def _md(v: Any) -> str:
    return str("" if v is None else v).replace("|", "／").replace("\n", " ").strip()


def _cell_md(c: Dict[str, Any]) -> str:
    text = _md(c.get("v"))
    if c.get("raw"):
        text = f"`{text}`"
    if c.get("sub"):
        text += f"（{_md(c['sub'])}）"
    return text or " "


def _block_md(b: Dict[str, Any], out: List[str]) -> None:
    t = b.get("t")
    if t == "p":
        out += [str(b.get("text") or ""), ""]
    elif t == "note":
        out.append(f"> **{b.get('title')}**" + (f" {b.get('text')}" if b.get("text") else ""))
        out += [f"> - {i}" for i in b.get("items") or []]
        out.append("")
    elif t == "h":
        out += [f"{'####' if int(b.get('level') or 3) >= 4 else '###'} {b.get('text')}", ""]
    elif t == "table":
        headers = b.get("headers") or []
        out.append("| " + " | ".join(_md(h) for h in headers) + " |")
        out.append("|" + "|".join(" --- " for _ in headers) + "|")
        out += ["| " + " | ".join(_cell_md(c) for c in row) + " |" for row in b.get("rows") or []]
        out.append("")
        if b.get("caption"):
            out += [f"*{b['caption']}*", ""]
    elif t == "chips":
        out += ["　".join(f"`{i['text']}`" for i in b.get("items") or []), ""]
    elif t == "radar":
        names = "、".join(str(s.get("name")) for s in b.get("series") or [])
        out += [f"*雷达图（{names}）请看同名的网页版报告；各项分数见旁边的表格。*", ""]
    elif t == "list":
        out += [f"- {i}" for i in b.get("items") or []]
        out.append("")
    elif t == "kv":
        out += [f"- **{k}**：{v}" for k, v in b.get("items") or []]
        out.append("")
    elif t == "links":
        out += ["名单：" + "、".join(str(i["text"]) for i in b.get("items") or []), ""]
    elif t == "cols":
        for col in b.get("cols") or []:
            for x in col:
                _block_md(x, out)
    elif t == "aud":
        for x in b.get("blocks") or []:
            _block_md(x, out)
    elif t == "details":
        out += [f"#### {b.get('summary')}", ""]
        for x in b.get("blocks") or []:
            if x.get("t") == "h":
                out += [f"**{x.get('text')}**", ""]
            else:
                _block_md(x, out)
    elif t == "notes3":
        out += [f"- **写给{label}**：{text}" for _, label, text in b.get("notes") or []]
        out.append("")
    elif t == "finding":
        out += [f"### {b.get('title')}", ""]
        if b.get("text"):
            out += [str(b["text"]), ""]
        for g in b.get("groups") or []:
            if g.get("head"):
                out.append(f"**{g['head']}**")
                out.append("")
            out += [f"- {i}" for i in g.get("items") or []]
            out.append("")
        if b.get("see"):
            out += [f"*明细见“{b['see']['text']}”一节。*", ""]


def render_report_markdown(view: Dict[str, Any]) -> str:
    hero, status = view["hero"], view["status"]
    out: List[str] = [f"# {hero['title']} — {hero['subtitle']}", ""]
    if hero.get("score"):
        out += [f"**{hero['score'][0]}：{hero['score'][1]}**", ""]
    if hero.get("headline"):
        out += [hero["headline"], ""]
    out += [f"- **{k}**：{v}" for k, v in hero.get("facts") or []]
    out.append("")
    out.append(f"> **{status['title']}** {status['text']}")
    out += [f"> - {i}" for i in status.get("items") or []]
    out += ["", "## 目录", ""]
    out += [
        f"- {s['title']}（写给：{'、'.join(AUDIENCE_LABELS[a] for a in s['aud'])}）" for s in view["sections"]
    ]
    out.append("")
    for s in view["sections"]:
        out += [f"## {s['title']}", "", f"*写给：{'、'.join(AUDIENCE_LABELS[a] for a in s['aud'])}*", ""]
        if s.get("intro"):
            out += [s["intro"], ""]
        for b in s["blocks"]:
            _block_md(b, out)
    return "\n".join(out).rstrip() + "\n"


# ------------------------------------------------------------ compatibility entry


def render_brief_html(brief: Dict[str, Any]) -> str:
    return render_report_html(build_report_view(brief))


def render_brief_markdown(brief: Dict[str, Any]) -> str:
    return render_report_markdown(build_report_view(brief))


def write_coach_artifacts(
    brief: Dict[str, Any],
    home_key: str,
    away_key: str,
    phase: str,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Write the HTML and Markdown reports for one phase and return their paths."""
    out_dir = Path(out_dir) if out_dir is not None else OUT_REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    stem = f"{phase}_{home_key}_vs_{away_key}_{stamp}"
    view = build_report_view(brief)
    html_path = out_dir / f"{stem}.html"
    md_path = out_dir / f"{stem}.md"
    html_path.write_text(render_report_html(view), encoding="utf-8")
    md_path.write_text(render_report_markdown(view), encoding="utf-8")
    return {"html": str(html_path), "markdown": str(md_path)}
