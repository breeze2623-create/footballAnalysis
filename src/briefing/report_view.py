"""Reader-facing view of a match document.

Turns the assembled document into ordered sections of simple blocks
(paragraphs, tables, radar charts, findings). The HTML and Markdown renderers
only draw these blocks, so both outputs carry the same content and wording, and
tests can check that wording once instead of parsing markup.

Every section is rendered in full. The three reader sections at the top are an
entry point for each audience, not a replacement for the detail below them.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.briefing.audience import AUDIENCE_LABELS, AUDIENCES, DELIVERY_GAP, DocView
from src.core.glossary import (
    CARD_LABELS,
    CHANNEL_LABELS,
    CHANNEL_ORDER,
    CROSSCHECK_STATUS_LABELS,
    CROSSCHECK_STATUS_TONES,
    EVIDENCE_HIDDEN,
    EVIDENCE_LABELS,
    GOAL_DESCRIPTION_LABELS,
    INSIGHT_KIND_AUDIENCES,
    INSIGHT_KIND_LABELS,
    INSIGHT_KIND_ORDER,
    ISSUE_LABELS,
    LINE_ORDER,
    LIVE_DRAIN_LABELS,
    LIVE_FUNNEL_GROUPS,
    LIVE_FUNNEL_SHARE_KEYS,
    LOAD_MEANINGS,
    LOAD_TONES,
    MISSING_REASON_LABELS,
    PHASE_LABELS,
    PLAYER_METRICS,
    READING_RULES,
    SECOND_HALF_MODEL_LABELS,
    SECOND_HALF_SCRIPT_LABELS,
    SHOT_OUTCOME_LABELS,
    SHOT_SITUATION_LABELS,
    STATE_LABELS,
    STATE_MEANINGS,
    TEAM_CONTEXT_METRICS,
    TEAM_METRICS,
    TEAM_STAT_GROUP_LABELS,
    TEAM_STAT_LABELS,
    TERMS,
    TIER_LABELS,
    TIER_MEANINGS,
    UNAVAILABLE_TYPE_LABELS,
    VETO_STATUS_LABELS,
    VETO_STATUS_TONES,
    WEATHER_LABELS,
    better_label,
    confidence_band,
    delta_tone,
    fmt_delta,
    fmt_metric,
    fmt_num,
    has_injury,
    injury_label,
    is_number,
    line_label,
    LIVE_ACTUAL_KEYS,
    MULTI_MATCH_ONLY_KEYS,
    POST_ACTUAL_KEYS,
    load_label,
    metric_info,
    rating_band,
    return_label,
)

ALL = list(AUDIENCES)
PRO = ["coach", "director"]

HOME_COLOR = "#b3202a"
AWAY_COLOR = "#1f4e79"
EXPECTED_COLOR = "#d97706"
ACTUAL_COLOR = "#15803d"
UPDATED_COLOR = "#7c3aed"

SECTION_TITLES = {
    "guide": "怎么读这份报告",
    "lens-fan": "球迷视角",
    "lens-coach": "教练视角",
    "lens-director": "体育总监视角",
    "match": "比赛事实",
    "teams": "球队对比",
    "lines": "分线对位",
    "players": "球员档案",
    "watch": "小样本观察区",
    "board": "长期评分更新榜",
    "insights": "全部洞察",
    "crosscheck": "两队数据交叉验证",
    "veto": "人工核查清单",
    "appendix": "附录",
    "glossary": "术语表与阅读规则",
}


# ------------------------------------------------------------------ block makers


def P(text: str, muted: bool = False) -> Dict[str, Any]:
    return {"t": "p", "text": text, "muted": muted}


def NOTE(tone: str, title: str, text: str = "", items: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"t": "note", "tone": tone, "title": title, "text": text, "items": list(items or [])}


def H(text: str, level: int = 3, anchor: str = "") -> Dict[str, Any]:
    return {"t": "h", "text": text, "level": level, "id": anchor}


def CELL(v: Any, tone: str = "", sub: str = "", raw: bool = False, tip: str = "") -> Dict[str, Any]:
    return {"v": "—" if v is None else str(v), "tone": tone, "sub": sub, "raw": raw, "tip": tip}


def TABLE(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str = "", wide: bool = False) -> Dict[str, Any]:
    norm = [[c if isinstance(c, dict) else CELL(c) for c in row] for row in rows]
    return {"t": "table", "headers": list(headers), "rows": norm, "caption": caption, "wide": wide}


def CHIPS(items: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    return {"t": "chips", "items": [{"text": t, "tone": tone} for t, tone in items if t]}


def RADAR(labels: Sequence[str], series: Sequence[Dict[str, Any]], caption: str = "", size: int = 300) -> Dict[str, Any]:
    return {"t": "radar", "labels": list(labels), "series": list(series), "caption": caption, "size": size}


def LIST(items: Sequence[str]) -> Dict[str, Any]:
    return {"t": "list", "items": [i for i in items if i]}


def KV(items: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    return {"t": "kv", "items": [(k, str(v)) for k, v in items if v not in (None, "")]}


def DETAILS(summary: str, blocks: Sequence[Dict[str, Any]], anchor: str = "") -> Dict[str, Any]:
    return {"t": "details", "summary": summary, "blocks": [b for b in blocks if b], "id": anchor}


def COLS(*cols: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"t": "cols", "cols": [[b for b in col if b] for col in cols]}


def AUD(aud: Sequence[str], blocks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Blocks meant for some readers only; hidden when another reading mode is chosen."""
    return {"t": "aud", "aud": list(aud), "blocks": [b for b in blocks if b]}


def LINKS(items: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    return {"t": "links", "items": [{"text": t, "href": h} for t, h in items]}


def _section(sid: str, aud: Sequence[str], blocks: Sequence[Optional[Dict[str, Any]]], intro: str = "", title: str = "") -> Optional[Dict[str, Any]]:
    blocks = [b for b in blocks if b]
    if not blocks:
        return None
    return {"id": sid, "title": title or SECTION_TITLES[sid], "aud": list(aud), "intro": intro, "blocks": blocks}


# ----------------------------------------------------------------------- helpers


def _parse_dt(value: Any) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).strip().rstrip("Z")
    if "T" in text and "." in text:
        text = text.split(".")[0]
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def fmt_utc(value: Any) -> str:
    dt = _parse_dt(value)
    return f"{dt:%Y-%m-%d %H:%M}（协调世界时）" if dt else ""


def fmt_kickoff(value: Any) -> str:
    dt = _parse_dt(value)
    if not dt:
        return ""
    bj = dt + timedelta(hours=8)
    return f"北京时间 {bj:%Y-%m-%d %H:%M}（协调世界时 {dt:%m-%d %H:%M}）"


def _i(v: Any) -> str:
    return str(int(round(float(v)))) if is_number(v) else "—"


def _n(v: Any, digits: int = 2, signed: bool = False) -> str:
    return fmt_num(v, digits, signed)


def _yes_no(v: Any) -> str:
    if v is None:
        return "—"
    return "是" if v else "否"


def _plain(v: Any) -> str:
    """Provider value as published: whole numbers stay whole, decimals keep two places, text stays text."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return _yes_no(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else fmt_num(v, 2)
    return str(v)


def _funnel_value(key: str, v: Any, team: Optional[Dict[str, Any]] = None) -> str:
    # Shot-placement quality cannot be zero when a shot was on target: the feed has not published it yet.
    if key == "xgot_shotmap_sum" and v == 0 and is_number((team or {}).get("shots_on_target")) and team["shots_on_target"] > 0:
        return "—"
    if key in LIVE_FUNNEL_SHARE_KEYS and is_number(v):
        return fmt_num(float(v) * 100.0, 1, signed=key.endswith("_delta")) + "%"
    if key.endswith("_delta") and is_number(v):
        return fmt_num(v, 2, signed=True)
    return _plain(v)


def _mv(card: Dict[str, Any], key: str, state: str = "long") -> Optional[float]:
    v = ((card.get("metrics") or {}).get(key) or {}).get(state)
    return float(v) if is_number(v) else None


def _load_cell(code: Any, mins: Any = None) -> Dict[str, Any]:
    sub = f"近14天 {_i(mins)} 分钟" if is_number(mins) else ""
    return CELL(load_label(code), LOAD_TONES.get(str(code), "muted"), sub, tip=LOAD_MEANINGS.get(str(code), ""))


def _injury_cell(card: Dict[str, Any]) -> Dict[str, Any]:
    tag = card.get("current_tm_injury") if "current_tm_injury" in card else card.get("injury")
    if not has_injury(tag) and not card.get("is_muscle_injury"):
        return CELL("无", "muted")
    return CELL(injury_label(tag), "danger", "肌肉伤" if card.get("is_muscle_injury") else "")


def _delta_cell(key: str, a: Any, b: Any, scope: str = "player") -> Dict[str, Any]:
    if not (is_number(a) and is_number(b)):
        return CELL("—", "muted")
    return CELL(fmt_delta(key, a, b, scope), delta_tone(key, a, b, scope, eps=1e-6))


def _evidence_value(key: str, v: Any) -> str:
    if isinstance(v, bool):
        return _yes_no(v)
    if key in ("load_light_14d", "load_light"):
        return load_label(v)
    if key == "sample_tier":
        return TIER_LABELS.get(str(v), str(v))
    if key == "line":
        return line_label(v)
    if is_number(v):
        if key in ("mins_14d", "window_mins", "threshold"):
            return _i(v)
        return _n(v, 3 if key == "consistency_cv" else 2)
    return str(v)


def evidence_text(ev: Optional[Dict[str, Any]]) -> str:
    """Machine evidence restated for a reader; bookkeeping fields are dropped."""
    parts = []
    for key, value in (ev or {}).items():
        if key in EVIDENCE_HIDDEN or value is None:
            continue
        parts.append(f"{EVIDENCE_LABELS.get(key, key)} {_evidence_value(key, value)}")
    return "；".join(parts)


def _group_bullets(bullets: Sequence[str]) -> List[Dict[str, Any]]:
    """Bullets ending with a colon head the items that follow them."""
    groups: List[Dict[str, Any]] = []
    for b in bullets:
        if b.endswith("："):
            groups.append({"head": b, "items": []})
        else:
            if not groups:
                groups.append({"head": "", "items": []})
            groups[-1]["items"].append(b)
    return groups


def _first_sentence(text: str) -> str:
    cut = text.find("。")
    return text[: cut + 1] if cut >= 0 else text


# ------------------------------------------------------------------ hero + status


def _status(d: DocView) -> Dict[str, Any]:
    val = d.doc.get("validation") or {}
    status = val.get("STATUS")
    issues = val.get("issues") or []

    def _lines(level: str) -> List[str]:
        seen: Dict[str, int] = {}
        for it in issues:
            if it.get("level") != level:
                continue
            label = ISSUE_LABELS.get(str(it.get("code")), str(it.get("message") or it.get("code")))
            seen[label] = seen.get(label, 0) + 1
        return [f"{label}（{n} 处）" if n > 1 else label for label, n in seen.items()]

    unchecked = sum(1 for v in d.veto if v.get("status") == "unchecked")
    offline = bool(d.appendix.get("offline_fixture_acceptance"))
    if status == "FAIL":
        return {
            "code": "FAIL",
            "tone": "danger",
            "title": "数据校验未通过：这份报告不能作为结论使用",
            "text": "下面列出没有通过的检查。在问题修复之前，三个读者视角的解读已经隐藏，后文的数据表只供排查问题。",
            "items": _lines("FAIL"),
        }
    if status == "NEEDS_REVIEW":
        text = "数据校验没有发现错误，但还有需要人确认的事项，所以这份报告只代表数据侧的结论，不能当作最终放行的依据。"
        items = _lines("NEEDS_REVIEW")
        if unchecked:
            items = [f"人工核查清单 {len(d.veto)} 项中还有 {unchecked} 项没有核查（见“人工核查清单”一节）"] + [
                i for i in items if i != ISSUE_LABELS["manual_veto_pending"]
            ]
        return {"code": "NEEDS_REVIEW", "tone": "warn", "title": "待人工复核，尚未放行", "text": text, "items": items}
    if status == "PASS" and offline:
        return {
            "code": "OFFLINE_SAMPLE",
            "tone": "info",
            "title": "离线验收样本，不是正式放行的报告",
            "text": "人工核查清单是由离线验收脚本代为勾选的，没有真人核查。这份文件只用于检验流程，不能当作正式结论对外使用。",
            "items": [],
        }
    if status == "PASS":
        return {
            "code": "PASS",
            "tone": "ok",
            "title": "已通过数据校验和人工核查",
            "text": "数据校验没有发现错误，人工核查清单已全部核查通过。",
            "items": [],
        }
    return {
        "code": "UNKNOWN",
        "tone": "warn",
        "title": "这份报告还没有经过数据校验",
        "text": "没有找到校验结果，请先按未放行处理。",
        "items": [],
    }


def _hero(d: DocView) -> Dict[str, Any]:
    phase_label = PHASE_LABELS.get(d.phase, d.phase)
    if d.phase == "live" and d.live.get("status") == "HT":
        phase_label = "赛中（半场）"
    ctx = d.story.get("context") or {}
    kick = d.context.get("kickoff") or {}
    competition = ctx.get("competition") or d.live.get("competition") or kick.get("competition")
    if ctx.get("round") and competition and str(ctx.get("round")) not in str(competition):
        competition = f"{competition} 第 {ctx.get('round')} 轮"
    kickoff = ctx.get("kickoff_utc") or d.live.get("kickoff_utc") or kick.get("kickoff_utc")
    facts: List[Tuple[str, str]] = []
    if competition:
        facts.append(("赛事", str(competition)))
    if kickoff:
        facts.append(("开球时间", fmt_kickoff(kickoff)))
    facts.append(("主场球队", d.hn))
    score = None
    if d.phase == "live":
        sc = d.live.get("score") or {}
        if is_number(sc.get("home")) and is_number(sc.get("away")):
            score = ("半场比分", f"{d.hn} {_i(sc['home'])} 比 {_i(sc['away'])} {d.an}")
    if d.phase == "post":
        sc = d.story.get("score") or {}
        if is_number(sc.get("home")) and is_number(sc.get("away")):
            score = ("终场比分", f"{d.hn} {_i(sc['home'])} 比 {_i(sc['away'])} {d.an}")
    asof = [fmt_utc((d.teams[s].get("provenance") or {}).get("engine2_as_of_utc")) for s in ("home", "away")]
    asof = [a for a in asof if a]
    if asof:
        facts.append(("长期数据截至", min(asof)))
    if d.doc.get("generated_utc"):
        facts.append(("报告生成时间", fmt_utc(d.doc.get("generated_utc"))))
    headline = ""
    fan_items = ((d.doc.get("audience_views") or {}).get("fan") or {}).get("items") or []
    if fan_items:
        headline = _first_sentence(str(fan_items[0].get("text") or ""))
    if headline and score:
        # The fan headline already states the score (and the outcome); do not print it twice.
        score = None
    return {
        "title": f"{d.hn} 对 {d.an}",
        "subtitle": f"{phase_label}详细报告",
        "phase": d.phase,
        "phase_label": phase_label,
        "home": d.hn,
        "away": d.an,
        "score": score,
        "facts": facts,
        "headline": headline,
    }


# ------------------------------------------------------------------------- guide


def _sec_guide(d: DocView) -> Optional[Dict[str, Any]]:
    extras = {
        "pre": ("“球员档案”", "“分线对位”和“球员档案”里的教练提示", "“小样本观察区”“人工核查清单”和附录里的数据来源"),
        "live": ("“比赛事实”和“球员档案”", "“比赛事实”里的分时段节奏、板凳和体能投影", "“比赛事实”里的体能投影、“人工核查清单”和附录里的数据来源"),
        "post": ("“比赛事实”和“长期评分更新榜”", "“比赛事实”里的换人和球队数据、“分线对位”", "“长期评分更新榜”“人工核查清单”和附录里的模型复盘"),
    }.get(d.phase, ("“球员档案”", "“分线对位”", "“人工核查清单”"))
    readers = TABLE(
        ["读者", "先读哪一节", "想深入再看", "这一节回答的问题"],
        [
            ["球迷", "球迷视角", f"{extras[0]}；每张球员卡片的第一句话是写给球迷的；不懂的词查“术语表”", "这场比赛怎么看、该看谁、结果意味着什么"],
            ["教练", "教练视角", f"{extras[1]}；每张球员卡片有一句教练提示", "对手哪里强、哪里能打、我的人能不能用"],
            ["体育总监", "体育总监视角", f"{extras[2]}；每张球员卡片有一句总监提示", "哪些球员是可靠资产、风险在哪、数据能信到什么程度"],
        ],
    )
    present = {"pre": ("long", "expected"), "live": ("long", "expected", "actual"), "post": ("long", "expected", "actual", "updated_long")}.get(d.phase, ("long",))
    states = TABLE(
        ["数据状态", "含义", "本报告里有没有"],
        [
            [STATE_LABELS[s], STATE_MEANINGS[s], CELL("有", "ok") if s in present else CELL("这个阶段没有", "muted")]
            for s in ("long", "expected", "actual", "updated_long")
        ],
        caption="所有球员和球队的数字都属于这四种状态之一。先看长期水平，再看本场预期，最后才看本场实际。",
    )
    marks = LIST([
        "“—”表示没有数据。没有数据不等于0，报告不会用0来填补缺失。",
        "绿色数字表示比对照值更好，红色数字表示更差。对“越低越好”的指标（比如被过、丢失球权），数值变小才是变好。",
        "负荷灯按近14天的出场分钟划分：绿灯正常，黄灯需要关注，红灯偏高，“无记录”表示近14天没有出场。",
        "雷达图每一项是0到100分，越靠外越好，“越低越好”的指标已经反过来画。这是固定刻度，不是联赛排名。",
    ])
    phase_note = {
        "pre": NOTE(
            "info",
            "赛前报告里的球员名单不是预测首发",
            "名单是两队近期出场至少270分钟的全部球员（核心样本）。带伤病标签的球员也在名单里，能否出场需要另行确认。",
        ),
        "live": NOTE(
            "warn",
            "赛中数据是临时数据",
            "本场实际来自半场时的数据快照，半场数值乘以2折算成每90分钟，赛后可能被数据商修正。它用来提示“谁需要关注”，不用来改变对球员长期水平的判断。",
        ),
        "post": NOTE(
            "info",
            "赛后更新是简单加权，不是重新建模",
            "赛后更新把本场数据按出场分钟并入长期水平，所以单场比赛带来的变化很小。本场没有数据的指标不会更新。",
        ),
    }.get(d.phase)
    return _section(
        "guide",
        ALL,
        [
            P("这份报告同时写给三类读者。每类读者在前面有一节自己的结论，后面的球队、球员和洞察明细是三类读者共用的依据，全部完整列出。"),
            readers,
            H("四种数据状态", 3),
            states,
            H("颜色和标记", 3),
            marks,
            phase_note,
        ],
    )


# ------------------------------------------------------------------ reader lenses


def _finding(d: DocView, item: Dict[str, Any]) -> Dict[str, Any]:
    see = str(item.get("see") or "")
    return {
        "t": "finding",
        "title": str(item.get("title") or ""),
        "text": str(item.get("text") or ""),
        "groups": _group_bullets(item.get("bullets") or []),
        "see": {"href": f"#{see}", "text": SECTION_TITLES.get(see, "")} if see in SECTION_TITLES else None,
    }


def _sec_lens(d: DocView, aud: str, blocked: bool) -> Optional[Dict[str, Any]]:
    view = (d.doc.get("audience_views") or {}).get(aud) or {}
    items = view.get("items") or []
    if blocked:
        blocks: List[Dict[str, Any]] = [
            NOTE("danger", "解读已隐藏", "数据校验没有通过。为了避免基于有问题的数据下结论，这个视角的解读在问题修复前不显示。")
        ]
    else:
        blocks = [_finding(d, it) for it in items]
    if not blocks:
        return None
    return _section(f"lens-{aud}", [aud], blocks, intro=f"这一节回答：{view.get('question') or ''}")


# -------------------------------------------------------------------- match facts


def _side_name(d: DocView, is_home: Any) -> str:
    return d.hn if is_home else d.an


def _unavailable_table(d: DocView, block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = []
    for side in ("home", "away"):
        for row in (block or {}).get(side) or []:
            rows.append([
                row.get("name"),
                d.name(side),
                UNAVAILABLE_TYPE_LABELS.get(str(row.get("type")), "缺阵"),
                return_label(row.get("return")) if row.get("return") else "—",
            ])
    if not rows:
        return None
    return TABLE(["球员", "球队", "原因", "预计回归"], rows, caption="预计回归时间来自数据商，可能滞后。")


def _shot_outcome(shot: Dict[str, Any]) -> str:
    if shot.get("is_blocked"):
        return "被防守球员封堵"
    if shot.get("is_saved_off_line"):
        return "被门线解围"
    if shot.get("event_type") == "AttemptSaved":
        return "被门将扑出"
    return SHOT_OUTCOME_LABELS.get(str(shot.get("event_type")), str(shot.get("event_type") or "—"))


def _match_live(d: DocView) -> List[Optional[Dict[str, Any]]]:
    live = d.live
    if not live.get("available"):
        return [NOTE("warn", "这份快照没有球队层面的比赛数据", str(live.get("reason") or "只有球员评分可用。"))]
    blocks: List[Optional[Dict[str, Any]]] = []
    sc = live.get("score") or {}
    forms = live.get("formations") or {}
    ratings = live.get("team_ratings") or {}
    blocks.append(KV([
        ("半场比分", f"{d.hn} {_i(sc.get('home'))} 比 {_i(sc.get('away'))} {d.an}" if is_number(sc.get("home")) else None),
        ("阵型", f"{d.hn} {forms.get('home')}，{d.an} {forms.get('away')}" if forms.get("home") and forms.get("away") else None),
        ("球队半场评分", f"{d.hn} {_n(ratings.get('home'))}，{d.an} {_n(ratings.get('away'))}" if is_number(ratings.get("home")) else None),
        ("半场分析生成时间", fmt_utc(live.get("snapshot_generated_utc"))),
    ]))
    blocks.append(NOTE("warn", "以下都是半场时的临时数据", "赛后可能被数据商修正；数值只覆盖上半场。"))
    home, away = (live.get("teams") or {}).get("home") or {}, (live.get("teams") or {}).get("away") or {}
    for title, fields in LIVE_FUNNEL_GROUPS:
        rows = []
        for key, label in fields:
            if key not in home and key not in away:
                continue
            rows.append([label, _funnel_value(key, home.get(key), home), _funnel_value(key, away.get(key), away)])
        if rows:
            blocks.append(H(f"球队上半场数据：{title}", 4))
            blocks.append(TABLE(["项目", d.hn, d.an], rows))
    tempo = live.get("tempo") or []
    if tempo:
        blocks.append(H("分时段节奏", 4))
        blocks.append(TABLE(
            ["时段（分钟）", f"{d.hn}射门", f"{d.hn}预期进球", f"{d.hn}赛前预期", f"{d.an}射门", f"{d.an}预期进球", f"{d.an}赛前预期"],
            [
                [
                    s.get("segment"),
                    _i(s.get("home_shots")),
                    _n(s.get("home_xg")),
                    _n(s.get("pre_exp_home_xg")),
                    _i(s.get("away_shots")),
                    _n(s.get("away_xg")),
                    _n(s.get("pre_exp_away_xg")),
                ]
                for s in tempo
            ],
            caption="“赛前预期”是按两队长期水平推算的这个时段应有的预期进球。",
        ))
    mom = live.get("momentum") or {}
    if is_number(mom.get("minutes_tracked")):
        blocks.append(P(
            f"场面优势（数据商的场面势头指标）：{_i(mom.get('minutes_tracked'))} 分钟里，{d.hn}占优 {_i(mom.get('home_dominant_mins'))} 分钟，"
            f"{d.an}占优 {_i(mom.get('away_dominant_mins'))} 分钟，均势 {_i(mom.get('neutral_mins'))} 分钟。"
        ))
    shots = live.get("shots") or []
    if shots:
        blocks.append(H("上半场逐脚射门", 4))
        blocks.append(TABLE(
            ["分钟", "球员", "球队", "预期进球", "方式", "射门位置", "是否在禁区内", "结果"],
            [
                [
                    s.get("minute"),
                    s.get("player"),
                    d.team_label(s.get("team")),
                    _n(s.get("xg"), 3),
                    SHOT_SITUATION_LABELS.get(str(s.get("situation")), str(s.get("situation") or "—")),
                    CHANNEL_LABELS.get(str(s.get("channel")), str(s.get("channel") or "—")),
                    _yes_no(s.get("inside_box")),
                    _shot_outcome(s),
                ]
                for s in shots
            ],
            caption="“结果”按事件记录区分被封堵、被门线解围和被门将扑出；球队数据表里的“射正”是数据商的口径，可能和这里的结果对不上。",
        ))
    ch = live.get("five_channels") or {}
    if ch:
        blocks.append(H("上半场射门位置（五条通道）", 4))
        blocks.append(TABLE(
            ["通道", f"{d.hn}射门", f"{d.hn}预期进球", f"{d.an}射门", f"{d.an}预期进球"],
            [
                [
                    CHANNEL_LABELS[c],
                    _i((ch.get(c) or {}).get("home_shots")),
                    _n((ch.get(c) or {}).get("home_npxg"), 3),
                    _i((ch.get(c) or {}).get("away_shots")),
                    _n((ch.get(c) or {}).get("away_npxg"), 3),
                ]
                for c in CHANNEL_ORDER
                if c in ch
            ],
            caption="按射门发生时的横向位置划分，统计的是射门地点，不是进攻发起的路线。",
        ))
    for side in ("home", "away"):
        bench = list((live.get("bench") or {}).get(side) or [])
        if not bench:
            continue
        bench.sort(key=lambda b: -(float(b["pre_rating_avg_15m"]) if is_number(b.get("pre_rating_avg_15m")) else -1.0))
        blocks.append(H(f"{d.name(side)}的板凳（长期数据）", 4))
        cover = (live.get("bench_coverage") or {}).get(side) or {}
        dropped = cover.get("without_long_data") or []
        if dropped:
            blocks.append(P(
                f"替补名单上共 {_i(cover.get('listed'))} 人，下表列出有长期数据的 {len(bench)} 人；"
                f"{'、'.join(str(n) for n in dropped)} 没有长期数据，没有列出。",
                muted=True,
            ))
        blocks.append(TABLE(
            ["球员", "位置", "平均评分", "预期进球", "预期助攻", "创造机会", "成功过人", "防守动作", "在场影响", "样本分钟", "赛前近14天分钟"],
            [
                [
                    b.get("player_name"),
                    line_label(b.get("line")),
                    _n(b.get("pre_rating_avg_15m")),
                    _n(b.get("pre_xg_p90")),
                    _n(b.get("pre_xa_p90")),
                    _n(b.get("pre_chances_created_p90")),
                    _n(b.get("pre_dribbles_succ_p90")),
                    _n(b.get("pre_def_actions_p90")),
                    _n(b.get("pre_on_off_npxg_p90"), signed=True),
                    CELL(_i(b.get("pre_window_mins")), "warn" if is_number(b.get("pre_window_mins")) and b["pre_window_mins"] < 270 else "", "小样本" if is_number(b.get("pre_window_mins")) and b["pre_window_mins"] < 270 else ""),
                    _i(b.get("pre_14d_mins")),
                ]
                for b in bench
            ],
            caption="预期进球、预期助攻、创造机会、成功过人、防守动作都是每90分钟的数值。",
            wide=True,
        ))
    proj_rows = []
    for side in ("home", "away"):
        for p in (live.get("load_projection") or {}).get(side) or []:
            code = p.get("projected_ft_load_light")
            proj_rows.append([
                p.get("player_name"),
                d.name(side),
                line_label(p.get("line")),
                _i(p.get("pre_14d_mins")),
                _i(p.get("live_14d_mins_at_ht")),
                _i(p.get("projected_ft_14d_mins")),
                CELL(load_label(code), LOAD_TONES.get(str(code), "muted")),
            ])
    if proj_rows:
        blocks.append(H("首发球员的体能投影", 4))
        blocks.append(TABLE(
            ["球员", "球队", "位置", "赛前近14天分钟", "半场时", "踢满全场", "踢满全场后的负荷灯"],
            proj_rows,
            caption="按近14天各项赛事的出场分钟推算：如果踢满全场，负荷灯会变成什么颜色。",
        ))
    drain = live.get("physical_drain") or {}
    drain_rows = [[label, _plain(drain.get(key))] for key, label in LIVE_DRAIN_LABELS if key in drain]
    if drain_rows:
        blocks.append(H("对抗强度与消耗", 4))
        blocks.append(TABLE(["项目", "数值"], drain_rows, caption="对抗与防守事件数是两队赢得的对抗、抢断、拦截和犯规次数的总和，不是身体对抗的总次数；数值越大说明比赛越耗体力。"))
    una = _unavailable_table(d, live.get("unavailable") or {})
    if una:
        blocks.append(H("本场缺阵名单", 4))
        blocks.append(una)
    for note in live.get("data_notes") or []:
        blocks.append(NOTE("info", "半场分析程序的备注", str(note)))
    return blocks


def _match_post(d: DocView) -> List[Optional[Dict[str, Any]]]:
    story = d.story
    if not story:
        return []
    blocks: List[Optional[Dict[str, Any]]] = []
    sc = story.get("score") or {}
    ctx = story.get("context") or {}
    forms = story.get("formations") or {}
    coaches = story.get("coaches") or {}
    weather = ctx.get("weather") or {}
    potm = story.get("player_of_the_match") or {}
    place = "，".join(str(x) for x in (ctx.get("stadium"), ctx.get("city")) if x)
    blocks.append(KV([
        ("终场比分", f"{d.hn} {_i(sc.get('home'))} 比 {_i(sc.get('away'))} {d.an}" if is_number(sc.get("home")) else None),
        ("赛事", f"{ctx.get('competition')} 第 {ctx.get('round')} 轮" if ctx.get("competition") and ctx.get("round") else ctx.get("competition")),
        ("开球时间", fmt_kickoff(ctx.get("kickoff_utc"))),
        ("比赛地点", place),
        ("现场观众", f"{_i(ctx.get('attendance'))} 人" if is_number(ctx.get("attendance")) else None),
        ("主裁判", ctx.get("referee")),
        ("天气", f"{_i(weather.get('temperature_c'))} 摄氏度，{WEATHER_LABELS.get(str(weather.get('description')), str(weather.get('description') or ''))}" if is_number(weather.get("temperature_c")) else None),
        ("阵型", f"{d.hn} {forms.get('home')}，{d.an} {forms.get('away')}" if forms.get("home") and forms.get("away") else None),
        ("主教练", f"{d.hn} {coaches.get('home')}，{d.an} {coaches.get('away')}" if coaches.get("home") and coaches.get("away") else None),
        ("数据商评出的全场最佳", f"{potm.get('player_name')}（{d.team_label(potm.get('team_name'))}），评分 {_n(potm.get('rating'), 1)}" if potm.get("player_name") else None),
    ]))
    events: List[Tuple[float, int, List[Any]]] = []
    for g in story.get("goals") or []:
        how = GOAL_DESCRIPTION_LABELS.get(str(g.get("description")), str(g.get("description") or ""))
        score = g.get("score") or {}
        detail = f"{g.get('player')}" + (f"，{how}" if how else "")
        if is_number(score.get("home")) and is_number(score.get("away")):
            detail += f"，比分变为 {_i(score['home'])} 比 {_i(score['away'])}"
        events.append((float(g.get("minute") or 0), 1, [g.get("minute_label") or g.get("minute"), CELL("进球", "ok"), _side_name(d, g.get("is_home")), detail]))
    for c in story.get("cards") or []:
        tone = "danger" if c.get("card") in ("Red", "YellowRed") else "warn"
        label = "直接红牌" if c.get("card") == "Red" else CARD_LABELS.get(str(c.get("card")), "罚牌")
        events.append((float(c.get("minute") or 0), 2, [c.get("minute_label") or c.get("minute"), CELL(label, tone), _side_name(d, c.get("is_home")), c.get("player")]))
    for s in story.get("substitutions") or []:
        detail = f"{s.get('player_in')} 换下 {s.get('player_out')}" + ("（数据商标记为因伤下场）" if s.get("injured_out") else "")
        events.append((float(s.get("minute") or 0), 0, [s.get("minute"), "换人", _side_name(d, s.get("is_home")), detail]))
    if events:
        events.sort(key=lambda e: (e[0], e[1]))
        blocks.append(H("比赛事件", 4))
        blocks.append(TABLE(["分钟", "事件", "球队", "详情"], [e[2] for e in events]))
    for grp in story.get("team_stats") or []:
        rows = [
            [TEAM_STAT_LABELS.get(str(r.get("key")), str(r.get("title") or r.get("key"))), _plain(r.get("home")), _plain(r.get("away"))]
            for r in grp.get("rows") or []
        ]
        if rows:
            blocks.append(H(f"全场球队数据：{TEAM_STAT_GROUP_LABELS.get(str(grp.get('key')), str(grp.get('title') or ''))}", 4))
            blocks.append(TABLE(["项目", d.hn, d.an], rows))
    if story.get("home_starters") and story.get("away_starters"):
        blocks.append(H("首发名单", 4))
        blocks.append(TABLE(
            [d.hn, d.an],
            [
                [h, a]
                for h, a in zip(
                    list(story["home_starters"]) + ["—"] * max(0, len(story["away_starters"]) - len(story["home_starters"])),
                    list(story["away_starters"]) + ["—"] * max(0, len(story["home_starters"]) - len(story["away_starters"])),
                )
            ],
        ))
    una = _unavailable_table(d, story.get("unavailable") or {})
    if una:
        blocks.append(H("本场缺阵名单", 4))
        blocks.append(una)
    return blocks


def _sec_match(d: DocView) -> Optional[Dict[str, Any]]:
    if d.phase == "live":
        return _section("match", ALL, _match_live(d), intro="半场时的比赛数据：球队数据、节奏、射门、板凳和体能投影。", title="比赛事实（半场）")
    if d.phase == "post":
        return _section("match", ALL, _match_post(d), intro="终场结果和全场数据。赛果和红黄牌是解读球员表现的背景，能力判断仍以球员档案为准。", title="比赛事实（全场）")
    return None


# ---------------------------------------------------------------------- team view


def _team_radar_block(d: DocView) -> Optional[Dict[str, Any]]:
    wall = ((d.doc.get("sections") or {}).get("4_radar_wall") or {}).get("teams") or {}
    hk, ak = d.teams["home"].get("team_key"), d.teams["away"].get("team_key")
    hl, al = wall.get(hk), wall.get(ak)
    if not hl or not al:
        return None
    he, ae = wall.get(f"{hk}_expected"), wall.get(f"{ak}_expected")
    labels = [str(a.get("label")) for a in hl.get("axes") or []]

    def _scores(r: Optional[Dict[str, Any]]) -> List[Optional[float]]:
        return [a.get("score_0_100") for a in (r or {}).get("axes") or []]

    series = [
        {"name": f"{d.hn} 长期水平", "scores": _scores(hl), "color": HOME_COLOR, "dash": False},
        {"name": f"{d.an} 长期水平", "scores": _scores(al), "color": AWAY_COLOR, "dash": False},
    ]
    headers = ["项目", f"{d.hn} 长期", f"{d.an} 长期"]
    cols = [_scores(hl), _scores(al)]
    if he and ae:
        series.append({"name": f"{d.hn} 本场预期", "scores": _scores(he), "color": HOME_COLOR, "dash": True})
        series.append({"name": f"{d.an} 本场预期", "scores": _scores(ae), "color": AWAY_COLOR, "dash": True})
        headers += [f"{d.hn} 本场预期", f"{d.an} 本场预期"]
        cols += [_scores(he), _scores(ae)]
    rows = [[lab] + [_n(c[i], 1) if i < len(c) else "—" for c in cols] for i, lab in enumerate(labels)]
    return COLS(
        [RADAR(labels, series, caption="越靠外越好。实线是长期水平，虚线是按对手推算的本场预期。", size=340)],
        [TABLE(headers, rows, caption="雷达图上的分数（满分100）。“防守”和“逼抢”原本是越低越好，这里已经反过来，分数高就是好。")],
    )


def _sec_teams(d: DocView) -> Optional[Dict[str, Any]]:
    home, away = d.teams["home"], d.teams["away"]
    rows = []
    for key, info in TEAM_METRICS.items():
        hm, am = (home.get("metrics") or {}).get(key) or {}, (away.get("metrics") or {}).get(key) or {}
        if not hm and not am:
            continue
        hl, al = hm.get("long"), am.get("long")
        tone = delta_tone(key, hl, al, "team")
        better = d.hn if tone == "good" else d.an if tone == "bad" else "持平" if is_number(hl) and is_number(al) else "—"
        rows.append([
            CELL(info.label, sub=better_label(key, "team"), tip=info.meaning),
            fmt_metric(key, hl, "team"),
            fmt_metric(key, hm.get("expected"), "team"),
            fmt_metric(key, al, "team"),
            fmt_metric(key, am.get("expected"), "team"),
            better,
        ])
    blocks: List[Optional[Dict[str, Any]]] = [
        TABLE(
            ["指标", f"{d.hn} 长期水平", f"{d.hn} 本场预期", f"{d.an} 长期水平", f"{d.an} 本场预期", "长期水平占优的一方"],
            rows,
            caption="本场预期只对“创造的机会”和“放给对手的机会”两项按对手推算，其余指标沿用长期水平。“门将扑救贡献”是全队所有比赛的累计，和门将卡片里的个人值统计范围不同。每个指标的含义见术语表。",
        ),
        _team_radar_block(d),
    ]
    matrix = d.ability.get("signed_matchup_matrix") or []
    labels = {
        "home_attack_vs_away_defense": f"{d.hn}的进攻 对 {d.an}的防守",
        "away_attack_vs_home_defense": f"{d.an}的进攻 对 {d.hn}的防守",
    }
    if matrix:
        blocks.append(H("攻防对位", 3))
        blocks.append(TABLE(
            ["对位", "进攻方长期场均创造", "防守方长期场均放出", "进攻方本场预期创造", "占优的一方"],
            [
                [
                    labels.get(str(m.get("claim")), str(m.get("claim"))),
                    _n(m.get("own_strength_long")),
                    _n(m.get("opp_vulnerability_long")),
                    _n(m.get("own_strength_expected")),
                    d.name(d.side_of(m.get("edge_to"))),
                ]
                for m in matrix
            ],
            caption="单位是每场的预期进球。占优的判断规则（两行相同）：进攻方长期场均创造的机会和防守方长期场均放出的机会，两者的平均值高于基准 1.32，记为进攻方占优；否则记为防守方占优。",
        ))
    hc, ac = d.context.get("home") or {}, d.context.get("away") or {}
    if hc and ac:
        src_rows = []
        for key, info in TEAM_CONTEXT_METRICS.items():
            if is_number(hc.get(key)) or is_number(ac.get(key)):
                src_rows.append([CELL(info.label, tip=info.meaning), _n(hc.get(key), signed=True), _n(ac.get(key), signed=True)])
        src_rows.append(["统计的比赛场次", _i(hc.get("matches_with_xg")), _i(ac.get("matches_with_xg"))])
        blocks.append(H("机会从哪里来", 3))
        blocks.append(TABLE(["项目", d.hn, d.an], src_rows, caption="机会净差是创造的预期进球减去放给对手的预期进球，按近期比赛累计，正数表示占优。"))
        for side, ctx in (("home", hc), ("away", ac)):
            ch = ctx.get("five_channels") or {}
            if not ch:
                continue
            blocks.append(H(f"{d.name(side)}的射门位置（五条通道）", 4))
            blocks.append(TABLE(
                ["通道", "创造的预期进球", "射门次数", "放给对手的预期进球", "对手射门次数"],
                [
                    [
                        CHANNEL_LABELS[c],
                        _n((ch.get(c) or {}).get("npxg_for")),
                        _i((ch.get(c) or {}).get("shots_for")),
                        _n((ch.get(c) or {}).get("npxg_against")),
                        _i((ch.get(c) or {}).get("shots_against")),
                    ]
                    for c in CHANNEL_ORDER
                    if c in ch
                ],
                caption="按射门发生时的横向位置划分（不含点球，只算11人对11人）。统计的是射门地点，不是进攻发起的路线。",
            ))
        if (d.context.get("kickoff") or {}).get("confirmed_by"):
            hu, au = hc.get("upcoming") or {}, ac.get("upcoming") or {}
            hd, ad = hc.get("prev_match_drain") or {}, ac.get("prev_match_drain") or {}
            hlm, alm = hc.get("last_match") or {}, ac.get("last_match") or {}

            def _last(m: Dict[str, Any]) -> str:
                if not m.get("opponent"):
                    return "—"
                when = _parse_dt(m.get("kickoff_utc"))
                return f"对 {m.get('opponent')}（{m.get('competition')}，{when:%m-%d}）" if when else f"对 {m.get('opponent')}"

            def travel(c: Dict[str, Any]) -> str:
                km = c.get("travel_km_last_7d")
                if not is_number(km):
                    return "—"
                return "没有客场旅行" if km == 0 else f"约 {_i(km)} 公里"

            blocks.append(H("赛前的休息与旅行", 3))
            blocks.append(TABLE(
                ["项目", d.hn, d.an],
                [
                    ["上一场比赛", _last(hlm), _last(alm)],
                    ["赛前休息时间", f"{_i(hu.get('rest_hours_before_next_match'))} 小时", f"{_i(au.get('rest_hours_before_next_match'))} 小时"],
                    ["休息是否不足72小时", _yes_no(hu.get("under_72h_red_zone")), _yes_no(au.get("under_72h_red_zone"))],
                    ["比对手多休息", f"{_n(hu.get('rest_diff_vs_opponent_hours'), 1, signed=True)} 小时", f"{_n(au.get('rest_diff_vs_opponent_hours'), 1, signed=True)} 小时"],
                    ["近7天客场往返的直线距离", travel(hc), travel(ac)],
                    ["上一场对手的防守动作密度（越低越密）", _n(hd.get("prev_opp_proxy_ppda")), _n(ad.get("prev_opp_proxy_ppda"))],
                    ["上一场的对抗事件数", _i(hd.get("prev_duel_event_density")), _i(ad.get("prev_duel_event_density"))],
                    ["上一场是否踢了加时", _yes_no(hd.get("extra_time_120m")), _yes_no(ad.get("extra_time_120m"))],
                    ["上一场少一人作战的分钟", _i(hd.get("played_down_a_man_mins")), _i(ad.get("played_down_a_man_mins"))],
                    ["上一场是否低控球高消耗", _yes_no(hd.get("low_possession_exhaustion")), _yes_no(ad.get("low_possession_exhaustion"))],
                ],
                caption="休息和旅行数据是开赛前的状态。",
            ))
    return _section(
        "teams",
        ALL,
        blocks,
        intro="两支球队近期比赛的整体表现。长期水平是基准，本场预期是把两队放在一起推算的结果，没有计入主场优势。",
    )


# -------------------------------------------------------------------- line matchup


def _sec_lines(d: DocView) -> Optional[Dict[str, Any]]:
    show_actual = d.phase in ("live", "post")
    show_updated = d.phase == "post"
    headers = ["球员", "球队", "平均评分（长期）", "本场预期"]
    if show_actual:
        headers.append("半场评分（临时）" if d.phase == "live" else "本场评分")
    if show_updated:
        headers.append("赛后更新")
    headers += ["赛前负荷灯" if show_actual else "负荷灯", "伤病标签", "样本分钟", "数据可信度"]
    blocks: List[Optional[Dict[str, Any]]] = []
    for line in LINE_ORDER:
        rows = []
        for side in ("home", "away"):
            cards = [c for c in d.players[side] if c.get("line") == line]
            cards.sort(key=lambda c: -(_mv(c, "rating_avg_15m") or 0.0))
            for c in cards:
                long_r, exp_r = _mv(c, "rating_avg_15m"), _mv(c, "rating_avg_15m", "expected")
                row: List[Any] = [
                    CELL(str(c.get("player_name")), tip="", sub=""),
                    d.name(side),
                    CELL(_n(long_r), sub=rating_band(long_r)),
                    CELL(_n(exp_r), delta_tone("rating_avg_15m", exp_r, long_r, eps=1e-6)),
                ]
                if show_actual:
                    act = _mv(c, "rating_avg_15m", "actual")
                    tone = ""
                    if act is not None and exp_r is not None and abs(act - exp_r) >= DELIVERY_GAP:
                        tone = "good" if act > exp_r else "bad"
                    row.append(CELL(_n(act), tone))
                if show_updated:
                    row.append(_n(_mv(c, "rating_avg_15m", "updated_long")))
                row += [
                    _load_cell(c.get("load_light_14d"), c.get("mins_14d")),
                    _injury_cell(c),
                    CELL(_i(c.get("window_mins")), "warn" if c.get("sample_tier") != "core" else "", "小样本" if c.get("sample_tier") != "core" else ""),
                    CELL(confidence_band(c.get("confidence")), sub=_n(c.get("confidence"))),
                ]
                rows.append(row)
        if rows:
            blocks.append(H(line_label(line), 3))
            blocks.append(TABLE(headers, rows))
    intro = "把两队同一位置的球员放在一起看。每个位置内先列主队、再列客队，各自按长期评分从高到低排列。"
    if show_actual:
        intro += "本场评分和赛前预期相差达到0.35分时标绿（高于预期）或标红（低于预期）。"
    return _section("lines", PRO, blocks, intro=intro)


# ------------------------------------------------------------------ player profiles


def _axis_sub(card: Dict[str, Any], axis: Dict[str, Any]) -> str:
    key, raw = axis.get("key"), axis.get("raw")
    if key == "stability":
        cv = _mv(card, "consistency_cv")
        return f"波动率 {_n(cv, 3)}" if cv is not None else "没有波动率数据，按中性值画"
    if key == "load_health":
        code = card.get("load_light_14d")
        return load_label(code) if code in ("GREEN_OK", "AMBER_WATCH", "RED_HIGH_RISK") else "无记录，按中性值画"
    if key == "errors_proxy":
        return f"被过加丢球 {_n(raw)}" if is_number(raw) else ""
    if not is_number(raw):
        return ""
    return fmt_metric(str(key), raw)


def _player_radar(d: DocView, side: str, card: Dict[str, Any]) -> List[Dict[str, Any]]:
    key = f"{card.get('team_key')}:{card.get('player_name')}"
    overlays = (d.radars.get(key) or {}).get("overlays") or {}
    base = overlays.get("long") or {}
    axes = base.get("axes") or []
    if not axes:
        return [P("这名球员没有可画的雷达图。", muted=True)]
    labels = [str(a.get("label")) for a in axes]
    palette = {
        "long": (HOME_COLOR if side == "home" else AWAY_COLOR, False),
        "expected": (EXPECTED_COLOR, True),
        "actual": (ACTUAL_COLOR, False),
        "updated_long": (UPDATED_COLOR, True),
    }
    series = []
    headers = ["项目"]
    cols: List[List[Dict[str, Any]]] = []
    for state in ("long", "expected", "actual", "updated_long"):
        ov = overlays.get(state)
        if not ov:
            continue
        ax = ov.get("axes") or []
        color, dash = palette[state]
        series.append({"name": STATE_LABELS[state], "scores": [a.get("score_0_100") for a in ax], "color": color, "dash": dash})
        headers.append(STATE_LABELS[state])
        cols.append([
            CELL(_n(a.get("score_0_100"), 0) if is_number(a.get("score_0_100")) else "—", sub=_axis_sub(card, a))
            for a in ax
        ])
    rows = [[lab] + [c[i] if i < len(c) else CELL("—") for c in cols] for i, lab in enumerate(labels)]
    caption = "大字是雷达图上的分数（满分100），小字是原始数值。没有数据的项目画在圆心；只有“稳定性”和“负荷状态”在没有数据时按中性值画，小字里会注明。"
    if d.phase in ("live", "post"):
        caption += "本场的“推进传球”“护球”“少失误”统计范围可能比长期值窄，“射术”“扑救贡献”是单场值对多场累计，这几项不宜直接拿本场和长期比。"
    return [
        COLS(
            [RADAR(labels, series, caption="越靠外越好。")],
            [TABLE(headers, rows, caption=caption)],
        )
    ]


# Below this many minutes a per-90 figure is mostly the scaling factor (one dribble in 5 minutes reads as 18).
SHORT_APPEARANCE_MINUTES = 30


def _metric_table(d: DocView, card: Dict[str, Any]) -> Dict[str, Any]:
    metrics = card.get("metrics") or {}
    live, post = d.phase == "live", d.phase == "post"
    headers = ["指标", "长期水平", "本场预期"]
    if live:
        headers += ["本场实际（临时）", "实际比预期"]
    elif post:
        headers += ["本场实际", "实际比预期", "赛后更新", "更新比长期"]
    else:
        headers += ["预期比长期"]
    headers.append("备注")
    order = [k for k in PLAYER_METRICS if k in metrics] + [k for k in metrics if k not in PLAYER_METRICS]
    rows = []
    for key in order:
        mv = metrics.get(key) or {}
        info = metric_info(key)
        lv, ev, av, uv = mv.get("long"), mv.get("expected"), mv.get("actual"), mv.get("updated_long")
        if all(v is None for v in (lv, ev, av, uv)):
            continue
        if key == "gk_goals_prevented" and card.get("line") != "GK":
            # The source row carries 0 for outfield players; the metric only exists for keepers.
            rows.append([CELL(info.label, sub=better_label(key), tip=info.meaning)] + ["—"] * (len(headers) - 2) + [CELL("只适用于门将", "muted")])
            continue
        row: List[Any] = [
            CELL(info.label, sub=better_label(key), tip=info.meaning),
            fmt_metric(key, lv),
            fmt_metric(key, ev),
        ]
        notes: List[str] = []
        if mv.get("quality") == "missing" and lv is None:
            notes.append(MISSING_REASON_LABELS.get(str(mv.get("missing_reason")), "没有长期数据"))
        if live or post:
            row += [fmt_metric(key, av), _delta_cell(key, av, ev)]
            mins = mv.get("match_minutes")
            if av is None:
                wired = key in (LIVE_ACTUAL_KEYS if live else POST_ACTUAL_KEYS)
                if key in MULTI_MATCH_ONLY_KEYS:
                    notes.append("要多场比赛才能算，单场没有数值")
                elif not wired:
                    notes.append("这项的本场数据还没有接入报告")
                else:
                    notes.append("数据商没有给出这一项（可能是零，也可能是没有统计）")
            elif info.kind == "sum":
                notes.append("长期值是多场累计，本场是单场" + ("；赛后更新是两者相加" if post else ""))
            elif info.actual_caveat:
                notes.append("本场数值的统计口径可能和长期值不同")
            if post and av is not None and info.kind == "per90" and is_number(mins) and mins < SHORT_APPEARANCE_MINUTES:
                notes.append(f"只出场 {_i(mins)} 分钟，折算到90分钟的数值没有参考意义")
            if post and key == "rating_avg_15m" and av is not None and is_number(mins) and mins < 45:
                notes.append("出场不足45分钟，不计入平均评分，长期评分不变")
        if post:
            row += [fmt_metric(key, uv), _delta_cell(key, uv, lv)]
        if not (live or post):
            row.append(_delta_cell(key, ev, lv))
        row.append(CELL("；".join(notes), "warn" if notes else "muted") if notes else CELL(""))
        rows.append(row)
    caption = "每90分钟类指标已经折算成踢满一场的量。"
    if live:
        caption += "本场实际是半场数值乘以2。"
    if post:
        caption += "本场实际按实际出场分钟折算。"
    caption += "指标含义见术语表。"
    return TABLE(headers, rows, caption=caption, wide=post)


def _player_block(d: DocView, side: str, index: int, card: Dict[str, Any]) -> Dict[str, Any]:
    name = str(card.get("player_name"))
    key = f"{card.get('team_key')}:{name}"
    long_r = _mv(card, "rating_avg_15m")
    notes = (d.doc.get("player_notes") or {}).get(key) or {}
    pre = "赛前" if d.phase in ("live", "post") else ""
    code = str(card.get("load_light_14d"))
    chips = [
        (f"平均评分 {_n(long_r)}（{rating_band(long_r)}）" if long_r is not None else "没有可信的长期评分", "" if long_r is not None else "warn"),
        (f"{TIER_LABELS.get(str(card.get('sample_tier')), '小样本')} {_i(card.get('window_mins'))} 分钟", "" if card.get("sample_tier") == "core" else "warn"),
        (f"数据可信度 {confidence_band(card.get('confidence'))}（{_n(card.get('confidence'))}）", ""),
        (f"{pre}负荷 {load_label(code)}" + (f"（近14天 {_i(card.get('mins_14d'))} 分钟）" if code != "UNKNOWN" else ""), LOAD_TONES.get(code, "muted")),
        (f"伤病标签：{injury_label(card.get('current_tm_injury'))}" if has_injury(card.get("current_tm_injury")) else "没有伤病标签", "danger" if has_injury(card.get("current_tm_injury")) else "muted"),
    ]
    blocks: List[Optional[Dict[str, Any]]] = [
        CHIPS(chips),
        {"t": "notes3", "notes": [(aud, AUDIENCE_LABELS[aud], str(notes.get(aud) or "")) for aud in AUDIENCES if notes.get(aud)]},
    ]
    blocks += _player_radar(d, side, card)
    # Card notes keep a machine marker for the live state; readers only need the sentence.
    adjust = [str(n).replace("（provisional）", "") for n in card.get("notes") or []]
    blocks.append(AUD(PRO, [
        H("全部指标", 4),
        _metric_table(d, card),
        P("本场预期的调整依据：" + "；".join(adjust) + "。", muted=True) if adjust else None,
    ]))
    summary = f"{name} · {line_label(card.get('line'))} · {d.name(side)}"
    return DETAILS(summary, blocks, anchor=f"player-{side}-{index}")


def _sec_players(d: DocView) -> Optional[Dict[str, Any]]:
    blocks: List[Optional[Dict[str, Any]]] = []
    total = len(d.everyone())
    for side in ("home", "away"):
        cards = d.players[side]
        if not cards:
            continue
        blocks.append(H(f"{d.name(side)}（{len(cards)} 人）", 3, anchor=f"players-{side}"))
        blocks.append(LINKS([(f"{c.get('player_name')}（{line_label(c.get('line'))}）", f"#player-{side}-{i}") for i, c in enumerate(cards)]))
        for i, c in enumerate(cards):
            blocks.append(_player_block(d, side, i, c))
    scope = {
        "pre": "两队近期出场至少270分钟的全部球员（不是预测首发）",
        "live": "两队本场的全部首发球员",
        "post": "两队本场全部出场球员（首发和替补）",
    }.get(d.phase, "报告所列球员")
    intro = (
        f"共 {total} 人：{scope}。每张卡片依次是：基本状态、写给三类读者的一句话、雷达图、全部指标。"
        "点球员姓名一行可以收起或展开卡片。"
    )
    return _section("players", ALL, blocks, intro=intro)


# ------------------------------------------------------------------ watch + board


_WATCH_COLUMNS = [
    "rating_avg_15m",
    "gs_weighted_xg_p90",
    "gs_weighted_xa_p90",
    "chances_created_p90",
    "progression_passes_p90",
    "pass_acc_pct",
    "dribbles_succ_p90",
    "possession_lost_p90",
    "dribbled_past_p90",
    "def_actions_p90",
    "aerials_won_p90",
    "fouls_drawn_p90",
    "finishing_xgot_minus_xg",
    "on_off_npxg_diff_p90",
    "gk_goals_prevented",
    "consistency_cv",
    "cards_p90",
]


def _sec_watch(d: DocView) -> Optional[Dict[str, Any]]:
    blocks: List[Optional[Dict[str, Any]]] = []
    for side in ("home", "away"):
        rows_src = d.watch.get(side) or []
        if not rows_src:
            continue
        blocks.append(H(f"{d.name(side)}（{len(rows_src)} 人）", 3))
        rows = []
        for c in rows_src:
            too_short = (c.get("window_mins") or 0) < 90
            rows.append(
                [c.get("player_name"), line_label(c.get("line")), _i(c.get("window_mins")), _injury_cell(c), _n(c.get("availability_squad_pct"), 1) + "%" if is_number(c.get("availability_squad_pct")) else "—"]
                + [
                    "—" if too_short and PLAYER_METRICS[k].kind == "per90" else fmt_metric(k, _mv(c, k))
                    for k in _WATCH_COLUMNS
                ]
            )
        blocks.append(TABLE(
            ["球员", "位置", "样本分钟", "伤病标签", "大名单出勤率"] + [PLAYER_METRICS[k].label for k in _WATCH_COLUMNS],
            rows,
            caption="只列长期水平。出场不足90分钟的球员不显示“每90分钟”类的数字（折算出来没有意义），算不出来的指标同样显示为“—”。",
            wide=True,
        ))
    if not blocks:
        return None
    return _section(
        "watch",
        PRO,
        blocks,
        intro="近期出场不足270分钟的球员。数据只能当线索，所以这里只列表格、不画雷达图，也不给强项短板的判断。",
    )


def _sec_board(d: DocView) -> Optional[Dict[str, Any]]:
    rows_src = [r for r in d.board if is_number(r.get("delta"))]
    if not rows_src:
        return None
    rows = []
    for r in sorted(rows_src, key=lambda r: -r["delta"]):
        side = d.side_of(r.get("team_key"))
        rows.append([
            r.get("player_name"),
            d.name(side),
            line_label(r.get("line")),
            _n(r.get("long")),
            _n(r.get("expected")),
            _n(r.get("actual")),
            _n(r.get("updated_long")),
            CELL(_n(r["delta"], signed=True), "good" if r["delta"] > 0 else "bad"),
        ])
    return _section(
        "board",
        ALL,
        [TABLE(["球员", "球队", "位置", "赛前长期评分", "赛前预期", "本场评分", "赛后更新的长期评分", "变动"], rows)],
        intro=f"本场之后长期评分变动达到0.01的全部 {len(rows)} 名球员，按变动从上调最多到下调最多排列。变动是把本场评分按出场分钟并入长期评分的结果，幅度天然很小。",
    )


# ------------------------------------------------------------ insights/crosscheck


def _sec_insights(d: DocView) -> Optional[Dict[str, Any]]:
    insights = d.doc.get("insights") or []
    if not insights:
        return None
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for it in insights:
        by_kind.setdefault(str(it.get("kind")), []).append(it)
    kinds = [k for k in INSIGHT_KIND_ORDER if k in by_kind] + [k for k in by_kind if k not in INSIGHT_KIND_ORDER]
    blocks: List[Optional[Dict[str, Any]]] = []
    for kind in kinds:
        items = by_kind[kind]
        aud = list(INSIGHT_KIND_AUDIENCES.get(kind, PRO))
        rows = [[str(it.get("text") or ""), evidence_text(it.get("evidence"))] for it in items]
        blocks.append(AUD(aud, [
            H(f"{INSIGHT_KIND_LABELS.get(kind, kind)}（{len(items)} 条）", 3),
            CHIPS([(f"主要读者：{'、'.join(AUDIENCE_LABELS[a] for a in aud)}", "muted")]),
            TABLE(["洞察", "数据依据"], rows),
        ]))
    return _section(
        "insights",
        ALL,
        blocks,
        intro=f"按规则从数据里自动找出的全部 {len(insights)} 条洞察，按主题分组，每条都附数据依据。前面三个读者视角引用的是同一批数据。",
    )


def _sec_crosscheck(d: DocView) -> Optional[Dict[str, Any]]:
    rows_src = d.cross.get("rows") or []
    if not rows_src:
        return None
    rows = []
    for r in rows_src:
        status = str(r.get("status"))
        rows.append([
            str(r.get("claim") or ""),
            evidence_text(r.get("home_evidence")),
            evidence_text(r.get("away_evidence")),
            CELL(CROSSCHECK_STATUS_LABELS.get(status, status), CROSSCHECK_STATUS_TONES.get(status, "")),
            str(r.get("note") or ""),
        ])
    summ = d.cross.get("summary") or {}
    lead = (
        f"共 {_i(summ.get('total'))} 条判断：互相印证 {_i(summ.get('consistent'))} 条，证据偏弱 {_i(summ.get('weak'))} 条，互相矛盾 {_i(summ.get('conflict'))} 条。"
        if is_number(summ.get("total"))
        else ""
    )
    return _section(
        "crosscheck",
        PRO,
        [P(lead) if lead else None, TABLE(["判断", "一侧的证据", "另一侧的证据", "结论", "判断规则"], rows)],
        intro="每个关于一支球队的判断，都要在对手的数据里找到对应的证据才算成立。证据偏弱或互相矛盾的判断会让报告停在“待人工复核”。",
    )


def _sec_veto(d: DocView) -> Optional[Dict[str, Any]]:
    if not d.veto:
        return None
    rows = []
    for v in d.veto:
        status = str(v.get("status"))
        reviewer = str(v.get("reviewer") or "")
        if reviewer == "offline_acceptance_bot":
            reviewer = "离线验收脚本（不是真人）"
        rows.append([
            _i(v.get("id")),
            str(v.get("item") or ""),
            CELL(VETO_STATUS_LABELS.get(status, status), VETO_STATUS_TONES.get(status, "")),
            reviewer or "—",
            str(v.get("notes") or "") or "—",
            fmt_utc(v.get("timestamp_utc")) or "—",
        ])
    return _section(
        "veto",
        PRO,
        [TABLE(["序号", "需要人工核查的事项", "状态", "核查人", "备注", "核查时间"], rows)],
        intro="这些因素数据看不到，也不进入任何模型，必须由人在线下核查。只要有一项没核查，报告就不算放行；任何一项被否决，报告作废。",
    )


# ----------------------------------------------------------------------- appendix


def _appendix_pre(d: DocView) -> List[Optional[Dict[str, Any]]]:
    sim = d.appendix.get("matchup_sim_summary") or {}
    probs = sim.get("probs_1x2_pct") or {}
    if not all(is_number(probs.get(k)) for k in ("home_win", "draw", "away_win")):
        return []
    blocks: List[Optional[Dict[str, Any]]] = [
        H("比分概率参考", 3),
        P("这是按两队长期数据做的模型推算，只作参考，不能压过前面对球队和球员的判断。"),
        TABLE(
            ["项目", "数值"],
            [
                [f"{d.hn}获胜", f"{_n(probs['home_win'], 1)}%"],
                ["平局", f"{_n(probs['draw'], 1)}%"],
                [f"{d.an}获胜", f"{_n(probs['away_win'], 1)}%"],
                [f"模型预计{d.hn}进球数", _n(sim.get("expected_goals_home"))],
                [f"模型预计{d.an}进球数", _n(sim.get("expected_goals_away"))],
            ],
        ),
    ]
    tops = [t for t in sim.get("top_scorelines") or [] if is_number(t.get("prob_pct"))]
    if tops:
        blocks.append(TABLE(
            ["比分（主队在前）", "概率"],
            [[str(t.get("score")), f"{_n(t['prob_pct'], 2)}%"] for t in tops],
            caption="模型认为最可能的比分，按概率从高到低排列。",
        ))
    return blocks


def _appendix_live(d: DocView) -> List[Optional[Dict[str, Any]]]:
    sh = d.live.get("second_half_models") or {}
    models = sh.get("models") or []
    if not models:
        return []
    order = list(SECOND_HALF_MODEL_LABELS)
    models = sorted(models, key=lambda m: order.index(m.get("id")) if m.get("id") in order else len(order))
    blocks: List[Optional[Dict[str, Any]]] = [
        H("下半场推演", 3),
        P("推演是在半场比分的基础上估计终场结果，只作参考，不能压过前面对球队和球员的判断。"),
        TABLE(
            ["推演", f"预计{d.hn}终场进球", f"预计{d.an}终场进球", f"{d.hn}获胜", "平局", f"{d.an}获胜"],
            [
                [
                    SECOND_HALF_MODEL_LABELS.get(str(m.get("id")), "其他情景"),
                    _n(m.get("expected_ft_home")),
                    _n(m.get("expected_ft_away")),
                    f"{_n((m.get('probs_1x2_pct') or {}).get('home_win'), 1)}%",
                    f"{_n((m.get('probs_1x2_pct') or {}).get('draw'), 1)}%",
                    f"{_n((m.get('probs_1x2_pct') or {}).get('away_win'), 1)}%",
                ]
                for m in models
            ],
        ),
    ]
    main = next((m for m in models if m.get("id") == "model_b_bayesian_live_posterior"), models[0])
    tops = [t for t in main.get("top_scorelines") or [] if is_number(t.get("prob_pct"))]
    if tops:
        blocks.append(TABLE(
            ["终场比分（主队在前）", "概率"],
            [[str(t.get("score")), f"{_n(t['prob_pct'], 2)}%"] for t in tops],
            caption="主推演认为最可能的终场比分。",
        ))
    segs = sh.get("segments") or []
    if segs:
        blocks.append(TABLE(
            ["时段（分钟）", f"{d.hn}预计进球", f"{d.an}预计进球", f"{d.hn}在该时段进球的概率", f"{d.an}在该时段进球的概率", f"时段结束时{d.hn}领先", "时段结束时平局", f"时段结束时{d.an}领先"],
            [
                [
                    s.get("segment"),
                    _n(s.get("exp_goals_home"), 3),
                    _n(s.get("exp_goals_away"), 3),
                    f"{_n(s.get('p_home_scores_in_seg_pct'), 1)}%",
                    f"{_n(s.get('p_away_scores_in_seg_pct'), 1)}%",
                    f"{_n(s.get('p_home_leading_at_end_pct'), 1)}%",
                    f"{_n(s.get('p_level_at_end_pct'), 1)}%",
                    f"{_n(s.get('p_away_leading_at_end_pct'), 1)}%",
                ]
                for s in segs
            ],
            caption=f"下半场分时段的模拟结果（模拟 {_i(sh.get('n_simulations'))} 次）。" if is_number(sh.get("n_simulations")) else "下半场分时段的模拟结果。",
            wide=True,
        ))
    scripts = sh.get("conditional_scripts_pct") or {}
    script_rows = [[SECOND_HALF_SCRIPT_LABELS.get(k, "其他条件概率"), f"{_n(v, 1)}%"] for k, v in scripts.items() if is_number(v)]
    if script_rows:
        blocks.append(TABLE(["条件", "概率"], script_rows))
    return blocks


def _appendix_post(d: DocView) -> List[Optional[Dict[str, Any]]]:
    audit = d.appendix.get("audit_summary") or {}
    if not audit:
        return []
    blocks: List[Optional[Dict[str, Any]]] = [H("模型与数据复盘", 3)]
    rules = audit.get("scoring_rules_excerpt") or {}
    names = {
        "pre_match_model_2_dual_engine": "赛前模型",
        "ht_model_b_bayesian_posterior": "半场推演",
    }
    rows = []
    for key, block in rules.items():
        if not isinstance(block, dict):
            continue
        exact = next((v for k, v in block.items() if k.startswith("exact_score_") and isinstance(v, dict)), {})
        rows.append([
            names.get(key, "其他模型"),
            f"{_n(block.get('p_actual_outcome_pct'), 1)}%",
            _n(block.get("brier_score"), 4),
            _n(block.get("log_loss"), 4),
            _n(block.get("rps"), 4),
            f"第 {_i(exact.get('rank'))} 位，{_n(exact.get('prob_pct'), 2)}%" if is_number(exact.get("rank")) else "—",
        ])
    if rows:
        blocks.append(TABLE(
            ["模型", "给实际赛果的概率", "布莱尔分数", "对数损失", "排序概率分数", "实际比分在模型里的排名和概率"],
            rows,
            caption="布莱尔分数、对数损失、排序概率分数都是越低越准。单场比赛不足以评价模型，需要多场累计。",
        ))
    drift = audit.get("opta_live_vs_post_xg_drift") or {}
    revisions = drift.get("shot_level_revisions") or []
    if revisions:
        blocks.append(TABLE(
            ["分钟", "球员", "半场时的预期进球", "赛后修正后的预期进球", "修正幅度"],
            [
                [r.get("minute"), r.get("player"), _n(r.get("live_ht_xg"), 3), _n(r.get("post_audit_xg"), 3), _n(r.get("delta"), 3, signed=True)]
                for r in revisions
            ],
            caption="上半场每脚射门的预期进球，在半场时和赛后被数据商修正后的差别（修正幅度不到0.005的没有列出）。这是赛中数据只能当临时参考的直接证据。",
        ))
    key_players = audit.get("key_players_ht_vs_ft") or []
    if key_players:
        blocks.append(TABLE(
            ["球员", "球队", "角色", "出场分钟", "半场评分", "全场评分", "进球", "全场预期进球", "全场预期助攻"],
            [
                [
                    r.get("player_name"),
                    d.team_label(r.get("team")),
                    {"Starter": "首发", "Sub": "替补"}.get(str(r.get("role")), str(r.get("role") or "—")),
                    _i(r.get("minutes_played")),
                    _n(r.get("ht_rating")),
                    _n(r.get("ft_rating")),
                    _i(r.get("goals")),
                    _n(r.get("xg_ft")) if r.get("xg_ft") else "—",
                    _n(r.get("xa_ft")) if r.get("xa_ft") else "—",
                ]
                for r in key_players
            ],
            caption="关键球员半场和全场的对比。预期进球、预期助攻显示“—”，表示数据商没有给出这一项（可能是零，也可能是没有统计）。",
        ))
    return blocks


def _sec_appendix(d: DocView) -> Optional[Dict[str, Any]]:
    blocks: List[Optional[Dict[str, Any]]] = []
    if d.phase == "pre":
        blocks += _appendix_pre(d)
    elif d.phase == "live":
        blocks += _appendix_live(d)
    else:
        blocks += [AUD(PRO, _appendix_post(d))] if _appendix_post(d) else []

    prov = (d.doc.get("sections") or {}).get("1_provenance") or {}
    hp, ap = prov.get("home") or {}, prov.get("away") or {}
    source_rows = [
        ["长期数据文件", str(hp.get("report") or "—"), str(ap.get("report") or "—")],
        ["有完整机会数据的比赛场次", _i(hp.get("matches_with_xg")), _i(ap.get("matches_with_xg"))],
        ["用中位数补数据的杯赛场次", _i(hp.get("imputed_cup_matches")), _i(ap.get("imputed_cup_matches"))],
        ["长期数据截至", fmt_utc(hp.get("engine2_as_of_utc")) or "—", fmt_utc(ap.get("engine2_as_of_utc")) or "—"],
    ]
    extra: List[Tuple[str, Any]] = [("核心样本的门槛", f"近期出场至少 {_i(prov.get('core_minutes_threshold'))} 分钟" if is_number(prov.get("core_minutes_threshold")) else None)]
    if d.phase == "live":
        extra.append(("赛中数据快照文件", d.appendix.get("snapshot_path")))
    if d.phase == "post":
        extra.append(("终场数据文件", d.appendix.get("ft_snapshot_path")))
        extra.append(("模型复盘文件", (d.appendix.get("audit_summary") or {}).get("source")))
    if (d.appendix.get("matchup_sim_summary") or {}).get("source"):
        extra.append(("概率模型文件", d.appendix["matchup_sim_summary"]["source"]))
    if d.doc.get("json_path"):
        extra.append(("本报告的结构化数据文件", d.doc.get("json_path")))
    limits = [
        "本场预期是按体能、伤病、对手强弱做的经验调整，不是按预测首发校准的模型，也没有计入主场优势。",
        "雷达图的分数按固定上下限换算，不是联赛排名百分位，也没有按具体位置（如中卫、边卫）细分。",
        "门将沿用场上球员的刻度，“防守动作”和“少失误”两项对门将参考意义有限。",
        "雷达图里“稳定性”在没有波动率数据时、“负荷状态”在近14天无出场记录时，按中性值绘制，并在表格里注明。",
        "伤病标签来自公开转会网站，可能滞后；是否能出场必须由队医和官方名单确认。",
    ]
    if d.phase in ("live", "post"):
        limits.append("本场的“推进传球”只统计传入进攻三区的传球，“丢失球权”只统计被抢断，都比长期值的统计范围窄，不宜直接相减。")
        limits.append("“射术”和“扑救贡献”的长期值是近期多场累计，本场值是单场，量级不同。")
    if d.phase == "live":
        limits.append("赛中数据是半场快照，半场数值乘以2折算成每90分钟；赛后可能被数据商修正。")
    if d.phase == "post":
        limits.append("赛后更新是把本场数据按出场分钟并入长期值的简单加权，不是统计意义上的后验估计；重新同步全量数据后应以重新计算的结果为准。")
    blocks.append(AUD(PRO, [
        H("数据来源", 3),
        TABLE(["项目", d.hn, d.an], source_rows),
        KV(extra),
        P("报告里的每一个数字都来自上面这些文件，没有手工填写的数字。其中有几类是推算值，不是实测值：本场预期、赛后更新、标着“估算”或“推算”的项目，以及按半场数据乘以2折算的数值。推算规则写在“术语表与阅读规则”里，规则里用到的常数（如基准 1.32、雷达图的上下限）是程序里设定的。", muted=True),
        H("方法的边界", 3),
        LIST(limits),
    ]))
    return _section("appendix", ALL, blocks, intro="概率推演、数据来源和方法边界。附录里的概率只作参考。")


# ----------------------------------------------------------------------- glossary


def _sec_glossary(d: DocView) -> Optional[Dict[str, Any]]:
    def _metric_rows(table: Dict[str, Any], scope: str) -> List[List[Any]]:
        return [
            [info.label, info.meaning, better_label(key, scope) or "—", info.actual_caveat or "—", CELL(key, raw=True)]
            for key, info in table.items()
        ]

    return _section(
        "glossary",
        ALL,
        [
            H("常用术语", 3),
            TABLE(["术语", "解释"], [[t, m] for t, m in TERMS]),
            H("阅读规则", 3),
            P("报告里所有“把数字说成文字”的地方都按下面的固定规则，没有主观判断。"),
            TABLE(["规则", "内容"], [[t, m] for t, m in READING_RULES]),
            H("球员指标", 3),
            TABLE(["指标", "含义", "方向", "本场数值的注意事项", "数据字段"], _metric_rows(PLAYER_METRICS, "player"), wide=True),
            H("球队指标", 3),
            TABLE(
                ["指标", "含义", "方向", "本场数值的注意事项", "数据字段"],
                _metric_rows(TEAM_METRICS, "team") + _metric_rows(TEAM_CONTEXT_METRICS, "team"),
                wide=True,
            ),
            H("样本类型", 3),
            TABLE(["类型", "含义"], [[TIER_LABELS[k], TIER_MEANINGS[k]] for k in ("core", "small_sample")]),
        ],
        intro="术语的白话解释，以及报告里每个指标的含义。“数据字段”一列是结构化数据文件里对应的字段名，方便核对。",
    )


# -------------------------------------------------------------------------- entry


def build_report_view(doc: Dict[str, Any]) -> Dict[str, Any]:
    d = DocView(doc)
    status = _status(d)
    blocked = status["code"] == "FAIL"
    sections = [
        _sec_guide(d),
        _sec_lens(d, "fan", blocked),
        _sec_lens(d, "coach", blocked),
        _sec_lens(d, "director", blocked),
        _sec_match(d),
        _sec_teams(d),
        _sec_lines(d),
        _sec_players(d),
        _sec_watch(d),
        _sec_board(d),
        _sec_insights(d),
        _sec_crosscheck(d),
        _sec_veto(d),
        _sec_appendix(d),
        _sec_glossary(d),
    ]
    return {"hero": _hero(d), "status": status, "sections": [s for s in sections if s]}
