"""Three readers, one report: fan, coach, sporting director.

Builds the audience layer of a detailed report from the assembled document:
findings per reader (each carrying numeric evidence and a source path — the
same contract as insights) and one note per reader for every player.

Nothing here adds data. Each sentence restates numbers already present in the
document, and a number that is missing drops its sentence instead of being
filled in.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.core.glossary import (
    CARD_LABELS,
    CHANNEL_LABELS,
    CHANNEL_ORDER,
    GOAL_DESCRIPTION_LABELS,
    LINE_ORDER,
    RADAR_STRENGTH_MIN,
    RADAR_WEAKNESS_MAX,
    SHOT_OUTCOME_LABELS,
    SHOT_SITUATION_LABELS,
    TIER_LABELS,
    UNAVAILABLE_TYPE_LABELS,
    confidence_band,
    fmt_num,
    has_injury,
    injury_label,
    is_number,
    line_label,
    load_label,
    rating_band,
    return_label,
    team_display,
)

AUDIENCES = ("fan", "coach", "director")
AUDIENCE_LABELS = {"fan": "球迷", "coach": "教练", "director": "体育总监"}
AUDIENCE_QUESTIONS = {
    "fan": "这场比赛怎么看、该看谁、结果意味着什么？",
    "coach": "对手哪里强、哪里能打、我的人能不能用？",
    "director": "哪些球员是可靠资产、风险在哪、这些数据能信到什么程度？",
}

# Thresholds shared with src/core/insights.py and stated to the reader in
# glossary.READING_RULES. Change them in both places together.
FAVOURITE_GAP = 0.3
DELIVERY_GAP = 0.35
VOLATILITY_CV = 0.12
CORE_ASSET_RATING = 7.0
SYSTEM_VALUE_ON_OFF = 0.4
SYSTEM_VALUE_MAX_XG = 0.25
FINISHING_LOW = -0.15
GK_PREVENTED_BAND = 0.8
TEAM_ATTACK_STRONG = 1.45
TEAM_ATTACK_WEAK = 1.15
TEAM_DEFENCE_LOOSE = 1.55
TEAM_DEFENCE_TIGHT = 1.15
TEAM_FINISHING_BAND = 1.0
TILT_HIGH = 0.55
TILT_LOW = 0.45

# (strength, weakness) wording per radar axis: plain restatements of the metric.
AXIS_PHRASES: Dict[str, Tuple[str, str]] = {
    "aerials_won_p90": ("争顶赢得多", "争顶赢得少"),
    "def_actions_p90": ("抢断拦截活跃", "抢断拦截少"),
    "dribbled_past_p90": ("一对一很少被过", "一对一容易被过"),
    "progression_passes_p90": ("向前推进的传球多", "向前推进的传球少"),
    "errors_proxy": ("被过和丢球都少", "被过和丢球合计偏多"),
    "chances_created_p90": ("创造机会多", "创造机会少"),
    "possession_lost_p90": ("护球稳，很少丢球权", "容易丢球权"),
    "stability": ("发挥稳定", "发挥起伏大"),
    "gs_weighted_xg_p90": ("能拿到高质量的射门机会", "个人射门机会少"),
    "finishing_xgot_minus_xg": ("射门质量好于机会质量", "射门转化偏低"),
    "dribbles_succ_p90": ("持球过人多", "很少持球过人"),
    "fouls_drawn_p90": ("善于造犯规", "很少造犯规"),
    "gk_goals_prevented": ("扑救贡献为正", "扑救贡献为负"),
}
# Axes that describe context rather than a skill, so they are never called a strength or weakness.
_PROFILE_SKIP = {"rating_avg_15m", "load_health", "stability"}
# Goalkeepers share the outfield scale on these two axes, where every keeper lands at an extreme.
_PROFILE_SKIP_BY_LINE = {"GK": {"def_actions_p90", "errors_proxy"}}


def _f(v: Any, digits: int = 2, signed: bool = False) -> str:
    return fmt_num(v, digits, signed)


def _num(v: Any) -> Optional[float]:
    return float(v) if is_number(v) else None


def _mv(card: Dict[str, Any], key: str, state: str = "long") -> Optional[float]:
    return _num(((card.get("metrics") or {}).get(key) or {}).get(state))


def _rating(card: Dict[str, Any], state: str = "long") -> Optional[float]:
    return _mv(card, "rating_avg_15m", state)


def _injured(card: Dict[str, Any]) -> bool:
    return bool(card.get("is_muscle_injury")) or has_injury(card.get("current_tm_injury"))


def _ev(source: str, **nums: Any) -> Optional[Dict[str, Any]]:
    """Evidence block; ``None`` when no number backs the statement, so the statement is dropped."""
    ev: Dict[str, Any] = {k: v for k, v in nums.items() if is_number(v)}
    if not ev:
        return None
    ev["source"] = source
    return ev


def _item(
    item_id: str,
    title: str,
    text: str,
    evidence: Optional[Dict[str, Any]],
    bullets: Optional[List[str]] = None,
    see: str = "",
) -> Optional[Dict[str, Any]]:
    bullets = [b for b in (bullets or []) if b]
    if evidence is None or not (text or bullets):
        return None
    return {"id": item_id, "title": title, "text": text, "bullets": bullets, "evidence": evidence, "see": see}


class _Doc:
    """Read-only view over the assembled document with reader-facing names."""

    def __init__(self, doc: Dict[str, Any]) -> None:
        self.doc = doc
        self.phase = str(doc.get("phase") or "")
        teams = doc.get("teams") or {}
        self.teams = {"home": teams.get("home") or {}, "away": teams.get("away") or {}}
        self.hn = team_display(self.teams["home"], "主队")
        self.an = team_display(self.teams["away"], "客队")
        players = doc.get("players") or {}
        self.players = {s: list(players.get(s) or []) for s in ("home", "away")}
        self.radars = ((doc.get("radars") or {}).get("players")) or {}
        sec = doc.get("sections") or {}
        self.ability = sec.get("2_ability_gap") or {}
        self.context = sec.get("1b_team_context") or {}
        self.live = sec.get("2c_live_state") or {}
        self.story = sec.get("2b_match_story") or {}
        self.watch = sec.get("3b_small_sample_watch") or {}
        self.board = sec.get("5b_updated_long_board") or []
        self.appendix = doc.get("appendix") or {}
        self.veto = ((doc.get("manual_veto") or {}).get("checklist")) or []
        self.cross = doc.get("crosscheck") or {}

    def name(self, side: str) -> str:
        return self.hn if side == "home" else self.an

    def everyone(self) -> List[Tuple[str, Dict[str, Any]]]:
        return [(s, c) for s in ("home", "away") for c in self.players[s]]

    def side_of(self, team_key: Any) -> str:
        return "home" if team_key == self.teams["home"].get("team_key") else "away"

    def tm(self, side: str, key: str, state: str = "long") -> Optional[float]:
        return _num(((self.teams[side].get("metrics") or {}).get(key) or {}).get(state))

    def live_team(self, side: str, key: str) -> Optional[float]:
        return _num(((self.live.get("teams") or {}).get(side) or {}).get(key))

    def stat(self, key: str) -> Tuple[Any, Any]:
        for grp in self.story.get("team_stats") or []:
            for row in grp.get("rows") or []:
                if row.get("key") == key:
                    return row.get("home"), row.get("away")
        return None, None

    def who(self, side: str, card: Dict[str, Any]) -> str:
        return f"{card.get('player_name')}（{self.name(side)}，{line_label(card.get('line'))}）"

    def team_label(self, provider_name: Any) -> str:
        """Map a data-provider team string ("Milan") to the reader-facing name; unknown strings pass through."""
        raw = str(provider_name or "").strip()
        low = raw.lower()
        if not low:
            return ""
        for side in ("home", "away"):
            name = str(self.teams[side].get("team_name") or "").lower()
            if name and (low == name or low in name or name in low):
                return self.name(side)
        return raw


def _leading_number(v: Any) -> Optional[float]:
    """'557 (89%)' -> 557.0; plain numbers pass through; anything else is unknown."""
    if is_number(v):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.split()[0])
        except (ValueError, IndexError):
            return None
    return None


def radar_profile(radars: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    """Strengths (>=70) and weaknesses (<=30) on the long-term radar, plus the relative best/lowest axis."""
    key = f"{card.get('team_key')}:{card.get('player_name')}"
    axes = ((((radars.get(key) or {}).get("overlays") or {}).get("long") or {}).get("axes")) or []
    skip = set(_PROFILE_SKIP) | _PROFILE_SKIP_BY_LINE.get(str(card.get("line")), set())
    usable: List[Tuple[str, str, float]] = []
    for a in axes:
        k = a.get("key")
        if k in skip or not is_number(a.get("score_0_100")):
            continue
        # The stability axis falls back to a neutral value when no volatility exists: not a measurement.
        if k == "stability" and _mv(card, "consistency_cv") is None:
            continue
        # Judge on the whole-number score the reader sees (69.7 is printed as 70 and counts as 70).
        usable.append((str(a.get("label")), str(k), float(round(float(a["score_0_100"])))))
    return {
        "strengths": sorted((x for x in usable if x[2] >= RADAR_STRENGTH_MIN), key=lambda x: -x[2]),
        "weaknesses": sorted((x for x in usable if x[2] <= RADAR_WEAKNESS_MAX), key=lambda x: x[2]),
        "best": max(usable, key=lambda x: x[2]) if usable else None,
        "low": min(usable, key=lambda x: x[2]) if usable else None,
    }


def _gaps(d: _Doc) -> List[Dict[str, Any]]:
    """Match rating against the pre-match expectation, biggest shortfall first."""
    rows = []
    for side, card in d.everyone():
        a, e = _rating(card, "actual"), _rating(card, "expected")
        if a is None or e is None:
            continue
        rows.append({"side": side, "card": card, "actual": a, "expected": e, "delta": a - e})
    rows.sort(key=lambda r: r["delta"])
    return rows


def _gap_line(d: _Doc, r: Dict[str, Any]) -> str:
    word = "高" if r["delta"] > 0 else "低"
    label = "半场评分" if d.phase == "live" else "本场评分"
    return (
        f"{d.who(r['side'], r['card'])}：{label} {_f(r['actual'])}，赛前预期 {_f(r['expected'])}，"
        f"{word} {_f(abs(r['delta']))}。"
    )


def _favourite(d: _Doc) -> Tuple[str, Optional[float]]:
    h, a = _num(d.ability.get("home_attack_expected")), _num(d.ability.get("away_attack_expected"))
    if h is None or a is None:
        return "", None
    diff = h - a
    if diff >= FAVOURITE_GAP:
        return "home", diff
    if diff <= -FAVOURITE_GAP:
        return "away", diff
    return "even", diff


def _unavailable_lines(d: _Doc, block: Dict[str, Any]) -> List[str]:
    lines = []
    for side in ("home", "away"):
        for row in (block or {}).get(side) or []:
            if not row.get("name"):
                continue
            kind = UNAVAILABLE_TYPE_LABELS.get(str(row.get("type")), "缺阵")
            when = return_label(row.get("return")) if row.get("return") else ""
            back = "" if not when else (f"，{when}" if when == "已恢复训练" else f"，预计回归：{when}")
            lines.append(f"{row.get('name')}（{d.name(side)}）：{kind}{back}。")
    return lines


def _release_item(d: _Doc, item_id: str) -> Optional[Dict[str, Any]]:
    total = len(d.veto)
    unchecked = sum(1 for v in d.veto if v.get("status") == "unchecked")
    vetoed = sum(1 for v in d.veto if v.get("status") == "vetoed")
    cleared = [v for v in d.veto if v.get("status") == "cleared"]
    by_script = bool(cleared) and all(str(v.get("reviewer")) == "offline_acceptance_bot" for v in cleared)
    if vetoed:
        text = f"人工核查清单 {total} 项里有 {vetoed} 项被否决，这份报告不能使用。"
    elif unchecked:
        text = (
            f"人工核查清单共 {total} 项，还有 {unchecked} 项没有核查。清单里是数据看不到的因素："
            "更衣室状态、合同与转会、主帅意图、隐藏伤病、裁判尺度、天气与旅行等。"
            "核查完成之前，这份报告只代表数据侧的结论，不能当作最终放行的依据。"
        )
    elif by_script:
        text = f"人工核查清单 {total} 项是由离线验收脚本代为勾选的，不是真人核查。这份报告只能当作流程验收样本，不能当作正式结论。"
    else:
        text = f"人工核查清单 {total} 项已全部由人核查通过。"
    summ = d.cross.get("summary") or {}
    if is_number(summ.get("total")):
        text += (
            f"两队数据交叉验证共 {int(summ['total'])} 条：互相印证 {int(summ.get('consistent') or 0)} 条，"
            f"证据偏弱 {int(summ.get('weak') or 0)} 条，互相矛盾 {int(summ.get('conflict') or 0)} 条。"
        )
    ev = _ev(
        "manual_veto.checklist",
        veto_total=total,
        veto_unchecked=unchecked,
        veto_vetoed=vetoed,
        crosscheck_total=summ.get("total"),
    )
    return _item(item_id, "这份报告现在能不能用", text, ev, see="veto")


# --------------------------------------------------------------------------- fan


def _fan_favourite(d: _Doc, background: bool = False) -> Optional[Dict[str, Any]]:
    side, _ = _favourite(d)
    if not side:
        return None
    ab = d.ability
    verdict = f"{d.hn}和{d.an}势均力敌" if side == "even" else f"{d.name(side)}更被看好"
    text = f"{'赛前数据上，' if background else '数据上，'}{verdict}。"
    longs = [_num(ab.get(k)) for k in ("home_attack_long", "home_defense_long", "away_attack_long", "away_defense_long")]
    if all(v is not None for v in longs):
        text += (
            f"预期进球可以理解为“按机会质量该进几个球”。"
            f"按长期水平（平滑后的场均值），{d.hn}每场创造 {_f(longs[0])} 个预期进球、放给对手 {_f(longs[1])} 个；"
            f"{d.an}每场创造 {_f(longs[2])} 个、放给对手 {_f(longs[3])} 个。"
        )
    text += (
        f"把两队放在一起推算，本场{d.hn}能创造约 {_f(ab.get('home_attack_expected'))} 个预期进球，"
        f"{d.an}约 {_f(ab.get('away_attack_expected'))} 个。这个推算没有计入主场优势。"
    )
    probs = (d.appendix.get("matchup_sim_summary") or {}).get("probs_1x2_pct") or {}
    if all(is_number(probs.get(k)) for k in ("home_win", "draw", "away_win")):
        text += (
            f"参考模型推算的胜平负概率是：{d.hn}胜 {_f(probs['home_win'], 1)}%、平局 {_f(probs['draw'], 1)}%、"
            f"{d.an}胜 {_f(probs['away_win'], 1)}%。这只是模型推算，不是比赛结果。"
        )
    ev = _ev(
        "sections.2_ability_gap",
        home_attack_expected=ab.get("home_attack_expected"),
        away_attack_expected=ab.get("away_attack_expected"),
        home_attack_long=ab.get("home_attack_long"),
        away_attack_long=ab.get("away_attack_long"),
    )
    return _item("fan.favourite", "赛前谁更被看好" if background else "谁更被看好", text, ev, see="teams")


def _highlight(profile: Dict[str, Any]) -> str:
    if profile["strengths"]:
        return "特点是" + "、".join(AXIS_PHRASES.get(k, (lab, lab))[0] for lab, k, _ in profile["strengths"][:2])
    return "各项数据比较均衡，没有特别突出的一项"


def _fan_key_players(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    best: Optional[float] = None
    for side in ("home", "away"):
        cands = [c for c in d.players[side] if _rating(c) is not None and not _injured(c)]
        cands.sort(key=lambda c: -(_rating(c) or 0.0))
        for c in cands[:3]:
            r = _rating(c)
            best = r if best is None else max(best, r)
            hl = _highlight(radar_profile(d.radars, c))
            bullets.append(f"{d.who(side, c)}：平均评分 {_f(r)}，属于{rating_band(r)}" + (f"；{hl}" if hl else "") + "。")
    text = (
        "下面是两队长期评分最高、而且没有伤病标签的球员，每队三人。评分是数据商 FotMob 打的分，满分10分。"
        "名单来自近期出场数据，不是预测首发。"
    )
    return _item(
        "fan.key_players",
        "值得关注的球员",
        text,
        _ev("players[*].metrics.rating_avg_15m.long", listed=len(bullets), top_rating=best),
        bullets,
        see="players",
    )


def _all_injured(d: _Doc) -> List[Tuple[str, Dict[str, Any], bool]]:
    """Every player the report knows to carry an injury tag: carded players plus the small-sample list."""
    rows = [(s, c, True) for s, c in d.everyone() if _injured(c)]
    for side in ("home", "away"):
        rows += [(side, c, False) for c in d.watch.get(side) or [] if _injured(c)]
    return rows


def _fan_fitness(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    injured = _all_injured(d)
    loaded = [(s, c) for s, c in d.everyone() if c.get("load_light_14d") in ("AMBER_WATCH", "RED_HIGH_RISK")]
    injured_out = [s for s in d.story.get("substitutions") or [] if s.get("injured_out")]
    for s in injured_out:
        side = "home" if s.get("is_home") else "away"
        bullets.append(f"本场因伤下场：{s.get('player_out')}（{d.name(side)}），第 {s.get('minute')} 分钟被换下。")
    for s, c, _ in injured:
        r = _rating(c)
        lead = f"平均评分 {_f(r)}，" if r is not None else ""
        bullets.append(f"{d.who(s, c)}：{lead}带伤病标签「{injury_label(c.get('current_tm_injury'))}」，能否出场待确认。")
    for s, c in loaded:
        bullets.append(
            f"{d.who(s, c)}：近14天出场 {int(c.get('mins_14d') or 0)} 分钟，负荷{load_label(c.get('load_light_14d'))}。"
        )
    unavailable = _unavailable_lines(d, d.live.get("unavailable") or d.story.get("unavailable") or {})
    if unavailable:
        bullets.append(f"本场缺阵 {len(unavailable)} 人（来自数据商的阵容信息）：")
        bullets.extend(unavailable)
    carded = len(d.everyone())
    if d.phase == "post":
        text = f"本场有 {len(injured_out)} 人因伤被换下，另有 {len(unavailable)} 人在赛前就已经缺阵。"
    elif d.phase == "live":
        text = f"本场首发的 {carded} 名球员都没有伤病标签；两队赛前共有 {len(unavailable)} 人缺阵。" if not injured else (
            f"本场首发的 {carded} 名球员里有 {len(injured)} 人带伤病标签；两队赛前共有 {len(unavailable)} 人缺阵。"
        )
    else:
        text = (
            f"报告掌握的两队球员里，{len(injured)} 人带伤病标签，{len(loaded)} 人近期负荷偏高。"
            "伤病标签来自公开转会网站，只说明“有记录”，不等于确定缺阵；停赛和国家队征召的信息赛前数据里没有，要以官方名单为准。"
        )
    return _item(
        "fan.fitness",
        "缺阵与伤病" if d.phase != "pre" else "伤病与体能",
        text,
        _ev("players[*].current_tm_injury", carded=carded, injured=len(injured), high_load=len(loaded), unavailable=len(unavailable)),
        bullets,
        see="players" if d.phase == "pre" else "match",
    )


def _style_line(d: _Doc, side: str) -> str:
    att, dn = d.tm(side, "bayesian_smoothed_npxg_pm"), d.tm(side, "bayesian_smoothed_npxga_pm")
    fin, tilt = d.tm(side, "finishing_xgot_minus_xg"), d.tm(side, "avg_half_pitch_tilt")
    parts: List[str] = []
    if att is not None:
        if att >= TEAM_ATTACK_STRONG:
            word = "创造机会的能力强"
        elif att <= TEAM_ATTACK_WEAK:
            word = "创造机会的能力偏弱"
        else:
            word = "创造机会的能力中等"
        parts.append(f"{word}（场均 {_f(att)} 个预期进球）")
    if dn is not None:
        if dn >= TEAM_DEFENCE_LOOSE:
            word = "防守放给对手的机会偏多"
        elif dn <= TEAM_DEFENCE_TIGHT:
            word = "防守放给对手的机会很少"
        else:
            word = "防守放给对手的机会处于中等水平"
        parts.append(f"{word}（场均 {_f(dn)} 个）")
    if fin is not None:
        if fin >= TEAM_FINISHING_BAND:
            word = "把握机会好"
        elif fin <= -TEAM_FINISHING_BAND:
            word = "把握机会偏弱"
        else:
            word = "把握机会中规中矩"
        parts.append(f"{word}（全队射术累计 {_f(fin, signed=True)}）")
    if tilt is not None:
        if tilt >= TILT_HIGH:
            word = "多数时间把球压在对方半场"
        elif tilt <= TILT_LOW:
            word = "多数时间被压在自己半场"
        else:
            word = "攻守两个半场的时间比较均衡"
        parts.append(f"{word}（控场 {_f(tilt * 100, 1)}%）")
    return f"{d.name(side)}：" + "；".join(parts) + "。" if parts else ""


def _fan_style(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = [_style_line(d, "home"), _style_line(d, "away")]
    ev = _ev(
        "teams.*.metrics",
        home_npxg=d.tm("home", "bayesian_smoothed_npxg_pm"),
        away_npxg=d.tm("away", "bayesian_smoothed_npxg_pm"),
        home_tilt=d.tm("home", "avg_half_pitch_tilt"),
        away_tilt=d.tm("away", "avg_half_pitch_tilt"),
    )
    text = (
        "下面是两队近期比赛表现出来的特点，不是这一场的数据。“全队射术”是把射正球的质量和机会本身的质量相减后累计的数，"
        "正数表示射得比机会好；“控场”是双方在进攻半场的传球里本队占多少，它不是控球率。"
    )
    return _item("fan.style", "两队平时怎么踢", text, ev, bullets, see="teams")


def _fan_scorelines(d: _Doc) -> Optional[Dict[str, Any]]:
    sim = d.appendix.get("matchup_sim_summary") or {}
    tops = [t for t in sim.get("top_scorelines") or [] if is_number(t.get("prob_pct"))]
    if not tops:
        return None
    lead = "、".join(f"{t.get('score')}（{_f(t['prob_pct'], 1)}%）" for t in tops[:3])
    text = (
        f"参考模型认为最可能的三个比分是 {lead}，主场球队的进球数写在前面。"
        f"即便是最可能的比分，概率也只有 {_f(tops[0]['prob_pct'], 1)}%，所以它只是参考。完整的比分概率表在附录。"
    )
    return _item(
        "fan.scorelines",
        "比分参考",
        text,
        _ev("appendix.matchup_sim_summary.top_scorelines", top_prob_pct=tops[0]["prob_pct"], listed=len(tops)),
        see="appendix",
    )


def _fan_live_state(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    sc = d.live.get("score") or {}
    text = ""
    if is_number(sc.get("home")) and is_number(sc.get("away")):
        text += f"半场比分：{d.hn} {int(sc['home'])} 比 {int(sc['away'])} {d.an}。"
    for side in ("home", "away"):
        poss, shots, sot = d.live_team(side, "possession_pct"), d.live_team(side, "shots_total"), d.live_team(side, "shots_on_target")
        if poss is not None and shots is not None and sot is not None:
            text += f"{d.name(side)}控球 {_f(poss, 0)}%，射门 {_f(shots, 0)} 次，其中射正 {_f(sot, 0)} 次。"
    xh, xa = d.live_team("home", "xg"), d.live_team("away", "xg")
    if xh is not None and xa is not None:
        text += f"按机会质量算，上半场{d.hn}的预期进球是 {_f(xh)}，{d.an}是 {_f(xa)}。"
    bh, ba = d.live_team("home", "big_chances"), d.live_team("away", "big_chances")
    mh, ma = d.live_team("home", "big_chances_missed"), d.live_team("away", "big_chances_missed")
    if None not in (bh, ba, mh, ma):
        text += f"绝佳机会：{d.hn} {_f(bh, 0)} 次（错失 {_f(mh, 0)} 次），{d.an} {_f(ba, 0)} 次（错失 {_f(ma, 0)} 次）。"
    text += "这些是半场时的临时数据，赛后可能被数据商修正。"
    ev = _ev(
        "sections.2c_live_state",
        score_home=sc.get("home"),
        score_away=sc.get("away"),
        home_xg=xh,
        away_xg=xa,
        home_possession_pct=d.live_team("home", "possession_pct"),
    )
    return _item("fan.live_state", "半场战况", text, ev, see="match")


def _fan_ratings_board(d: _Doc, live: bool) -> Optional[Dict[str, Any]]:
    rated = [(s, c, _rating(c, "actual")) for s, c in d.everyone() if _rating(c, "actual") is not None]
    if not rated:
        return None
    rated.sort(key=lambda x: -x[2])
    label = "半场评分" if live else "本场评分"
    bullets = ["评分最高的三人："]
    bullets += [f"{d.who(s, c)}：{label} {_f(r)}。" for s, c, r in rated[:3]]
    bullets.append("评分最低的三人：")
    bullets += [f"{d.who(s, c)}：{label} {_f(r)}。" for s, c, r in rated[-3:][::-1]]
    text = f"共有 {len(rated)} 名球员拿到了{label}（数据商 FotMob 打的分，满分10分）。"
    if live:
        text += "半场评分只覆盖45分钟，波动很大，也不宜和按全场比赛算出的长期平均直接比，只能当作参考。"
    else:
        text += "吃到红牌的球员评分会被大幅拉低。"
    return _item(
        "fan.ratings",
        "谁踢得好，谁踢得不好",
        text,
        _ev("players[*].metrics.rating_avg_15m.actual", rated=len(rated), top=rated[0][2], bottom=rated[-1][2]),
        bullets,
        see="players",
    )


def _fan_surprises(d: _Doc, live: bool) -> Optional[Dict[str, Any]]:
    gaps = _gaps(d)
    if not gaps:
        return None
    under = [r for r in gaps if r["delta"] <= -DELIVERY_GAP]
    over = [r for r in gaps if r["delta"] >= DELIVERY_GAP][::-1]
    bullets: List[str] = []
    if over:
        bullets.append("明显高于赛前预期的（差距最大的三人）：")
        bullets += [_gap_line(d, r) for r in over[:3]]
    if under:
        bullets.append("明显低于赛前预期的（差距最大的三人）：")
        bullets += [_gap_line(d, r) for r in under[:3]]
    text = (
        f"拿{'半场' if live else '本场'}评分和赛前预期比较：{len(over)} 人明显高于预期，{len(under)} 人明显低于预期"
        f"（相差达到 {_f(DELIVERY_GAP)} 分才算）。"
    )
    text += "只是半场，一时的起伏不代表球员水平变了。" if live else "一场比赛的起伏不代表球员水平变了；每名球员的本场评分见球员档案。"
    return _item(
        "fan.surprises",
        "谁让人意外",
        text,
        _ev("players[*].metrics.rating_avg_15m", compared=len(gaps), over=len(over), under=len(under)),
        bullets,
        see="players",
    )


def _fan_second_half(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    bullets: List[str] = []
    listed = 0
    for side in ("home", "away"):
        bench = [b for b in (d.live.get("bench") or {}).get(side) or [] if is_number(b.get("pre_rating_avg_15m"))]
        bench.sort(key=lambda b: -float(b["pre_rating_avg_15m"]))
        for b in bench[:3]:
            listed += 1
            bullets.append(
                f"{b.get('player_name')}（{d.name(side)}，{line_label(b.get('line'))}）：平均评分 {_f(b['pre_rating_avg_15m'])}。"
            )
    text = "板凳上长期评分最高的球员（每队三人）。" if bullets else ""
    main = next(
        (m for m in (d.live.get("second_half_models") or {}).get("models") or [] if m.get("id") == "model_b_bayesian_live_posterior"),
        None,
    )
    probs = (main or {}).get("probs_1x2_pct") or {}
    if all(is_number(probs.get(k)) for k in ("home_win", "draw", "away_win")):
        text += (
            f"推演模型结合上半场表现后认为：{d.hn}最终获胜 {_f(probs['home_win'], 1)}%、打平 {_f(probs['draw'], 1)}%、"
            f"{d.an}获胜 {_f(probs['away_win'], 1)}%。这只是推演，仅供参考。"
        )
    return _item(
        "fan.second_half",
        "下半场看点",
        text,
        _ev("sections.2c_live_state", bench_listed=listed, home_win_pct=probs.get("home_win")),
        bullets,
        see="match",
    )


def _fan_result(d: _Doc) -> Optional[Dict[str, Any]]:
    sc = d.story.get("score") or {}
    if not (is_number(sc.get("home")) and is_number(sc.get("away"))):
        return None
    h, a = int(sc["home"]), int(sc["away"])
    if h > a:
        outcome = f"{d.hn}获胜"
    elif a > h:
        outcome = f"{d.an}获胜"
    else:
        outcome = "两队打平"
    text = f"终场比分：{d.hn} {h} 比 {a} {d.an}，{outcome}。"
    ctx = d.story.get("context") or {}
    place = "，".join(str(x) for x in (ctx.get("stadium"), ctx.get("city")) if x)
    if place:
        text += f"比赛地点：{place}"
        text += f"，现场观众 {int(ctx['attendance'])} 人。" if is_number(ctx.get("attendance")) else "。"
    sub_in = {s.get("player_in"): s for s in d.story.get("substitutions") or []}
    bullets: List[str] = []
    for g in d.story.get("goals") or []:
        how = GOAL_DESCRIPTION_LABELS.get(str(g.get("description")), str(g.get("description") or ""))
        side = "home" if g.get("is_home") else "away"
        who = f"{g.get('player')}（{d.name(side)}）"
        if g.get("player") in sub_in:
            who = f"第 {sub_in[g.get('player')].get('minute')} 分钟替补上场的 {who}"
        bullets.append(f"进球：第 {g.get('minute_label') or g.get('minute')} 分钟，{who}" + (f"，{how}。" if how else "。"))
    for c in d.story.get("cards") or []:
        if c.get("card") == "Yellow":
            continue
        side = "home" if c.get("is_home") else "away"
        label = "直接红牌" if c.get("card") == "Red" else CARD_LABELS.get(str(c.get("card")), "罚牌")
        bullets.append(f"{label}：第 {c.get('minute_label') or c.get('minute')} 分钟，{c.get('player')}（{d.name(side)}）。")
    potm = d.story.get("player_of_the_match") or {}
    if potm.get("player_name"):
        tail = f"，评分 {_f(potm.get('rating'), 1)}" if is_number(potm.get("rating")) else ""
        bullets.append(f"数据商评出的全场最佳：{potm.get('player_name')}（{d.team_label(potm.get('team_name'))}）{tail}。")
    return _item(
        "fan.result",
        "比赛结果",
        text,
        _ev("sections.2b_match_story", score_home=h, score_away=a, goals=len(d.story.get("goals") or [])),
        bullets,
        see="match",
    )


def _fan_match_stats(d: _Doc) -> Optional[Dict[str, Any]]:
    poss, shots, sot = d.stat("BallPossesion"), d.stat("total_shots"), d.stat("ShotsOnTarget")
    xg, corners = d.stat("expected_goals"), d.stat("corners")
    if shots[0] is None:
        return None
    text = ""
    if poss[0] is not None:
        text += f"控球率：{d.hn} {poss[0]}%，{d.an} {poss[1]}%。"
    text += f"射门：{d.hn} {shots[0]} 次，{d.an} {shots[1]} 次"
    text += f"；其中射正 {sot[0]} 次和 {sot[1]} 次。" if sot[0] is not None else "。"
    if xg[0] is not None:
        text += f"按机会质量算，{d.hn}的预期进球是 {xg[0]}，{d.an}是 {xg[1]}。"
    if corners[0] is not None:
        text += f"角球 {corners[0]} 比 {corners[1]}。"
    ev = _ev(
        "sections.2b_match_story.team_stats",
        home_shots=_leading_number(shots[0]),
        away_shots=_leading_number(shots[1]),
        home_xg=_leading_number(xg[0]),
        away_xg=_leading_number(xg[1]),
    )
    return _item("fan.match_stats", "场面数据", text, ev, see="match")


def _fan_long_changes(d: _Doc) -> Optional[Dict[str, Any]]:
    rows = [r for r in d.board if is_number(r.get("delta"))]
    if not rows:
        return None
    ups = sorted((r for r in rows if r["delta"] > 0), key=lambda r: -r["delta"])
    downs = sorted((r for r in rows if r["delta"] < 0), key=lambda r: r["delta"])
    by_name = {c.get("player_name"): c for _, c in d.everyone()}

    def _line(r: Dict[str, Any]) -> str:
        side = d.side_of(r.get("team_key"))
        card = by_name.get(r.get("player_name")) or {}
        small = (
            f"他赛前只有 {int(card.get('window_mins') or 0)} 分钟的数据，所以一场比赛就显得变动大。"
            if card and card.get("sample_tier") != "core"
            else ""
        )
        return (
            f"{r.get('player_name')}（{d.name(side)}，{line_label(r.get('line'))}）："
            f"长期评分 {_f(r.get('long'))} 变为 {_f(r.get('updated_long'))}（{_f(r['delta'], signed=True)}）。{small}"
        )

    bullets: List[str] = []
    if ups:
        bullets.append("上调最多的三人：")
        bullets += [_line(r) for r in ups[:3]]
    if downs:
        bullets.append("下调最多的三人：")
        bullets += [_line(r) for r in downs[:3]]
    biggest = max(abs(r["delta"]) for r in rows)
    text = (
        f"把这场比赛的评分并进长期评分之后，{len(rows)} 名球员的长期评分有了小幅变动：上调 {len(ups)} 人，下调 {len(downs)} 人，"
        f"变动最大的也只有 {_f(biggest)} 分。这只是算术上的更新，一场比赛不会改变对球员的评价。完整榜单在后文。"
    )
    return _item(
        "fan.long_changes",
        "长期评分的小幅变动",
        text,
        _ev("sections.5b_updated_long_board", adjusted=len(rows), up=len(ups), down=len(downs)),
        bullets,
        see="board",
    )


def _fan_items(d: _Doc) -> List[Optional[Dict[str, Any]]]:
    if d.phase == "live":
        return [
            _fan_live_state(d),
            _fan_ratings_board(d, live=True),
            _fan_second_half(d),
            _fan_favourite(d, background=True),
            _fan_fitness(d),
            _fan_style(d),
        ]
    if d.phase == "post":
        return [
            _fan_result(d),
            _fan_match_stats(d),
            _fan_ratings_board(d, live=False),
            _fan_surprises(d, live=False),
            _fan_long_changes(d),
            _fan_favourite(d, background=True),
            _fan_fitness(d),
        ]
    return [_fan_favourite(d), _fan_key_players(d), _fan_fitness(d), _fan_style(d), _fan_scorelines(d)]


# ------------------------------------------------------------------------- coach


def _coach_matchup(d: _Doc) -> Optional[Dict[str, Any]]:
    ab = d.ability
    bullets = []
    if all(is_number(ab.get(k)) for k in ("home_attack_long", "away_defense_long", "home_attack_expected")):
        bullets.append(
            f"{d.hn}进攻对{d.an}防守：{d.hn}长期场均创造 {_f(ab['home_attack_long'])} 个预期进球，"
            f"{d.an}长期场均放给对手 {_f(ab['away_defense_long'])} 个，推算本场{d.hn}能创造 {_f(ab['home_attack_expected'])} 个。"
        )
    if all(is_number(ab.get(k)) for k in ("away_attack_long", "home_defense_long", "away_attack_expected")):
        bullets.append(
            f"{d.an}进攻对{d.hn}防守：{d.an}长期场均创造 {_f(ab['away_attack_long'])} 个，"
            f"{d.hn}长期场均放给对手 {_f(ab['home_defense_long'])} 个，推算本场{d.an}能创造 {_f(ab['away_attack_expected'])} 个。"
        )
    for side in ("home", "away"):
        att, dfn = d.tm(side, "opp_adjusted_attack_excess_pm"), d.tm(side, "opp_adjusted_defense_excess_pm")
        if att is not None and dfn is not None:
            attack = f"比这些对手平时放给别人的{'多' if att >= 0 else '少'}打出 {_f(abs(att))} 个预期进球"
            defence = f"{'把这些对手压得比平时低' if dfn >= 0 else '让这些对手比平时多打出'} {_f(abs(dfn))} 个"
            bullets.append(f"{d.name(side)}按对手强弱修正后：进攻每场{attack}，防守每场{defence}。")
    text = "先看长期水平，再看按对手推算的本场预期。本场预期没有计入主场优势，也不依赖预测首发。"
    ev = _ev(
        "sections.2_ability_gap",
        home_attack_expected=ab.get("home_attack_expected"),
        away_attack_expected=ab.get("away_attack_expected"),
        home_attack_long=ab.get("home_attack_long"),
        away_defense_long=ab.get("away_defense_long"),
    )
    return _item("coach.matchup", "对位结论", text, ev, bullets, see="teams")


def _coach_sources(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    nums: Dict[str, Any] = {}
    for side in ("home", "away"):
        ctx = d.context.get(side) or {}
        op, sp = _num(ctx.get("open_play_xg_diff_total")), _num(ctx.get("set_play_xg_diff_total"))
        n = ctx.get("matches_with_xg")
        if op is not None and sp is not None:
            nums[f"{side}_open_play_diff"] = op
            nums[f"{side}_set_play_diff"] = sp
            span = f"近 {int(n)} 场累计，" if is_number(n) else ""
            bullets.append(
                f"{d.name(side)}：{span}运动战机会净差 {_f(op, signed=True)}，定位球机会净差 {_f(sp, signed=True)}"
                "（创造的预期进球减去放给对手的，正数为占优）。"
            )
        ch = ctx.get("five_channels") or {}
        total_for = sum(v for v in (_num((ch.get(c) or {}).get("npxg_for")) for c in CHANNEL_ORDER) if v is not None)
        total_ag = sum(v for v in (_num((ch.get(c) or {}).get("npxg_against")) for c in CHANNEL_ORDER) if v is not None)
        lh, rh = ch.get("Left_HalfSpace") or {}, ch.get("Right_HalfSpace") or {}
        centre = ch.get("Center") or {}
        if total_for > 0 and total_ag > 0 and is_number(centre.get("npxg_for")):
            bullets.append(
                f"{d.name(side)}的射门位置：{_f(100 * float(centre['npxg_for']) / total_for, 0)}% 的预期进球来自中路位置的射门，"
                f"左肋 {_f(lh.get('npxg_for'))}、右肋 {_f(rh.get('npxg_for'))}；"
                f"防守端对手在左肋打出 {_f(lh.get('npxg_against'))}、右肋 {_f(rh.get('npxg_against'))}、中路 {_f(centre.get('npxg_against'))}。"
            )
    text = "机会净差看的是运动战和定位球各自占不占便宜；射门位置按射门发生时的横向位置分成五条通道，统计的是射门地点，不是进攻发起的路线。"
    return _item("coach.sources", "机会从哪里来", text, _ev("sections.1b_team_context", **nums), bullets, see="teams")


def _coach_press(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    for side in ("home", "away"):
        ppda, tilt = d.tm(side, "avg_proxy_ppda"), d.tm(side, "avg_half_pitch_tilt")
        if ppda is not None and tilt is not None:
            bullets.append(
                f"{d.name(side)}：双方进攻半场的传球里{d.name(side)}占 {_f(tilt * 100, 1)}%；"
                f"对手在自己半场每传 {_f(ppda)} 脚球，{d.name(side)}做出一次防守动作。"
            )
    text = (
        "控场比例高于50%，说明更多时间把球压在对方半场。防守动作密度把全场任何位置的抢断、拦截都算进去，"
        "被压着防守的球队数值也会偏低，所以不能单凭它判断对手是不是高位逼抢，要和控场比例一起看；它也不等同于通行的 PPDA。"
    )
    ev = _ev(
        "teams.*.metrics",
        home_ppda=d.tm("home", "avg_proxy_ppda"),
        away_ppda=d.tm("away", "avg_proxy_ppda"),
        home_tilt=d.tm("home", "avg_half_pitch_tilt"),
        away_tilt=d.tm("away", "avg_half_pitch_tilt"),
    )
    return _item("coach.press", "控场与防守动作密度", text, ev, bullets, see="teams")


def _leader(
    cards: List[Dict[str, Any]],
    key: str,
    lines: Optional[Tuple[str, ...]] = None,
    highest: bool = True,
) -> Optional[Tuple[Dict[str, Any], float]]:
    pool = [(c, _mv(c, key)) for c in cards if (lines is None or c.get("line") in lines)]
    pool = [(c, v) for c, v in pool if v is not None]
    if not pool:
        return None
    return max(pool, key=lambda x: x[1]) if highest else min(pool, key=lambda x: x[1])


def _tagged(card: Dict[str, Any]) -> str:
    tags = [line_label(card.get("line"))]
    if _injured(card):
        tags.append("带伤病标签")
    if card.get("load_light_14d") == "UNKNOWN":
        tags.append("近14天没有出场")
    return f"{card.get('player_name')}（{'，'.join(tags)}）"


def _coach_threats(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    found = 0
    top: Optional[float] = None
    outfield = ("DEF", "MID", "FWD")
    specs = [
        ("gs_weighted_xg_p90", "预期进球最高", "每90分钟 {v} 个"),
        ("chances_created_p90", "创造机会最多", "每90分钟 {v} 次"),
        ("dribbles_succ_p90", "成功过人最多", "每90分钟 {v} 次"),
        ("progression_passes_p90", "推进传球最多", "每90分钟 {v} 次"),
        ("aerials_won_p90", "争顶赢得最多", "每90分钟 {v} 次"),
    ]
    for side in ("home", "away"):
        pool = [c for c in d.players[side] if c.get("sample_tier") == "core"]
        parts = []
        for key, label, tmpl in specs:
            hit = _leader(pool, key, outfield)
            if not hit or hit[1] <= 0:
                continue
            found += 1
            if key == "gs_weighted_xg_p90":
                top = hit[1] if top is None else max(top, hit[1])
            parts.append(f"{label}：{_tagged(hit[0])}，{tmpl.format(v=_f(hit[1]))}")
        if parts:
            bullets.append(f"{d.name(side)}的威胁点——" + "；".join(parts) + "。")
    text = (
        "每支球队核心样本球员里各项长期数据最高的人，站在对手教练的角度需要重点盯防。"
        "名单不是预测首发：括号里注明了伤病标签和近14天有没有出场，没有出场的人未必会上。"
    )
    return _item(
        "coach.threats",
        "要重点盯防的人",
        text,
        _ev("players[*].metrics.*.long", leaders_listed=found, top_xg_p90=top),
        bullets,
        see="players",
    )


_TARGET_AXES = {
    "dribbled_past_p90": "一对一容易被过（每90分钟被过 {v} 次）",
    "possession_lost_p90": "容易丢球权（每90分钟 {v} 次）",
    "aerials_won_p90": "争顶赢得少（每90分钟 {v} 次）",
    "finishing_xgot_minus_xg": "射门转化偏低（射术累计 {v}）",
}


def _coach_targets(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    found = 0
    for side in ("home", "away"):
        lines: List[str] = []
        for c in d.players[side]:
            if c.get("sample_tier") != "core":
                continue
            weak = [k for _, k, _ in radar_profile(d.radars, c)["weaknesses"] if k in _TARGET_AXES]
            parts = [_TARGET_AXES[k].format(v=_f(_mv(c, k), signed=(k == "finishing_xgot_minus_xg"))) for k in weak]
            gp = _mv(c, "gk_goals_prevented")
            if c.get("line") == "GK" and gp is not None and gp <= -GK_PREVENTED_BAND:
                parts.append(f"扑救贡献明显为负（按对手射正质量算累计多丢 {_f(abs(gp))} 球）")
            if parts:
                found += 1
                lines.append(f"{_tagged(c)}：{'、'.join(parts)}。")
        if lines:
            bullets.append(f"{d.name(side)} {len(lines)} 人：")
            bullets += lines
        else:
            bullets.append(f"{d.name(side)}：核心样本球员里没有数据支持的明显弱点。")
    text = (
        "只列雷达图上被判为短板（不高于30分）的防守、护球、争顶和射门转化项目，以及扑救贡献明显为负的门将，"
        "和球员档案里的结论是同一套规则。名单不是预测首发，括号里注明了伤病标签和近14天有没有出场。"
    )
    return _item(
        "coach.targets",
        "可以针对的点",
        text,
        _ev("radars.players[*].overlays.long", players_listed=found, carded=len(d.everyone())),
        bullets,
        see="players",
    )


def _drain_notes(drain: Dict[str, Any]) -> List[str]:
    notes = []
    if drain.get("extra_time_120m"):
        notes.append("上一场踢了加时")
    if is_number(drain.get("played_down_a_man_mins")) and drain["played_down_a_man_mins"] > 0:
        notes.append(f"上一场有 {int(drain['played_down_a_man_mins'])} 分钟少一人作战")
    if drain.get("low_possession_exhaustion"):
        notes.append("上一场控球率很低，防守消耗大")
    if is_number(drain.get("prev_opp_proxy_ppda")):
        notes.append(f"上一场对手的防守动作密度是 {_f(drain['prev_opp_proxy_ppda'])}（越低越密）")
    return notes


def _coach_availability(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    nums: Dict[str, Any] = {}
    confirmed = bool((d.context.get("kickoff") or {}).get("confirmed_by"))
    injured_all = _all_injured(d)
    for side in ("home", "away"):
        ctx = d.context.get(side) or {}
        injured = [(c, carded) for s, c, carded in injured_all if s == side]
        loaded = [c for c in d.players[side] if c.get("load_light_14d") in ("AMBER_WATCH", "RED_HIGH_RISK")]
        idle = [c for c in d.players[side] if c.get("load_light_14d") == "UNKNOWN"]
        nums[f"{side}_injured"] = len(injured)
        nums[f"{side}_high_load"] = len(loaded)
        nums[f"{side}_no_recent_minutes"] = len(idle)
        parts = []
        if injured:
            parts.append(
                f"带伤病标签 {len(injured)} 人（先确认能否出场）："
                + "、".join(
                    f"{c.get('player_name')}「{injury_label(c.get('current_tm_injury'))}」" + ("" if carded else "（小样本球员）")
                    for c, carded in injured
                )
            )
        else:
            parts.append("没有球员带伤病标签")
        if loaded:
            parts.append(
                "负荷偏高："
                + "、".join(f"{c.get('player_name')}（近14天 {int(c.get('mins_14d') or 0)} 分钟，{load_label(c.get('load_light_14d'))}）" for c in loaded)
            )
        else:
            parts.append("没有球员负荷亮黄灯或红灯")
        if idle:
            parts.append(
                f"近14天没有出场的核心样本球员 {len(idle)} 人（原因数据里没有，可能是轮换、伤病或停赛）："
                + "、".join(str(c.get("player_name")) for c in idle)
            )
        up = ctx.get("upcoming") or {}
        if confirmed and is_number(up.get("rest_hours_before_next_match")):
            nums[f"{side}_rest_hours"] = up["rest_hours_before_next_match"]
            rest = f"赛前休息 {_f(up['rest_hours_before_next_match'], 0)} 小时"
            if up.get("under_72h_red_zone"):
                rest += "（不足72小时，恢复时间偏紧）"
            parts.append(rest)
            if is_number(ctx.get("travel_km_last_7d")):
                if ctx["travel_km_last_7d"] > 0:
                    parts.append(f"近7天客场往返的直线距离约 {_f(ctx['travel_km_last_7d'], 0)} 公里")
                else:
                    parts.append("近7天没有客场旅行")
            parts.extend(_drain_notes(ctx.get("prev_match_drain") or {}))
        bullets.append(f"{d.name(side)}：" + "；".join(parts) + "。")
    text = (
        "伤病标签来自公开转会网站，只说明“有记录”，是否能上场必须由队医和官方名单确认。"
        "停赛和国家队征召的信息赛前数据里没有。负荷灯按近14天出场分钟划分。"
    )
    return _item("coach.availability", "人员可用性", text, _ev("players[*] + sections.1b_team_context", **nums), bullets, see="lines")


def _coach_volatility(d: _Doc) -> Optional[Dict[str, Any]]:
    rows = [(s, c, _mv(c, "consistency_cv")) for s, c in d.everyone()]
    rows = [(s, c, cv) for s, c, cv in rows if cv is not None and cv >= VOLATILITY_CV]
    small = [(s, c) for s, c in d.everyone() if c.get("sample_tier") != "core"]
    rows.sort(key=lambda x: -x[2])
    bullets = [f"{d.who(s, c)}：评分波动率 {_f(cv, 3)}。" for s, c, cv in rows]
    bullets += [f"{d.who(s, c)}：近期只出场 {int(c.get('window_mins') or 0)} 分钟，属于小样本。" for s, c in small]
    watch_n = sum(len(d.watch.get(side) or []) for side in ("home", "away"))
    text = (
        f"报告所列球员里，{len(rows)} 人发挥起伏偏大（评分波动率达到 {_f(VOLATILITY_CV)}），{len(small)} 人属于小样本。"
        + (f"另有 {watch_n} 名小样本球员没有球员卡片，列在“小样本观察区”。" if watch_n else "")
        + "这些人的单场表现更可能偏离平时水平，排兵时要留有余地。"
    )
    return _item(
        "coach.volatility",
        "不稳定因素",
        text,
        _ev("players[*].metrics.consistency_cv.long", volatile=len(rows), small_sample=len(small), carded=len(d.everyone())),
        bullets,
        see="players",
    )


def _coach_live_vs_plan(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    bullets = []
    nums: Dict[str, Any] = {}
    for side in ("home", "away"):
        def lt(key: str, s: str = side) -> Optional[float]:
            return d.live_team(s, key)

        parts = []
        if None not in (lt("possession_pct"), lt("shots_total"), lt("shots_on_target")):
            parts.append(f"控球 {_f(lt('possession_pct'), 0)}%，射门 {_f(lt('shots_total'), 0)} 次（数据商记为射正 {_f(lt('shots_on_target'), 0)} 次）")
        if None not in (lt("touches_opp_box"), lt("corners")):
            parts.append(f"对方禁区内触球 {_f(lt('touches_opp_box'), 0)} 次，角球 {_f(lt('corners'), 0)} 个")
        if None not in (lt("crosses_att_est"), lt("crosses_acc")):
            parts.append(f"传中约 {_f(lt('crosses_att_est'), 0)} 次、成功 {_f(lt('crosses_acc'), 0)} 次")
        if lt("clearances") is not None:
            parts.append(f"解围 {_f(lt('clearances'), 0)} 次")
        xg, exp, dlt = lt("xg"), lt("pre_match_expected_1h_xg"), lt("xg_vs_pre_match_1h_delta")
        if None not in (xg, exp, dlt):
            nums[f"{side}_xg_1h"] = xg
            parts.append(f"上半场预期进球 {_f(xg)}，赛前预期的上半场水平是 {_f(exp)}（{_f(dlt, signed=True)}）")
        tilt, tilt_avg = lt("half_pitch_tilt_1h"), lt("pre_match_avg_half_pitch_tilt")
        if None not in (tilt, tilt_avg):
            parts.append(f"控场 {_f(tilt * 100, 1)}%，长期平均 {_f(tilt_avg * 100, 1)}%")
        if ((d.live.get("teams") or {}).get(side) or {}).get("low_possession_exhaustion_flag"):
            parts.append("数据源给出了低控球消耗预警：控球很少、防守时间长，下半场体能消耗值得留意")
        if parts:
            bullets.append(f"{d.name(side)}：" + "；".join(parts) + "。")
    text = "上半场两队各自做了什么，以及和赛前按长期水平推算的上半场相比如何。控场是双方进攻半场传球里本队的占比，不是控球率。"
    return _item("coach.live_vs_plan", "半场发生了什么", text, _ev("sections.2c_live_state.teams", **nums), bullets, see="match")


def _coach_tempo(d: _Doc) -> Optional[Dict[str, Any]]:
    segs = d.live.get("tempo") or []
    if not segs:
        return None
    bullets = []
    for s in segs:
        bullets.append(
            f"第 {s.get('segment')} 分钟：{d.hn}射门 {_f(s.get('home_shots'), 0)} 次、预期进球 {_f(s.get('home_xg'))}"
            f"（赛前预期 {_f(s.get('pre_exp_home_xg'))}）；{d.an}射门 {_f(s.get('away_shots'), 0)} 次、预期进球 {_f(s.get('away_xg'))}"
            f"（赛前预期 {_f(s.get('pre_exp_away_xg'))}）。"
        )
    shots = [s for s in d.live.get("shots") or [] if is_number(s.get("xg"))]
    shots.sort(key=lambda s: -float(s["xg"]))
    if shots:
        bullets.append("上半场机会质量最高的三脚射门：")
        for s in shots[:3]:
            sit = SHOT_SITUATION_LABELS.get(str(s.get("situation")), str(s.get("situation") or ""))
            out = SHOT_OUTCOME_LABELS.get(str(s.get("event_type")), str(s.get("event_type") or ""))
            bullets.append(f"第 {s.get('minute')} 分钟，{s.get('player')}：预期进球 {_f(s['xg'])}，{sit}，{out}。")
    text = "按15分钟一段看上半场的节奏，以及最大的几次机会。完整的逐脚射门表在后文。"
    return _item(
        "coach.tempo",
        "分时段节奏与最大机会",
        text,
        _ev("sections.2c_live_state.tempo", segments=len(segs), shots=len(shots), top_shot_xg=shots[0]["xg"] if shots else None),
        bullets,
        see="match",
    )


def _coach_delivery(d: _Doc, live: bool) -> Optional[Dict[str, Any]]:
    gaps = _gaps(d)
    if not gaps:
        return None
    bullets: List[str] = []
    counts = {"over": 0, "under": 0}
    for side in ("home", "away"):
        mine = [r for r in gaps if r["side"] == side]
        under = [r for r in mine if r["delta"] <= -DELIVERY_GAP]
        over = [r for r in mine if r["delta"] >= DELIVERY_GAP][::-1]
        counts["over"] += len(over)
        counts["under"] += len(under)
        bullets.append(f"{d.name(side)}低于预期 {len(under)} 人，高于预期 {len(over)} 人：")
        bullets += [_gap_line(d, r) for r in under]
        bullets += [_gap_line(d, r) for r in over]
    if live:
        ratings = d.live.get("team_ratings") or {}
        scale = (
            f"本场两队的球队半场评分是 {_f(ratings.get('home'))} 和 {_f(ratings.get('away'))}。"
            if is_number(ratings.get("home")) and is_number(ratings.get("away"))
            else ""
        )
        text = (
            "半场评分只覆盖45分钟，赛前预期是按全场比赛的长期平均算的，两者不在同一把尺子上，所以多数球员都会显示为“低于预期”。"
            f"{scale}下面的名单只用来看谁相对更低迷或更突出，不代表这些球员踢砸了，也不能单独作为换人的依据。"
        )
    else:
        text = (
            f"本场评分和赛前预期相差达到 {_f(DELIVERY_GAP)} 分的全部球员，用来复盘谁兑现了水平、谁没有。"
            "名单里首发和替补混在一起，替补出场时间短，评分的偶然性更大；吃到红牌的球员评分会被大幅拉低。"
        )
    return _item(
        "coach.delivery",
        "半场评分和赛前预期的差距（临时数据）" if live else "球员兑现偏差",
        text,
        _ev("players[*].metrics.rating_avg_15m", compared=len(gaps), over=counts["over"], under=counts["under"]),
        bullets,
        see="players",
    )


def _coach_bench(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    bullets: List[str] = []
    listed = 0
    for side in ("home", "away"):
        bench = list((d.live.get("bench") or {}).get(side) or [])
        bench.sort(key=lambda b: -(float(b["pre_rating_avg_15m"]) if is_number(b.get("pre_rating_avg_15m")) else -1.0))
        cover = (d.live.get("bench_coverage") or {}).get(side) or {}
        dropped = cover.get("without_long_data") or []
        if bench:
            bullets.append(
                f"{d.name(side)}板凳上有长期数据的 {len(bench)} 人"
                + (f"（替补名单共 {int(cover.get('listed') or 0)} 人，{'、'.join(str(n) for n in dropped)} 没有长期数据，未列出）" if dropped else "")
                + "："
            )
        for b in bench:
            listed += 1
            mins = b.get("pre_window_mins")
            rating = f"平均评分 {_f(b.get('pre_rating_avg_15m'))}" if is_number(b.get("pre_rating_avg_15m")) else "没有可信的评分"
            sample = f"近期样本 {int(mins)} 分钟" + ("（小样本）" if mins < 270 else "") if is_number(mins) else "近期样本未知"
            bullets.append(
                f"{b.get('player_name')}（{line_label(b.get('line'))}）：{rating}；每90分钟预期进球 {_f(b.get('pre_xg_p90'))}、"
                f"创造机会 {_f(b.get('pre_chances_created_p90'))}、成功过人 {_f(b.get('pre_dribbles_succ_p90'))}、"
                f"防守动作 {_f(b.get('pre_def_actions_p90'))}；{sample}。"
            )
    text = "板凳球员的长期数据，按平均评分从高到低排列。小样本球员的数据只能当线索。"
    return _item("coach.bench", "板凳上的选择", text, _ev("sections.2c_live_state.bench", bench_listed=listed), bullets, see="match")


def _projection_lines(d: _Doc) -> Tuple[List[str], int, int]:
    lines: List[str] = []
    flagged = total = 0
    for side in ("home", "away"):
        for p in (d.live.get("load_projection") or {}).get(side) or []:
            total += 1
            if p.get("projected_ft_load_light") not in ("AMBER_WATCH", "RED_HIGH_RISK"):
                continue
            flagged += 1
            lines.append(
                f"{p.get('player_name')}（{d.name(side)}，{line_label(p.get('line'))}）：赛前近14天出场 {_f(p.get('pre_14d_mins'), 0)} 分钟，"
                f"踢满全场将达到 {_f(p.get('projected_ft_14d_mins'), 0)} 分钟，负荷变为{load_label(p.get('projected_ft_load_light'))}。"
            )
    return lines, flagged, total


def _coach_load_projection(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    lines, flagged, total = _projection_lines(d)
    text = (
        f"{total} 名首发里，有 {flagged} 人如果踢满全场，近14天的出场时间会达到黄灯线（225分钟）。"
        "这只是出场分钟的累计，不代表他们在场上已经体能下降，不能单独作为换人的依据；门将也按同一条线计算。"
    )
    return _item(
        "coach.load_projection",
        "踢满全场后的出场分钟累计",
        text,
        _ev("sections.2c_live_state.load_projection", starters=total, flagged=flagged),
        lines,
        see="match",
    )


def _coach_second_half(d: _Doc) -> Optional[Dict[str, Any]]:
    models = (d.live.get("second_half_models") or {}).get("models") or []
    main = next((m for m in models if m.get("id") == "model_b_bayesian_live_posterior"), None)
    if not main:
        return None
    probs = main.get("probs_1x2_pct") or {}
    text = (
        f"推演模型结合上半场表现后，预计终场进球数为{d.hn} {_f(main.get('expected_ft_home'))} 个、{d.an} {_f(main.get('expected_ft_away'))} 个；"
        f"{d.hn}获胜 {_f(probs.get('home_win'), 1)}%、打平 {_f(probs.get('draw'), 1)}%、{d.an}获胜 {_f(probs.get('away_win'), 1)}%。"
        "推演只是附录，不能压过上面对球员和球队的判断；其余情景和分时段概率见附录。"
    )
    return _item(
        "coach.second_half",
        "下半场推演（仅供参考）",
        text,
        _ev("sections.2c_live_state.second_half_models", home_win_pct=probs.get("home_win"), draw_pct=probs.get("draw")),
        see="appendix",
    )


def _coach_live_caveats(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = [f"半场分析程序的备注：{n}" for n in d.live.get("data_notes") or []]
    unavailable = _unavailable_lines(d, d.live.get("unavailable") or {})
    if unavailable:
        bullets.append(f"本场缺阵 {len(unavailable)} 人：")
        bullets += unavailable
    rated = sum(1 for _, c in d.everyone() if _rating(c, "actual") is not None)
    text = (
        f"本报告里 {rated} 名球员的本场数据都是半场时的临时数据，赛后可能被数据商修正。"
        "半场数值乘以2折算成每90分钟，样本只有45分钟，偏差会很大。"
        "另外，本场的“推进传球”和“丢失球权”两项与长期值的统计口径不完全一致，不宜直接相减。"
    )
    return _item("coach.live_caveats", "读数提醒与缺阵名单", text, _ev("appendix.provisional", players_with_actual=rated), bullets, see="glossary")


def _coach_result(d: _Doc) -> Optional[Dict[str, Any]]:
    sc = d.story.get("score") or {}
    if not (is_number(sc.get("home")) and is_number(sc.get("away"))):
        return None
    text = f"终场 {d.hn} {int(sc['home'])} 比 {int(sc['away'])} {d.an}。"
    bullets: List[str] = []
    for key, label in (
        ("expected_goals", "预期进球"),
        ("total_shots", "射门"),
        ("ShotsOnTarget", "射正"),
        ("touches_opp_box", "对方禁区内触球"),
        ("corners", "角球"),
        ("BallPossesion", "控球率（%）"),
    ):
        h, a = d.stat(key)
        if h is not None and a is not None:
            bullets.append(f"{label}：{d.hn} {h}，{d.an} {a}。")
    np_h, np_a = d.stat("expected_goals_non_penalty")
    eh, ea = _num(d.ability.get("home_attack_expected")), _num(d.ability.get("away_attack_expected"))
    if None not in (_leading_number(np_h), _leading_number(np_a), eh, ea):
        bullets.append(
            f"对照赛前推算：{d.hn}赛前预期创造 {_f(eh)} 个非点球预期进球，实际 {np_h} 个；"
            f"{d.an}赛前预期 {_f(ea)} 个，实际 {np_a} 个。"
        )
    ev = _ev(
        "sections.2b_match_story",
        score_home=sc.get("home"),
        score_away=sc.get("away"),
        home_npxg_actual=_leading_number(np_h),
        away_npxg_actual=_leading_number(np_a),
    )
    return _item("coach.result", "结果与过程", text, ev, bullets, see="match")


def _coach_subs(d: _Doc) -> Optional[Dict[str, Any]]:
    subs = d.story.get("substitutions") or []
    if not subs:
        return None
    by_name = {c.get("player_name"): c for _, c in d.everyone()}
    scorers: Dict[str, List[Any]] = {}
    for g in d.story.get("goals") or []:
        scorers.setdefault(str(g.get("player")), []).append(g.get("minute_label") or g.get("minute"))
    minutes = d.story.get("minutes_by_player") or {}
    injured = sum(1 for s in subs if s.get("injured_out"))
    bullets = []
    for s in subs:
        side = "home" if s.get("is_home") else "away"
        line = f"第 {s.get('minute')} 分钟，{d.name(side)}：{s.get('player_in')} 换下 {s.get('player_out')}"
        line += "（数据商标记为因伤下场）。" if s.get("injured_out") else "。"
        card = by_name.get(s.get("player_in"))
        extra = []
        if is_number(minutes.get(s.get("player_in"))):
            extra.append(f"出场 {_f(minutes[s.get('player_in')], 0)} 分钟")
        if card is not None and _rating(card, "actual") is not None:
            extra.append(f"本场评分 {_f(_rating(card, 'actual'))}")
        if s.get("player_in") in scorers:
            extra.append("第 " + "、".join(str(m) for m in scorers[s.get("player_in")]) + " 分钟进球")
        if extra:
            line += f"{s.get('player_in')}：" + "，".join(extra) + "。"
        bullets.append(line)
    text = (
        f"两队共换人 {len(subs)} 次，其中 {injured} 次被数据商标记为因伤下场。替补球员出场时间短，评分和数据的偶然性更大；"
        "报告没有换人前后的分段数据，所以这里只列事实，不评价换人的效果。"
    )
    return _item(
        "coach.subs",
        "换人记录",
        text,
        _ev("sections.2b_match_story.substitutions", substitutions=len(subs), injured_out=injured),
        bullets,
        see="match",
    )


def _coach_lines_delivery(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    n_total = 0
    for side in ("home", "away"):
        parts = []
        for line in LINE_ORDER:
            pairs = [
                (_rating(c, "actual"), _rating(c, "expected"))
                for c in d.players[side]
                if c.get("line") == line and _rating(c, "actual") is not None and _rating(c, "expected") is not None
            ]
            if not pairs:
                continue
            n_total += len(pairs)
            act = sum(p[0] for p in pairs) / len(pairs)
            exp = sum(p[1] for p in pairs) / len(pairs)
            parts.append(f"{line_label(line)} {len(pairs)} 人，平均本场评分 {_f(act)}，平均赛前预期 {_f(exp)}（{_f(round(act, 2) - round(exp, 2), signed=True)}）")
        if parts:
            bullets.append(f"{d.name(side)}：" + "；".join(parts) + "。")
    if not bullets:
        return None
    text = "按位置把有评分的球员平均一下，看哪条线兑现了水平、哪条线没有。人数少的位置平均值波动大。"
    return _item("coach.lines", "各条线的兑现情况", text, _ev("players[*].metrics.rating_avg_15m", players_compared=n_total), bullets, see="lines")


def _coach_discipline(d: _Doc) -> Optional[Dict[str, Any]]:
    cards = d.story.get("cards") or []
    if not cards:
        return None
    bullets = []
    for c in cards:
        side = "home" if c.get("is_home") else "away"
        label = "直接红牌" if c.get("card") == "Red" else CARD_LABELS.get(str(c.get("card")), "罚牌")
        bullets.append(f"第 {c.get('minute_label') or c.get('minute')} 分钟，{c.get('player')}（{d.name(side)}）：{label}。")
    reds = sum(1 for c in cards if c.get("card") in ("Red", "YellowRed"))
    text = f"全场共出示 {len(cards)} 张牌，其中红牌 {reds} 张。红牌会带来停赛，具体场次以官方通报为准，数据里没有这项信息。"
    return _item("coach.discipline", "纪律", text, _ev("sections.2b_match_story.cards", cards=len(cards), reds=reds), bullets, see="match")


def _coach_post_caveats(d: _Doc) -> Optional[Dict[str, Any]]:
    rated = sum(1 for _, c in d.everyone() if _rating(c, "actual") is not None)
    unavailable = _unavailable_lines(d, d.story.get("unavailable") or {})
    bullets = [f"本场缺阵 {len(unavailable)} 人："] + unavailable if unavailable else []
    text = (
        f"{rated} 名球员有本场评分。球员的本场数据按实际出场分钟折算成每90分钟，出场时间越短，数值越容易失真。"
        "本场的“推进传球”和“丢失球权”与长期值的统计口径不完全一致；“射术”和“扑救贡献”的长期值是多场累计、本场值是单场。"
        "这四项不宜直接拿本场减长期。报告里的负荷灯是赛前算的，没有计入这场比赛的出场时间。"
    )
    return _item(
        "coach.post_caveats",
        "读数提醒与缺阵名单",
        text,
        _ev("players[*].metrics.*.actual", players_with_actual=rated, unavailable=len(unavailable)),
        bullets,
        see="glossary",
    )


def _coach_items(d: _Doc) -> List[Optional[Dict[str, Any]]]:
    if d.phase == "live":
        return [
            _coach_live_vs_plan(d),
            _coach_tempo(d),
            _coach_bench(d),
            _coach_delivery(d, live=True),
            _coach_load_projection(d),
            _coach_second_half(d),
            _coach_live_caveats(d),
            _coach_matchup(d),
            _release_item(d, "coach.release"),
        ]
    if d.phase == "post":
        return [
            _coach_result(d),
            _coach_subs(d),
            _coach_delivery(d, live=False),
            _coach_lines_delivery(d),
            _coach_discipline(d),
            _coach_matchup(d),
            _coach_post_caveats(d),
            _release_item(d, "coach.release"),
        ]
    return [
        _coach_matchup(d),
        _coach_sources(d),
        _coach_press(d),
        _coach_threats(d),
        _coach_targets(d),
        _coach_availability(d),
        _coach_volatility(d),
        _release_item(d, "coach.release"),
    ]


# ---------------------------------------------------------------------- director


def _is_core_asset(card: Dict[str, Any]) -> bool:
    r, cv = _rating(card), _mv(card, "consistency_cv")
    return (
        card.get("sample_tier") == "core"
        and r is not None
        and r >= CORE_ASSET_RATING
        and cv is not None
        and cv < VOLATILITY_CV
        and not _injured(card)
    )


def _dir_core_assets(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    n = 0
    for side in ("home", "away"):
        assets = sorted((c for c in d.players[side] if _is_core_asset(c)), key=lambda c: -(_rating(c) or 0.0))
        n += len(assets)
        bullets.append(f"{d.name(side)} {len(assets)} 人：" if assets else f"{d.name(side)}：没有球员同时满足这四个条件。")
        for c in assets:
            avail = c.get("availability_squad_pct")
            idle = "，近14天没有出场" if c.get("load_light_14d") == "UNKNOWN" else ""
            bullets.append(
                f"{c.get('player_name')}（{line_label(c.get('line'))}）：平均评分 {_f(_rating(c))}，评分波动率 {_f(_mv(c, 'consistency_cv'), 3)}，"
                f"近期样本 {int(c.get('window_mins') or 0)} 分钟{idle}"
                + (f"，大名单出勤率 {_f(avail, 1)}%。" if is_number(avail) else "。")
            )
    scope = {"live": "本场首发球员", "post": "本场出场球员"}.get(d.phase, "两队核心样本球员")
    text = (
        f"{scope}里同时满足四个条件的共 {n} 人：核心样本、平均评分不低于 {_f(CORE_ASSET_RATING, 1)}、"
        f"评分波动率低于 {_f(VOLATILITY_CV)}、没有伤病标签。这是“近期评分高而且起伏小”的名单，分数线是固定的，差一点的球员不会入选。"
        "它不衡量可用性，也不含年龄、合同等信息；样本分钟少或近14天没有出场的球员请结合每行的数字判断。"
    )
    if d.phase == "post":
        text += "这里用的是赛前的长期评分，本场之后的更新见“长期评分的算术更新”。"
    return _item(
        "director.core_assets",
        "近期评分高且稳定的球员",
        text,
        _ev("players[*].metrics", core_assets=n, carded=len(d.everyone())),
        bullets,
        see="players",
    )


def _dir_hidden_value(d: _Doc) -> Optional[Dict[str, Any]]:
    rows = []
    for side, c in d.everyone():
        on_off, xg = _mv(c, "on_off_npxg_diff_p90"), _mv(c, "gs_weighted_xg_p90")
        # A keeper's on/off split only mirrors the other keeper's minutes.
        if c.get("line") == "GK":
            continue
        if on_off is not None and on_off >= SYSTEM_VALUE_ON_OFF and (xg or 0.0) < SYSTEM_VALUE_MAX_XG:
            rows.append((side, c, on_off, xg or 0.0))
    rows.sort(key=lambda x: -x[2])
    bullets = []
    for s, c, v, xg in rows:
        line = f"{d.who(s, c)}：他在场时球队每90分钟的机会净差高 {_f(v, signed=True)}"
        if c.get("line") in ("MID", "FWD"):
            line += f"，个人预期进球每90分钟 {_f(xg)}"
        bullets.append(line + f"；近期样本 {int(c.get('window_mins') or 0)} 分钟。")
    negative = sum(1 for _, c in d.everyone() if c.get("line") != "GK" and (_mv(c, "on_off_npxg_diff_p90") or 0.0) <= -SYSTEM_VALUE_ON_OFF)
    text = (
        f"同时满足两个条件的场上球员共 {len(rows)} 人：在场影响不低于 {_f(SYSTEM_VALUE_ON_OFF)}，个人预期进球低于每90分钟 {_f(SYSTEM_VALUE_MAX_XG)}。"
        "在场影响受队友、对手和样本分钟的影响很大，样本分钟少的数值尤其不稳，只能当线索，不能当结论。"
        f"同一指标下，在场影响不高于 -{_f(SYSTEM_VALUE_ON_OFF)} 的场上球员有 {negative} 人，数值见各自的球员卡片；门将不参与这项比较。"
    )
    with_on_off = sum(1 for _, c in d.everyone() if _mv(c, "on_off_npxg_diff_p90") is not None)
    return _item(
        "director.hidden_value",
        "在场影响为正的球员（线索）",
        text,
        _ev("players[*].metrics.on_off_npxg_diff_p90.long", listed=len(rows), negative=negative, with_on_off=with_on_off),
        bullets,
        see="players",
    )


def _dir_risks(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets: List[str] = []
    injured = _all_injured(d)
    volatile = [(s, c) for s, c in d.everyone() if (_mv(c, "consistency_cv") or 0.0) >= VOLATILITY_CV]
    loaded = [(s, c) for s, c in d.everyone() if c.get("load_light_14d") in ("AMBER_WATCH", "RED_HIGH_RISK")]
    unavailable = _unavailable_lines(d, d.live.get("unavailable") or d.story.get("unavailable") or {})
    injured_out = [s for s in d.story.get("substitutions") or [] if s.get("injured_out")]
    scope = {"live": "本场首发球员", "post": "本场出场球员"}.get(d.phase, "报告掌握的两队球员（含小样本球员）")
    if injured_out:
        bullets.append(f"本场因伤下场 {len(injured_out)} 人：")
        for s in injured_out:
            side = "home" if s.get("is_home") else "away"
            bullets.append(f"{s.get('player_out')}（{d.name(side)}）：第 {s.get('minute')} 分钟被换下，数据商标记为因伤。伤情数据里没有。")
    bullets.append(f"带伤病标签 {len(injured)} 人" + ("：" if injured else "。"))
    for s, c, carded in injured:
        kind = "肌肉伤" if c.get("is_muscle_injury") else "非肌肉伤"
        r = _rating(c)
        rating = f"平均评分 {_f(r)}" if r is not None else "没有可信的评分"
        small = "" if carded else "，小样本球员"
        bullets.append(f"{d.who(s, c)}：伤病标签「{injury_label(c.get('current_tm_injury'))}」（{kind}），{rating}{small}。")
    if unavailable:
        bullets.append(f"本场缺阵 {len(unavailable)} 人（数据商的阵容信息，含伤病、停赛和国家队征召）：")
        bullets += unavailable
    bullets.append(f"发挥起伏偏大 {len(volatile)} 人" + ("：" if volatile else "。"))
    for s, c in sorted(volatile, key=lambda x: -(_mv(x[1], "consistency_cv") or 0.0)):
        bullets.append(f"{d.who(s, c)}：评分波动率 {_f(_mv(c, 'consistency_cv'), 3)}，平均评分 {_f(_rating(c))}。")
    when = "赛前" if d.phase in ("live", "post") else ""
    bullets.append(f"{when}负荷偏高 {len(loaded)} 人" + ("：" if loaded else "。"))
    for s, c in loaded:
        bullets.append(f"{d.who(s, c)}：近14天出场 {int(c.get('mins_14d') or 0)} 分钟，{load_label(c.get('load_light_14d'))}。")
    text = f"统计范围是{scope}。伤病、发挥起伏、近期负荷分别统计，同一名球员可能出现在不止一类里。伤病标签不分轻重，回归时间只有缺阵名单里有。"
    if d.phase == "post":
        text += "负荷灯是赛前算的，没有计入这场比赛的出场时间。"
    return _item(
        "director.risks",
        "风险台账",
        text,
        _ev("players[*]", injured=len(injured), volatile=len(volatile), high_load=len(loaded), unavailable=len(unavailable), carded=len(d.everyone())),
        bullets,
        see="players",
    )


def _dir_depth(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    nums: Dict[str, Any] = {}
    for side in ("home", "away"):
        ctx = d.context.get(side) or {}
        by_line = ctx.get("core_by_line") or {}
        if not by_line:
            continue
        nums[f"{side}_core"] = ctx.get("core_n")
        nums[f"{side}_small_sample"] = ctx.get("small_sample_n")
        counts = "、".join(f"{line_label(line)} {int(by_line.get(line) or 0)} 人" for line in LINE_ORDER)
        thin = [line_label(line) for line in LINE_ORDER if int(by_line.get(line) or 0) <= 1]
        line = f"{d.name(side)}：核心样本球员 {int(ctx.get('core_n') or 0)} 人（{counts}），另有 {int(ctx.get('small_sample_n') or 0)} 名小样本球员。"
        if thin:
            line += f"{'、'.join(thin)}位置的核心样本球员不超过 1 人，深度偏薄。"
        bullets.append(line)
    text = "按近期出场时间统计各位置有多少名核心样本球员（至少270分钟）。这反映的是谁在踢，不等同于注册名单。"
    return _item("director.depth", "阵容深度", text, _ev("sections.1b_team_context", **nums), bullets, see="lines")


def _dir_watch(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    n = 0
    for side in ("home", "away"):
        rows = d.watch.get(side) or []
        n += len(rows)
        if rows:
            bullets.append(f"{d.name(side)} {len(rows)} 人：")
        for c in rows:
            r = _rating(c)
            rating = f"平均评分 {_f(r)}" if r is not None else "没有可信的评分"
            inj = f"，带伤病标签「{c.get('current_tm_injury')}」" if _injured(c) else ""
            bullets.append(f"{c.get('player_name')}（{line_label(c.get('line'))}）：近期出场 {int(c.get('window_mins') or 0)} 分钟，{rating}{inj}。")
    if not n:
        return None
    text = f"{n} 名球员近期出场不足270分钟，数据只能当线索。他们的完整长期数据列在“小样本观察区”，没有画雷达图，以免把不稳定的数据看成结论。"
    return _item("director.watch", "小样本观察名单", text, _ev("sections.3b_small_sample_watch", small_sample=n), bullets, see="watch")


def _dir_data_trust(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    nums: Dict[str, Any] = {}
    for side in ("home", "away"):
        team = d.teams[side]
        n, imp = team.get("matches_with_xg"), team.get("imputed_cup_matches")
        asof = (team.get("provenance") or {}).get("engine2_as_of_utc")
        if is_number(n):
            nums[f"{side}_matches"] = n
            line = f"{d.name(side)}：基于 {int(n)} 场有完整机会数据的比赛"
            if is_number(imp):
                line += f"，其中 {int(imp)} 场杯赛数据是用中位数补的"
            line += f"；数据截至 {str(asof)[:16].replace('T', ' ')}（协调世界时）。" if asof else "。"
            bullets.append(line)
    bands = {"高": 0, "中": 0, "低": 0}
    for _, c in d.everyone():
        band = confidence_band(c.get("confidence"))
        if band in bands:
            bands[band] += 1
    nums["confidence_high"] = bands["高"]
    bullets.append(f"球员数据可信度：高 {bands['高']} 人，中 {bands['中']} 人，低 {bands['低']} 人。")
    bullets.append("本场预期是按体能、伤病、对手强弱做的经验调整，不是按预测首发校准的模型，也没有计入主场优势。")
    bullets.append("雷达图的分数按固定上下限换算，不是联赛排名百分位；门将沿用场上球员的刻度，“防守动作”和“少失误”两项对门将参考意义有限。")
    if d.phase in ("live", "post"):
        bullets.append("本场的“推进传球”“丢失球权”与长期值统计口径不完全一致；“射术”“扑救贡献”的长期值是多场累计、本场值是单场。")
    if d.phase == "live":
        bullets.append("赛中数据是临时数据，可信度已统一打八五折。")
        bullets += [f"半场分析程序的备注：{n}" for n in d.live.get("data_notes") or []]
    if d.phase == "post":
        bullets.append("赛后更新是把本场数据按出场分钟并入长期值的简单加权，不是统计意义上的后验估计；重新同步全量数据后应以重新计算的结果为准。")
    text = "下面是使用这份报告前需要知道的数据边界。"
    return _item("director.data_trust", "数据能信到什么程度", text, _ev("teams.*.matches_with_xg", **nums), bullets, see="appendix")


def _dir_live_policy(d: _Doc) -> Optional[Dict[str, Any]]:
    gaps = _gaps(d)
    if not gaps:
        return None
    under = [r for r in gaps if r["delta"] <= -DELIVERY_GAP]
    over = [r for r in gaps if r["delta"] >= DELIVERY_GAP][::-1]
    bullets = [_gap_line(d, r) for r in under] + [_gap_line(d, r) for r in over]
    text = (
        f"半场时 {len(under)} 人的评分明显低于赛前预期，{len(over)} 人明显高于预期。"
        "半场评分只覆盖45分钟，赛前预期是按全场比赛的长期平均算的，两者不在同一把尺子上，所以“低于预期”的人数天然偏多，不能当作表现下滑的证据。"
        "长期评分在赛中不会改动，也不应据此调整对球员的评价，等赛后数据确认再看。"
    )
    return _item(
        "director.live_policy",
        "半场表现不改写长期评价",
        text,
        _ev("players[*].metrics.rating_avg_15m", compared=len(gaps), over=len(over), under=len(under)),
        bullets,
        see="players",
    )


def _dir_live_load(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    lines, flagged, total = _projection_lines(d)
    unavailable = _unavailable_lines(d, d.live.get("unavailable") or {})
    bullets = list(lines)
    if unavailable:
        bullets.append(f"本场缺阵 {len(unavailable)} 人：")
        bullets += unavailable
    text = (
        f"{total} 名首发里有 {flagged} 人踢满全场后近14天负荷会进入黄灯或红灯区间，后续赛程的轮换需要提前安排。"
        f"两队本场共有 {len(unavailable)} 人缺阵。"
    )
    return _item(
        "director.live_load",
        "负荷与人员",
        text,
        _ev("sections.2c_live_state", starters=total, flagged=flagged, unavailable=len(unavailable)),
        bullets,
        see="match",
    )


def _dir_bench_assets(d: _Doc) -> Optional[Dict[str, Any]]:
    if not d.live.get("available"):
        return None
    bullets = []
    total = small = 0
    for side in ("home", "away"):
        for b in (d.live.get("bench") or {}).get(side) or []:
            total += 1
            mins = b.get("pre_window_mins")
            if is_number(mins) and mins < 270:
                small += 1
                rating = f"平均评分 {_f(b.get('pre_rating_avg_15m'))}" if is_number(b.get("pre_rating_avg_15m")) else "没有可信的评分"
                bullets.append(f"{b.get('player_name')}（{d.name(side)}，{line_label(b.get('line'))}）：近期只出场 {int(mins)} 分钟，{rating}。")
    no_data = sum(len(((d.live.get("bench_coverage") or {}).get(side) or {}).get("without_long_data") or []) for side in ("home", "away"))
    text = (
        f"两队板凳上有长期数据的球员共 {total} 人，其中 {small} 人近期出场不足270分钟。他们如果登场，表现只能当作观察线索。"
        + (f"另有 {no_data} 名替补没有任何长期数据，没有列出。" if no_data else "")
    )
    return _item("director.bench_assets", "板凳上的小样本球员", text, _ev("sections.2c_live_state.bench", bench=total, small_sample=small), bullets, see="match")


def _dir_long_updates(d: _Doc) -> Optional[Dict[str, Any]]:
    rows = [r for r in d.board if is_number(r.get("delta"))]
    if not rows:
        return None
    ups = sorted((r for r in rows if r["delta"] > 0), key=lambda r: -r["delta"])
    downs = sorted((r for r in rows if r["delta"] < 0), key=lambda r: r["delta"])
    by_name = {c.get("player_name"): c for _, c in d.everyone()}
    small_n = 0

    def _line(r: Dict[str, Any]) -> str:
        nonlocal small_n
        side = d.side_of(r.get("team_key"))
        card = by_name.get(r.get("player_name")) or {}
        small = ""
        if card and card.get("sample_tier") != "core":
            small_n += 1
            small = f"赛前样本只有 {int(card.get('window_mins') or 0)} 分钟，变动大是因为底数小。"
        return (
            f"{r.get('player_name')}（{d.name(side)}，{line_label(r.get('line'))}）：长期评分 {_f(r.get('long'))} 变为 {_f(r.get('updated_long'))}"
            f"（{_f(r['delta'], signed=True)}），本场评分 {_f(r.get('actual'))}，赛前预期 {_f(r.get('expected'))}。{small}"
        )

    bullets = [f"上调 {len(ups)} 人："] + [_line(r) for r in ups] + [f"下调 {len(downs)} 人："] + [_line(r) for r in downs]
    biggest = max(abs(r["delta"]) for r in rows)
    text = (
        f"把本场评分按出场分钟并入长期评分后，{len(rows)} 名球员的长期评分变动达到0.01，变动最大的一人是 {_f(biggest)} 分，"
        f"其中 {small_n} 人是小样本球员。这是算术上的加权平均，不是重新评估，也不是统计意义上的后验估计；"
        "一场比赛不足以改变对球员的评价。本场出场不足45分钟的球员按平均评分的定义不计入，长期评分不变；吃红牌的评分照常并入。"
    )
    return _item(
        "director.long_updates",
        "长期评分的算术更新",
        text,
        _ev("sections.5b_updated_long_board", adjusted=len(rows), up=len(ups), down=len(downs), max_abs_delta=biggest),
        bullets,
        see="board",
    )


def _dir_events(d: _Doc) -> Optional[Dict[str, Any]]:
    bullets = []
    goals = d.story.get("goals") or []
    for g in goals:
        side = "home" if g.get("is_home") else "away"
        bullets.append(f"进球：{g.get('player')}（{d.name(side)}），第 {g.get('minute_label') or g.get('minute')} 分钟。")
    reds = [c for c in d.story.get("cards") or [] if c.get("card") in ("Red", "YellowRed")]
    for c in reds:
        side = "home" if c.get("is_home") else "away"
        bullets.append(f"红牌：{c.get('player')}（{d.name(side)}），第 {c.get('minute_label') or c.get('minute')} 分钟。是否停赛以官方通报为准。")
    potm = d.story.get("player_of_the_match") or {}
    if potm.get("player_name"):
        bullets.append(f"数据商评出的全场最佳：{potm.get('player_name')}（{d.team_label(potm.get('team_name'))}）。")
    unavailable = _unavailable_lines(d, d.story.get("unavailable") or {})
    if unavailable:
        bullets.append(f"本场缺阵 {len(unavailable)} 人：")
        bullets += unavailable
    if not bullets:
        return None
    text = "本场与球员资产直接相关的事件。"
    return _item(
        "director.events",
        "资产相关事件",
        text,
        _ev("sections.2b_match_story", goals=len(goals), reds=len(reds), unavailable=len(unavailable)),
        bullets,
        see="match",
    )


def _dir_model_review(d: _Doc) -> Optional[Dict[str, Any]]:
    audit = d.appendix.get("audit_summary") or {}
    rules = audit.get("scoring_rules_excerpt") or {}
    pre = rules.get("pre_match_model_2_dual_engine") or {}
    ht = rules.get("ht_model_b_bayesian_posterior") or {}
    if not is_number(pre.get("p_actual_outcome_pct")):
        return None
    text = (
        f"赛前模型给实际赛果的概率是 {_f(pre['p_actual_outcome_pct'], 1)}%"
        + (f"（布莱尔分数 {_f(pre.get('brier_score'), 4)}，越低越准）" if is_number(pre.get("brier_score")) else "")
        + "。"
    )
    if is_number(ht.get("p_actual_outcome_pct")):
        text += f"半场时的推演给实际赛果的概率是 {_f(ht['p_actual_outcome_pct'], 1)}%。"
    text += "单场比赛不足以评价模型好坏，需要多场累计。"
    bullets = []
    for row in _xg_drift_rows(d):
        bullets.append(
            f"{row['team']}上半场预期进球：半场时的临时数据是 {_f(row['live'])}，赛后数据商修正为 {_f(row['post'])}"
            f"（{_f(row['post'] - row['live'], signed=True)}）。"
        )
    if bullets:
        bullets.append("这说明赛中数据确实会被事后修正，赛中报告只能当临时参考。")
    return _item(
        "director.model_review",
        "模型与数据复盘",
        text,
        _ev("appendix.audit_summary", pre_p_actual_pct=pre.get("p_actual_outcome_pct"), ht_p_actual_pct=ht.get("p_actual_outcome_pct")),
        bullets,
        see="appendix",
    )


def _xg_drift_rows(d: _Doc) -> List[Dict[str, Any]]:
    """Half-time vs post-match first-half xG per team, matched by team token in the audit keys."""
    drift = (d.appendix.get("audit_summary") or {}).get("opta_live_vs_post_xg_drift") or {}
    rows = []
    for side in ("home", "away"):
        team = d.teams[side]
        tokens = {str(team.get("team_key") or "").lower(), str(team.get("team_name") or "").lower().replace(" ", "_")}
        for key, live in drift.items():
            if not key.endswith("_1h_live_xg") or not is_number(live):
                continue
            prefix = key[: -len("_1h_live_xg")]
            post = drift.get(f"{prefix}_1h_post_audit_xg")
            if is_number(post) and any(prefix and prefix in t for t in tokens):
                rows.append({"side": side, "team": d.name(side), "live": float(live), "post": float(post)})
    return rows


def _dir_post_delivery(d: _Doc) -> Optional[Dict[str, Any]]:
    gaps = _gaps(d)
    if not gaps:
        return None
    under = [r for r in gaps if r["delta"] <= -DELIVERY_GAP]
    over = [r for r in gaps if r["delta"] >= DELIVERY_GAP][::-1]
    bullets = [f"高于预期 {len(over)} 人："] + [_gap_line(d, r) for r in over]
    bullets += [f"低于预期 {len(under)} 人："] + [_gap_line(d, r) for r in under]
    text = (
        f"{len(gaps)} 名有本场评分的球员里，{len(over)} 人明显高于赛前预期，{len(under)} 人明显低于预期。"
        "单场偏差是噪声和状态的混合，要连续多场同向才值得调整对球员的评价。"
    )
    return _item(
        "director.delivery",
        "单场兑现与预期的差距",
        text,
        _ev("players[*].metrics.rating_avg_15m", compared=len(gaps), over=len(over), under=len(under)),
        bullets,
        see="players",
    )


def _director_items(d: _Doc) -> List[Optional[Dict[str, Any]]]:
    if d.phase == "live":
        return [
            _dir_live_policy(d),
            _dir_live_load(d),
            _dir_bench_assets(d),
            _dir_core_assets(d),
            _dir_risks(d),
            _dir_data_trust(d),
            _release_item(d, "director.release"),
        ]
    if d.phase == "post":
        return [
            _dir_long_updates(d),
            _dir_post_delivery(d),
            _dir_events(d),
            _dir_model_review(d),
            _dir_core_assets(d),
            _dir_risks(d),
            _dir_data_trust(d),
            _release_item(d, "director.release"),
        ]
    return [
        _dir_core_assets(d),
        _dir_hidden_value(d),
        _dir_risks(d),
        _dir_depth(d),
        _dir_watch(d),
        _dir_data_trust(d),
        _release_item(d, "director.release"),
    ]


# ------------------------------------------------------------------ player notes


def _match_events(d: _Doc, name: Any) -> str:
    """What the match record says about this player: role, substitution, goals, cards."""
    story = d.story
    if not story:
        return ""
    parts: List[str] = []
    came_on = next((s for s in story.get("substitutions") or [] if s.get("player_in") == name), None)
    went_off = next((s for s in story.get("substitutions") or [] if s.get("player_out") == name), None)
    if came_on:
        parts.append(f"第 {came_on.get('minute')} 分钟替补上场")
    elif name in (story.get("home_starters") or []) or name in (story.get("away_starters") or []):
        parts.append("首发")
    if went_off:
        parts.append(f"第 {went_off.get('minute')} 分钟被换下" + ("（数据商标记为因伤）" if went_off.get("injured_out") else ""))
    for g in story.get("goals") or []:
        if g.get("player") == name:
            parts.append(f"第 {g.get('minute_label') or g.get('minute')} 分钟进球")
    for c in story.get("cards") or []:
        if c.get("player") == name:
            label = "直接红牌" if c.get("card") == "Red" else CARD_LABELS.get(str(c.get("card")), "罚牌")
            parts.append(f"第 {c.get('minute_label') or c.get('minute')} 分钟{label}")
    return "本场：" + "，".join(parts) + "。" if parts else ""


def _match_sentence(d: _Doc, card: Dict[str, Any]) -> str:
    if d.phase not in ("live", "post"):
        return ""
    a, e = _rating(card, "actual"), _rating(card, "expected")
    if d.phase == "live":
        if a is None:
            return "半场没有评分数据。"
        # A 45-minute rating and a full-match average are different scales: state both, judge neither.
        return f"半场评分 {_f(a)}（只覆盖45分钟，不宜和长期平均直接比）。"
    events = _match_events(d, card.get("player_name"))
    if a is None:
        return events + "本场没有评分数据。"
    if e is None:
        return events + f"本场评分 {_f(a)}。"
    delta = a - e
    if delta >= DELIVERY_GAP:
        return events + f"本场评分 {_f(a)}，高于赛前预期的 {_f(e)}。"
    if delta <= -DELIVERY_GAP:
        return events + f"本场评分 {_f(a)}，低于赛前预期的 {_f(e)}。"
    return events + f"本场评分 {_f(a)}，和赛前预期的 {_f(e)} 接近。"


def _keeper_sentence(card: Dict[str, Any]) -> str:
    gp = _mv(card, "gk_goals_prevented")
    if gp is None:
        return ""
    if gp > 0:
        return f"扑救贡献累计 {_f(gp, signed=True)}：按对手射正质量算，少丢了 {_f(gp)} 球。"
    if gp < 0:
        return f"扑救贡献累计 {_f(gp, signed=True)}：按对手射正质量算，多丢了 {_f(abs(gp))} 球。"
    return "扑救贡献累计为零：丢球数和对手射正质量相符。"


def _fan_note(d: _Doc, card: Dict[str, Any], profile: Dict[str, Any]) -> str:
    phase = d.phase
    r = _rating(card)
    parts = [f"平均评分 {_f(r)}，属于{rating_band(r)}。" if r is not None else "近期没有可信的评分数据。"]
    if card.get("line") == "GK":
        # Keepers have too few skill axes for a "best/lowest" comparison to mean anything.
        parts.append(_keeper_sentence(card))
        if _injured(card):
            parts.append(f"目前带伤病标签「{injury_label(card.get('current_tm_injury'))}」，能否出场待确认。")
        if card.get("sample_tier") != "core":
            parts.append("近期出场时间少，这些数据只能当参考。")
        parts.append(_match_sentence(d, card))
        return "".join(p for p in parts if p)
    if profile["strengths"]:
        parts.append("特点：" + "、".join(AXIS_PHRASES.get(k, (lab, lab))[0] for lab, k, _ in profile["strengths"]) + "。")
    if profile["weaknesses"]:
        parts.append("相对的短板：" + "、".join(AXIS_PHRASES.get(k, (lab, lab))[1] for lab, k, _ in profile["weaknesses"]) + "。")
    if not profile["strengths"] and not profile["weaknesses"]:
        parts.append("各项数据比较均衡，没有特别突出或特别弱的一项。")
    if _injured(card):
        parts.append(f"目前带伤病标签「{injury_label(card.get('current_tm_injury'))}」，能否出场待确认。")
    if card.get("sample_tier") != "core":
        parts.append("近期出场时间少，这些数据只能当参考。")
    parts.append(_match_sentence(d, card))
    return "".join(p for p in parts if p)


def _coach_note(d: _Doc, card: Dict[str, Any], profile: Dict[str, Any]) -> str:
    phase = d.phase
    parts = []
    load, mins = card.get("load_light_14d"), int(card.get("mins_14d") or 0)
    # The load light is computed before kickoff and does not include this match.
    pre = "赛前" if phase in ("live", "post") else ""
    if load in ("AMBER_WATCH", "RED_HIGH_RISK"):
        parts.append(f"{pre}体能{load_label(load)}（近14天出场 {mins} 分钟），需要控制出场时间。")
    elif load == "GREEN_OK":
        parts.append(f"{pre}体能负荷正常（近14天出场 {mins} 分钟）。")
    else:
        parts.append(f"{pre}近14天没有出场记录。")
    if _injured(card):
        parts.append(f"带伤病标签「{injury_label(card.get('current_tm_injury'))}」，先确认能否出场。")
    long_r, exp_r = _rating(card), _rating(card, "expected")
    if long_r is not None and exp_r is not None and exp_r < long_r - 1e-9:
        parts.append(f"本场预期评分由 {_f(long_r)} 下调到 {_f(exp_r)}。")
    if card.get("line") == "GK":
        parts.append(_keeper_sentence(card))
    if profile["strengths"]:
        parts.append("可以依靠：" + "、".join(AXIS_PHRASES.get(k, (lab, lab))[0] for lab, k, _ in profile["strengths"]) + "。")
    if profile["weaknesses"]:
        parts.append("要留意的短板：" + "、".join(AXIS_PHRASES.get(k, (lab, lab))[1] for lab, k, _ in profile["weaknesses"]) + "。")
    if not profile["strengths"] and not profile["weaknesses"] and card.get("line") != "GK":
        best = profile["best"]
        parts.append(
            "雷达图上没有达到强项或短板分数线的项目"
            + (f"，相对最高的是{best[0]}。" if best else "。")
        )
    cv = _mv(card, "consistency_cv")
    if cv is not None and cv >= VOLATILITY_CV:
        parts.append(f"发挥起伏偏大（评分波动率 {_f(cv, 3)}）。")
    on_off = _mv(card, "on_off_npxg_diff_p90")
    if on_off is not None and abs(on_off) >= SYSTEM_VALUE_ON_OFF and card.get("line") != "GK":
        parts.append(f"在场影响 {_f(on_off, signed=True)}（他在场时球队机会净差{'更高' if on_off > 0 else '更低'}，只是线索）。")
    if card.get("sample_tier") != "core":
        parts.append("近期样本不足270分钟，数据谨慎使用。")
    parts.append(_match_sentence(d, card))
    return "".join(p for p in parts if p)


def _director_note(d: _Doc, card: Dict[str, Any]) -> str:
    phase = d.phase
    conf = card.get("confidence")
    tier = TIER_LABELS.get(str(card.get("sample_tier")), "小样本")
    discount = "，赛中临时数据已打八五折" if phase == "live" and _rating(card, "actual") is not None else ""
    parts = [f"近期样本 {int(card.get('window_mins') or 0)} 分钟（{tier}），数据可信度{confidence_band(conf)}（{_f(conf)}{discount}）。"]
    if is_number(card.get("availability_squad_pct")):
        parts.append(f"大名单出勤率 {_f(card.get('availability_squad_pct'), 1)}%。")
    cv = _mv(card, "consistency_cv")
    if cv is None:
        parts.append("有评分的场次太少，算不出评分波动率。")
    else:
        parts.append(f"评分波动率 {_f(cv, 3)}，{'起伏偏大' if cv >= VOLATILITY_CV else '发挥稳定'}。")
    on_off = _mv(card, "on_off_npxg_diff_p90")
    if on_off is None:
        parts.append("在场或不在场的时间不足180分钟，算不出在场影响。")
    else:
        if abs(on_off) < 0.1:
            verdict = "有他没他差别不大"
        elif on_off > 0:
            verdict = "他在场时球队的机会净差更高"
        else:
            verdict = "他在场时球队的机会净差更低"
        parts.append(f"在场影响 {_f(on_off, signed=True)}：{verdict}。")
    if _injured(card):
        parts.append(f"带伤病标签「{injury_label(card.get('current_tm_injury'))}」。")
    if phase == "post":
        long_r, upd = _rating(card), _rating(card, "updated_long")
        if long_r is not None and upd is not None and abs(upd - long_r) < 0.005:
            parts.append(f"本场之后长期评分仍是 {_f(long_r)}（出场不足45分钟不计入平均评分，或变动不到0.01）。")
        elif long_r is not None and upd is not None:
            parts.append(f"本场之后长期评分由 {_f(long_r)} 调整为 {_f(upd)}（{_f(upd - long_r, signed=True)}）。")
        elif _rating(card, "actual") is None:
            parts.append("本场没有评分，长期评分不作调整。")
    return "".join(p for p in parts if p)


def build_player_notes(doc: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    d = _Doc(doc)
    notes: Dict[str, Dict[str, str]] = {}
    for _, card in d.everyone():
        profile = radar_profile(d.radars, card)
        notes[f"{card.get('team_key')}:{card.get('player_name')}"] = {
            "fan": _fan_note(d, card, profile),
            "coach": _coach_note(d, card, profile),
            "director": _director_note(d, card),
        }
    return notes


def build_audience_views(doc: Dict[str, Any]) -> Dict[str, Any]:
    d = _Doc(doc)
    builders = {"fan": _fan_items, "coach": _coach_items, "director": _director_items}
    views: Dict[str, Any] = {}
    for aud in AUDIENCES:
        views[aud] = {
            "label": AUDIENCE_LABELS[aud],
            "question": AUDIENCE_QUESTIONS[aud],
            "items": [it for it in builders[aud](d) if it],
        }
    return views


# Shared with the report view so both layers resolve names and sections the same way.
DocView = _Doc
