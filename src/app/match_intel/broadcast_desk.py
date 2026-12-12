"""Pre-Match 8-Step Human-Readable Broadcast Desk & Frozen Prediction Ledger builder.

Design rules:
  - Zero math recomputation: consumes Engine Facade outputs & tactical_patterns_view only.
  - Natural football broadcaster Chinese: zero AI buzzwords, zero raw enum leaks,
    zero Gate-20 jargon or Gate-21 fake optical units, zero '-0.0' artifacts.
  - Strict Gate-10 boundary: verified_intel notes are NEVER injected into engine math.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.app.match_intel.pattern_viewmodel import CHANNEL_ZH_MAP
from src.contracts.briefing_protocol import (
    BRIEFING_PROTOCOL_VERSION,
    IntelCategory,
    IntelConfidence,
    PreMatchPredictionLedger,
    ThresholdComparator,
    VerifiedIntelNote,
    WatchlistMetricSpec,
    WatchlistScope,
)

_STYLE_HUMAN_ZH: Dict[str, str] = {
    "POSSESSION_TERRITORIAL_CONTROL": "主导控球、压迫半场",
    "HIGH_INTENSITY_PRESS": "前场高位逼抢",
    "COMPACT_AGGRESSIVE_DUEL_BLOCK": "阵型紧凑、身体对抗硬朗",
    "LOW_BLOCK_COUNTER_ATTACK": "退守低位、抓反击空间",
    "BALANCED_TRANSITION": "攻守均衡、讲求转换效率",
}

_CLASH_HUMAN_ZH: Dict[str, str] = {
    "POSSESSION_VS_COMPACT_LOW_BLOCK": "我方围攻破密防，对手缩在后场抓反击",
    "POSSESSION_VS_HIGH_PRESS": "我方后场传控出球，硬碰对手高位抢逼围",
    "COUNTER_ATTACK_VS_POSSESSION": "对手主控球压上来，我方稳守抓身后快反",
    "BALANCED_TACTICAL_CLASH": "两边都能打出节奏，看临场执行与换人",
}

_POSTURE_HUMAN_ZH: Dict[str, str] = {
    "STRATEGIC_ROTATION_LIKELY": "大概率明显轮换留力",
    "MODERATE_ROTATION_WATCH": "预计小幅轮换（2-3个位置调整）",
    "FULL_STRENGTH": "大概率全主力出战",
}

_LINE_ZH: Dict[str, str] = {
    "GK": "门将",
    "DEF": "后卫",
    "MID": "中场",
    "FWD": "前锋",
}


def _sf(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return 0.0 if (f != f) else f
    except (TypeError, ValueError):
        return default


def _clean_zero(val: float, digits: int = 2) -> float:
    eps = 0.5 * (10.0 ** (-digits))
    return 0.0 if abs(val) < eps else round(val, digits)


def _fmt_signed(val: float, digits: int = 2) -> str:
    c = _clean_zero(val, digits)
    return f"{c:+.{digits}f}"


def _humanize_styles(codes: Sequence[str], fallback: str = "打法均衡") -> str:
    cset = set(codes)
    if "LOW_BLOCK_COUNTER_ATTACK" in cset and "HIGH_INTENSITY_PRESS" in cset:
        return "退守中低位、局部凶狠围抢打反击"
    labels = [_STYLE_HUMAN_ZH[c] for c in codes if c in _STYLE_HUMAN_ZH]
    return "、".join(labels[:2]) if labels else fallback


def _build_coach_card(coach: Mapping[str, Any], team_label: str, env_side: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    name = str(coach.get("coach_name") or "主教练")
    form = str(coach.get("primary_formation") or "—")
    alt_forms = [str(f) for f in (coach.get("secondary_formations") or []) if f and str(f) != form][:2]
    sv = coach.get("style_vector") or {}
    poss = _clean_zero(_sf(sv.get("avg_possession_pct"), 50.0), 1)
    tilt = _clean_zero(_sf(sv.get("avg_half_pitch_tilt"), 0.50) * 100.0, 1)
    ppda = _clean_zero(_sf(sv.get("avg_proxy_ppda"), 10.0), 1)
    styles_zh = _humanize_styles(coach.get("style_codes") or ())
    sub_hab = coach.get("substitution_habits") or {}
    first_sub = sub_hab.get("median_first_sub_min")
    sub_str = f"通常第 {int(round(_sf(first_sub)))} 分钟左右首次换人" if first_sub else "换人时机视比分弹性调整"

    cup_rot = (env_side or {}).get("historical_cup_rotation") or {}
    rot_note = ""
    if cup_rot.get("available") and _sf(cup_rot.get("cup_rotation_delta")) >= 0.18:
        delta_pct = int(round(_sf(cup_rot.get("cup_rotation_delta")) * 100))
        rot_note = f"；踢杯赛轮换幅度大（主力留用比联赛少约 {delta_pct}%）"

    summary = f"{name} 习惯摆 {form}，球风偏向{styles_zh}（场均控球 {poss:.1f}%、前场压制 {tilt:.1f}%）；{sub_str}{rot_note}。"
    return {
        "team_name": team_label,
        "coach_name": name,
        "primary_formation": form,
        "secondary_formations": alt_forms,
        "style_summary": styles_zh,
        "avg_possession_pct": poss,
        "avg_tilt_pct": tilt,
        "avg_ppda": ppda,
        "sub_habit_note": sub_str,
        "one_line_takeaway": summary,
    }


def _build_player_style_highlights(
    our_team_name: str,
    opp_team_name: str,
    player_dossier: Mapping[str, Any],
    opp_profile: Mapping[str, Any],
    projected_xi: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize key player archetypes for both teams in crisp broadcaster cards."""
    xi_ids = {int(r["player_id"]) for r in projected_xi if r.get("player_id") is not None}
    all_p = [p for p in (player_dossier.get("all_players") or []) if not p.get("is_unavailable")]
    starters = [p for p in all_p if p.get("player_id") in xi_ids] or [p for p in all_p if p.get("projected_role_status") == "PROJECTED_STARTER"]

    our_cards: List[Dict[str, Any]] = []
    used: set[str] = set()

    def _add_card(role_tag: str, p: Optional[Mapping[str, Any]], blurb: str) -> None:
        if not p:
            return
        nm = str(p.get("player_name") or "")
        if not nm or nm in used:
            return
        used.add(nm)
        our_cards.append(
            {
                "role_tag": role_tag,
                "player_name": nm,
                "line_zh": _LINE_ZH.get(str(p.get("line") or ""), str(p.get("line") or "")),
                "blurb": blurb,
            }
        )

    # 1. Top finisher
    att_pool = sorted(starters, key=lambda x: _sf(x.get("exp_xg")), reverse=True)
    if att_pool:
        p0 = att_pool[0]
        _add_card("头号终结点", p0, f"本场预计拿 {_clean_zero(_sf(p0.get('exp_xg')), 2):.2f} 球机会，门前最具杀伤力")

    # 2. Top playmaker / engine
    cre_pool = sorted([p for p in starters if str(p.get("player_name")) not in used], key=lambda x: (_sf(x.get("exp_xa")) + _sf(x.get("exp_rating")) * 0.05), reverse=True)
    if cre_pool:
        p1 = cre_pool[0]
        _add_card("进攻发起与串联", p1, f"预计送出 {_clean_zero(_sf(p1.get('exp_xa')), 2):.2f} 助攻机会，负责把球向前输送")

    # 3. Defensive anchor
    def_pool = sorted([p for p in starters if str(p.get("line")) == "DEF" and str(p.get("player_name")) not in used], key=lambda x: _sf(x.get("exp_rating")), reverse=True)
    if def_pool:
        p2 = def_pool[0]
        _add_card("后防定海神针", p2, f"预计评分 {_clean_zero(_sf(p2.get('exp_rating')), 2):.2f}，正面防空和补位最稳")

    # 4. Goalkeeper
    gk_pool = [p for p in starters if str(p.get("line")) == "GK"]
    if gk_pool:
        pg = gk_pool[0]
        _add_card("门线最后一道闸", pg, f"预计面对高危射正 {_clean_zero(_sf(pg.get('exp_xgot_faced')), 2):.2f} 球，脚下与扑救是下限保障")

    # 5. Watch-out / state alert (non-load decline or heavy load starter)
    risk_pool = [
        p for p in starters
        if str(p.get("player_name")) not in used
        and (
            str(p.get("ml_quadrant") or "") in ("Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE", "Q2_OVERLOAD_RISK")
            or _sf(p.get("mins_14d")) >= 225
        )
    ]
    if risk_pool:
        pr = risk_pool[0]
        q_code = str(pr.get("ml_quadrant") or "")
        hint = "近期非负荷性状态偏沉，开场看他前两次对抗" if q_code == "Q4_NON_LOAD_DECLINE" else "近两周连轴转消耗不小，60分钟后需留意跑动掉速"
        _add_card("需要盯紧的隐患点", pr, hint)

    # Opponent player style summary (supports structured dict from opponent_profiler AND list fallback)
    opp_cards: List[Dict[str, Any]] = []
    opp_used: set[str] = set()
    raw_kp = opp_profile.get("key_players")
    opp_entries: List[Tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_kp, Mapping):
        for role_lbl, grp_key in (
            ("头号火力点", "top_attackers"),
            ("进攻发动机", "top_creators"),
            ("后防核心", "defensive_anchors"),
        ):
            for item in (raw_kp.get(grp_key) or [])[:2]:
                if isinstance(item, Mapping):
                    opp_entries.append((role_lbl, item))
        gk_item = raw_kp.get("goalkeeper")
        if isinstance(gk_item, Mapping) and gk_item.get("player_name"):
            opp_entries.append(("主力门将", gk_item))
        elif isinstance(gk_item, Sequence):
            for item in gk_item[:1]:
                if isinstance(item, Mapping):
                    opp_entries.append(("主力门将", item))
    elif isinstance(raw_kp, Sequence):
        for item in raw_kp[:4]:
            if isinstance(item, Mapping):
                opp_entries.append((str(item.get("tag") or item.get("role_label") or "核心球员"), item))

    for role_lbl, op in opp_entries:
        nm = str(op.get("player_name") or "").strip()
        if not nm or nm in opp_used:
            continue
        opp_used.add(nm)
        stat_str = str(op.get("summary") or "").strip()
        if not stat_str:
            g_v = _sf(op.get("goals"))
            a_v = _sf(op.get("assists"))
            xg_v = _sf(op.get("xg_p90") or op.get("xg"))
            cc_v = _sf(op.get("chances_created_p90"))
            def_v = _sf(op.get("def_actions_p90"))
            rt = _sf(op.get("avg_rating") or op.get("rating_avg") or op.get("rating"))
            parts = []
            if rt > 0:
                parts.append(f"近场均分 {rt:.2f}")
            if g_v > 0 or a_v > 0:
                parts.append(f"{int(g_v)}球{int(a_v)}助")
            if role_lbl == "进攻发动机" and cc_v >= 0.8:
                parts.append(f"每90分钟创造 {cc_v:.1f} 次机会")
            elif role_lbl == "后防核心" and def_v >= 1.5:
                parts.append(f"每90分钟 {def_v:.1f} 次抢断解围")
            elif xg_v >= 0.12:
                parts.append(f"每90分钟拿 {xg_v:.2f} 球机会")
            stat_str = "，".join(parts) if parts else "对手本场重点依靠点"
        opp_cards.append({"role_tag": role_lbl, "player_name": nm, "blurb": stat_str})
        if len(opp_cards) >= 4:
            break

    return {
        "our_team": our_team_name,
        "opp_team": opp_team_name,
        "our_highlights": our_cards[:5],
        "opp_highlights": opp_cards[:4],
    }


def _build_schedule_story(
    fixture: Mapping[str, Any],
    engine2: Mapping[str, Any],
    our_env: Mapping[str, Any],
) -> Dict[str, Any]:
    up = engine2.get("upcoming_schedule") or {}
    rest_h = up.get("rest_hours_before_next_match") or up.get("rest_hours_since_last_match")
    rest_diff = up.get("rest_diff_vs_opponent_hours")
    next_7d = our_env.get("next_fixture_7d") or {}
    rot_prop = _sf(our_env.get("rotation_propensity"), 0.0)
    posture = str(our_env.get("strategic_posture") or "FULL_STRENGTH")
    stakes_det = our_env.get("domestic_stakes_detail") or our_env.get("current_stakes_detail") or {}

    bullets: List[str] = []
    if rest_h is not None:
        r_h = _clean_zero(_sf(rest_h), 1)
        if rest_diff is not None:
            rd = _clean_zero(_sf(rest_diff), 1)
            diff_txt = f"比对手多歇 {abs(rd):.1f} 小时" if rd > 2 else (f"比对手少歇 {abs(rd):.1f} 小时" if rd < -2 else "两边休息时间差不多")
            bullets.append(f"体能窗口：距上一场间隔 {r_h:.1f} 小时（{diff_txt}）。")
        else:
            bullets.append(f"体能窗口：距上一场间隔 {r_h:.1f} 小时。")

    if next_7d and next_7d.get("opponent_name"):
        hrs_after = _clean_zero(_sf(next_7d.get("hours_after_target")), 1)
        nxt_opp = str(next_7d.get("opponent_name"))
        nxt_venue = "主场" if next_7d.get("is_home") else "客场"
        nxt_comp = str(next_7d.get("competition_name") or "联赛")
        strong_tag = "强敌" if next_7d.get("next_opp_strong") else "对手"
        if hrs_after <= 96.0 or rot_prop >= 0.30:
            bullets.append(f"后顾之忧：打完这场仅 {hrs_after:.1f} 小时就要{nxt_venue}踢 {nxt_comp} {strong_tag} {nxt_opp}，教练组势必权衡留力。")
        else:
            days_after = max(4, int(round(hrs_after / 24.0)))
            bullets.append(f"下轮衔接：约 {days_after} 天后{nxt_venue}对阵 {nxt_comp} 对手 {nxt_opp}，恢复窗口充裕，本场无需刻意留力。")

    if stakes_det and stakes_det.get("rank_idx"):
        rk = int(stakes_det["rank_idx"])
        pts = int(stakes_det.get("pts") or 0)
        comp_n = str(stakes_det.get("competition_name") or "联赛")
        bullets.append(f"战意背景：当前 {comp_n} 排第 {rk}（{pts} 分），主线重心依然咬得很紧。")

    posture_zh = _POSTURE_HUMAN_ZH.get(posture, "按常规节奏排兵")
    bullets.append(f"轮换判断：{posture_zh}（轮换倾向 {int(round(rot_prop * 100))}%）。")

    return {
        "competition": str(fixture.get("competition") or "—"),
        "kickoff_utc": fixture.get("kickoff_utc"),
        "venue_label": str(fixture.get("venue_label") or ("主场" if fixture.get("is_home", True) else "客场")),
        "rest_hours": _clean_zero(_sf(rest_h), 1) if rest_h is not None else None,
        "rest_diff_hours": _clean_zero(_sf(rest_diff), 1) if rest_diff is not None else None,
        "next_fixture_7d": next_7d if next_7d else None,
        "rotation_propensity": round(rot_prop, 3),
        "strategic_posture": posture,
        "posture_zh": posture_zh,
        "bullets": bullets[:4],
    }


def _infer_intel_impact_direction(summary: str, raw_dir: Optional[str] = None) -> Tuple[str, Tuple[str, ...]]:
    if raw_dir and str(raw_dir).strip().upper() in (
        "OUR_ATT_UP",
        "OUR_DEF_RISK",
        "OPP_ROTATION",
        "OPP_MORALE_RISK",
        "HIGH_INTENSITY_OPENING",
        "NEUTRAL",
    ):
        d = str(raw_dir).strip().upper()
    else:
        s = summary.lower()
        if any(k in s for k in ("更衣室", "矛盾", "内忧外患", "离队", "转会", "下课", "不满", "内讧")):
            d = "OPP_MORALE_RISK"
        elif any(k in s for k in ("留力", "保级", "轮换", "替补", "雪藏")):
            d = "OPP_ROTATION"
        elif any(k in s for k in ("球迷", "客场远征", "第一次", "首度", "老东家", "德比", "复仇")):
            d = "HIGH_INTENSITY_OPENING"
        elif any(k in s for k in ("伤缺", "停赛", "缺阵", "伤退")):
            d = "OUR_DEF_RISK"
        else:
            d = "NEUTRAL"

    metric_map = {
        "OPP_MORALE_RISK": ("shots", "shots_on_target", "dribbled_past", "errors_led_shot"),
        "OPP_ROTATION": ("shots", "shots_on_target", "key_passes"),
        "HIGH_INTENSITY_OPENING": ("tackles_won", "possession_lost", "misplaced_passes"),
        "OUR_DEF_RISK": ("dribbled_past", "errors_led_shot", "tackles_won"),
        "OUR_ATT_UP": ("shots", "shots_on_target", "assists"),
        "NEUTRAL": (),
    }
    return d, metric_map.get(d, ())


def _normalize_verified_intel(raw_items: Optional[Sequence[Mapping[str, Any]]]) -> List[VerifiedIntelNote]:
    notes: List[VerifiedIntelNote] = []
    for item in (raw_items or ()):
        if not isinstance(item, Mapping):
            continue
        summary = str(item.get("summary") or "").strip()
        if not summary:
            continue
        imp_dir, aff_m = _infer_intel_impact_direction(summary, item.get("impact_direction"))
        custom_aff = tuple(str(x) for x in (item.get("affected_metrics") or ()) if x)
        notes.append(
            VerifiedIntelNote(
                summary=summary,
                source=str(item.get("source") or "已确认公开消息").strip(),
                category=str(item.get("category") or IntelCategory.OTHER.value).upper(),
                confidence=str(item.get("confidence") or IntelConfidence.CREDIBLE.value).upper(),
                verified_utc=str(item.get("verified_utc")) if item.get("verified_utc") else None,
                affected_player_ids=tuple(int(x) for x in (item.get("affected_player_ids") or ()) if str(x).isdigit()),
                impact_direction=imp_dir,
                affected_metrics=custom_aff if custom_aff else aff_m,
                model_injected=False,
            )
        )
    return notes


_IMPACT_HINT_ZH: Dict[str, Tuple[str, str]] = {
    "OPP_MORALE_RISK": ("对手更衣室/军心承压，一旦先丢球防线专注度易松动", "我方射门与射正可能高于常规预期，对手防守失误与被突破风险走高"),
    "OPP_ROTATION": ("对手受联赛重心或保级牵扯，客场存在留力可能", "我方围攻射门与关键传球上限打开，但对手缩防时前30分钟破僵很关键"),
    "HIGH_INTENSITY_OPENING": ("情绪拉满（首度交锋/客迷声势/旧主恩怨），开局肾上腺素上头", "前20分钟抢断、拼抢与误传密度偏高，60分钟后体能与阵型容易拉开"),
    "OUR_DEF_RISK": ("我方关键位置人员变动或磨合受限", "防线协防与后场出球承压，需紧盯误传、被抢断与防守失误"),
    "OUR_ATT_UP": ("前场利好消息提振进攻端情绪与配合默契", "禁区内射门转化与关键传球有望超出均值"),
    "NEUTRAL": ("场外背景补充，视开场15分钟实际强度动态观察", "暂不预判单边数据偏移，重点对照开场抢断与压制走势"),
}


def _build_news_lead_and_media_overlay(
    *,
    our_name: str,
    opp_name: str,
    fixture: Mapping[str, Any],
    story_facts: Mapping[str, Any],
    our_coach: Mapping[str, Any],
    opp_coach: Mapping[str, Any],
    intel_notes: Sequence[VerifiedIntelNote],
    rot_prop: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Craft a vivid, 100% factual sports-news broadcast opening + media data-impact hints."""
    sf = story_facts or {}
    is_home = bool(fixture.get("is_home", True))
    comp = str(fixture.get("competition") or "焦点战")
    stadium = str(sf.get("home_stadium_name") or "主场")
    venue_phrase = f"坐镇{stadium}" if is_home else f"远征客场挑战 {opp_name}"

    our_f = sf.get("our_recent_form") or {}
    opp_f = sf.get("opp_recent_form") or {}
    our_st = (sf.get("our_standings") or {}).get("domestic") or {}
    opp_st = (sf.get("opp_standings") or {}).get("domestic") or {}
    opp_eu = (sf.get("opp_standings") or {}).get("european") or {}
    nxt = sf.get("next_fixture_7d") or {}
    comb_unavail = int(sf.get("combined_unavailable_count") or 0)
    our_unavail = int(sf.get("our_unavailable_count") or 0)
    opp_unavail = int(sf.get("opp_unavailable_count") or 0)

    # Dynamic sports-news headline (zero repeated stadium/opponent names, crisp spacing)
    if int(our_f.get("win_streak") or 0) >= 3:
        streak_tag = f"携 {int(our_f['win_streak'])} 连胜"
    elif int(our_f.get("unbeaten_streak") or 0) >= 4:
        streak_tag = f"近 {int(our_f['unbeaten_streak'])} 场不败"
    else:
        streak_tag = ""

    if is_home:
        lead_left = f"{our_name} {streak_tag}坐镇 {stadium}".replace("  ", " ")
        if sf.get("is_first_recorded_meeting"):
            lead_right = f"{opp_name} 近年首度上门踢馆"
        elif opp_st.get("in_relegation_zone"):
            lead_right = f"深陷降级区的 {opp_name} 客场硬扛"
        elif rot_prop >= 0.50 and nxt and nxt.get("opponent_name"):
            lead_right = f"72 小时后硬碰 {nxt['opponent_name']}，这场轮换暗战怎么打？"
        else:
            lead_right = f"{comp} 迎战 {opp_name}"
    else:
        lead_left = f"{our_name} {streak_tag}客战 {opp_name}".replace("  ", " ")
        if opp_st.get("in_relegation_zone"):
            lead_right = "保级队主场拼命抢分"
        elif rot_prop >= 0.50 and nxt and nxt.get("opponent_name"):
            lead_right = f"多线夹心下客场如何留力又拿分？"
        else:
            lead_right = f"{comp} 客场硬仗正面交锋"

    headline = f"{lead_left}！{lead_right}"

    # Paragraph 1: Stage, momentum & dramatic contrast
    p1_parts: List[str] = []
    if sf.get("is_first_recorded_meeting") and is_home:
        p1_parts.append(f"今夜的 {stadium} 迎来一场极具新鲜感的 {comp} 对决——{opp_name} 近年首度踏上这块草皮挑战 {our_name}。")
    elif is_home:
        p1_parts.append(f"这场 {comp} 焦点战，{our_name} 坐镇 {stadium}，迎来 {opp_name} 的正面考验。")
    else:
        p1_parts.append(f"这场 {comp} 客场硬仗，{our_name} 远征客场正面挑战 {opp_name}。")

    if our_f.get("available"):
        ws = int(our_f.get("win_streak") or 0)
        cs = int(our_f.get("clean_sheet_streak") or 0)
        if ws >= 3:
            cs_txt = f"、最近 {cs} 场全部零封对手" if cs >= 2 else ""
            p1_parts.append(f"{our_name} 近期势头正盛，各项赛事已经轰出 {ws} 连胜{cs_txt}，士气和防线信心都在高位。")
        else:
            p1_parts.append(f"{our_name} 近 {int(our_f.get('sample_n') or 5)} 场拿到 {int(our_f.get('wins') or 0)} 胜 {int(our_f.get('draws') or 0)} 平 {int(our_f.get('losses') or 0)} 负。")

    if opp_f.get("available") and opp_f.get("last_opponent"):
        lgf, lga = int(opp_f.get("last_goals_for") or 0), int(opp_f.get("last_goals_against") or 0)
        last_opp_n = str(opp_f.get("last_opponent"))
        if lgf > lga:
            p1_parts.append(f"反观 {opp_name}，别看他们在国内联赛举步维艰，上一场刚刚 {lgf}-{lga} 啃下 {last_opp_n}，正带着一股硬仗赢球的锐气而来。")
        elif lgf < lga:
            p1_parts.append(f"反观 {opp_name}，上一场 {lgf}-{lga} 输给 {last_opp_n} 后防线压力不小，这场想全身而退并不轻松。")

    # Paragraph 2: Real stakes, relegation/rotation tension, injury wave & verified media intel
    p2_parts: List[str] = []
    opp_dom_comp = str(opp_st.get("competition_name") or "联赛")
    is_non_domestic_opp = bool(opp_dom_comp and comp and opp_dom_comp.lower() != comp.lower())
    if opp_st.get("in_relegation_zone"):
        if is_non_domestic_opp:
            p2_parts.append(
                f"但现实算盘很残酷：{opp_name} 在 {opp_dom_comp} {opp_st.get('played', '')} 轮只拿到 {opp_st.get('pts', '')} 分，排在第 {opp_st.get('rank')} 位深陷降级区，"
                f"保级警报已经拉响，这场 {comp} 客场能投入多少主力体能要打个大大的问号。"
            )
        else:
            p2_parts.append(
                f"积分压力同样摆在眼前：{opp_name} 在 {opp_dom_comp} {opp_st.get('played', '')} 轮只拿到 {opp_st.get('pts', '')} 分，排在第 {opp_st.get('rank')} 位深陷降级区，这场抢分容错率极低。"
            )
    elif opp_st.get("rank"):
        p2_parts.append(f"{opp_name} 目前在 {opp_dom_comp} 排第 {opp_st.get('rank')}（{opp_st.get('pts')} 分）。")

    if nxt and nxt.get("opponent_name"):
        hrs = _clean_zero(_sf(nxt.get("hours_after_target")), 1)
        dom_comp_n = str(our_st.get("competition_name") or "联赛")
        our_rk_txt = f"（{dom_comp_n} 正排第 {our_st.get('rank')} 紧咬前列）" if our_st.get("rank") else ""
        coach_nm = str(our_coach.get("coach_name") or "主帅")
        if hrs <= 96.0 or rot_prop >= 0.30:
            if rot_prop >= 0.45:
                rot_tail = f"{coach_nm} 大概率借这场窗口明显轮换，把更多时间交给轮换与年轻班底。"
            else:
                rot_tail = f"{coach_nm} 预计会做 2-3 处针对性轮换，兼顾当下拿分与体能储备。"
            p2_parts.append(
                f"{our_name} 同样要算赛程账{our_rk_txt}：踢完这场仅仅 {hrs:.1f} 小时后就要{'客场' if not nxt.get('is_home') else '主场'}迎战 {nxt['opponent_name']}，{rot_tail}"
            )
        else:
            days_nxt = max(4, int(round(hrs / 24.0)))
            p2_parts.append(
                f"{our_name} 当前在 {dom_comp_n} 排第 {our_st.get('rank', '—')}，下一场要约 {days_nxt} 天后才打 {nxt['opponent_name']}，赛程恢复窗充足，{coach_nm} 完全有资本把全主力压上来拼这一战。"
            )
    if comb_unavail >= 8:
        p2_parts.append(f"再加上两边伤停名单加起来多达 {comb_unavail} 人（我方 {our_unavail} 人、对手 {opp_unavail} 人），这场更像是一次板凳厚度与替补执行力的直接碰撞。")

    for n in intel_notes:
        p2_parts.append(f"场外最新确认消息（{n.source}）：{n.summary}。")

    # Paragraph 3: Broadcast hook
    if rot_prop >= 0.50:
        venue_tok = stadium if is_home else "客场"
        p3 = f"今晚最大的看点很直接：当 {our_name} 轮换出击、{opp_name} 背着联赛包袱缩防反击，究竟是 {our_name} 替补奇兵早早打穿僵局，还是 {opp_name} 靠反击在 {venue_tok} 偷走分数？"
    elif is_home:
        p3 = f"今晚的核心悬念摆在台面上：是 {our_name} 用熟悉的主场节奏压垮对手，还是 {opp_name} 扛住前 30 分钟后把比赛拖进消耗泥潭？"
    else:
        p3 = f"今晚客场的核心悬念摆在台面上：是 {our_name} 顶住对手主场气势、靠转换与节奏反客为主，还是 {opp_name} 借主场压迫把防线拖进苦战？"

    paragraphs = ["".join(p1_parts)]
    if p2_parts:
        paragraphs.append("".join(p2_parts))
    paragraphs.append(p3)

    # Build Media & Contextual Impact Overlay (explaining how news pulls real stats WITHOUT corrupting engine math)
    overlay: List[Dict[str, Any]] = []
    for n in intel_notes:
        sig_zh, data_pull = _IMPACT_HINT_ZH.get(n.impact_direction, _IMPACT_HINT_ZH["NEUTRAL"])
        overlay.append(
            {
                "source": n.source,
                "news_fact": n.summary,
                "impact_direction": n.impact_direction,
                "signal_zh": sig_zh,
                "data_pull_zh": data_pull,
                "kind": "MEDIA_INTEL",
            }
        )
    if opp_st.get("in_relegation_zone"):
        overlay.append(
            {
                "source": "联赛积分形势",
                "news_fact": f"{opp_name} 联赛排第 {opp_st.get('rank')} 深陷降级区（{opp_st.get('pts')} 分）",
                "impact_direction": "OPP_ROTATION",
                "signal_zh": "保级重压下客场欧战可能留力，或一旦先丢球提早收兵保主力",
                "data_pull_zh": "若对手留力或早早丢球，我方射门、射正与进攻机会可能超出常规模型预期",
                "kind": "STRUCTURAL_NEWS",
            }
        )
    if nxt and nxt.get("opponent_name") and _sf(nxt.get("hours_after_target"), 999) <= 96.0:
        overlay.append(
            {
                "source": "72h 赛程夹心",
                "news_fact": f"赛后 {_clean_zero(_sf(nxt.get('hours_after_target')), 1):.1f} 小时即迎战 {nxt.get('opponent_name')}",
                "impact_direction": "OUR_ROTATION_COAST",
                "signal_zh": "大比分领先后大概率在 55-65 分钟主动收力、提前换下核心",
                "data_pull_zh": "一旦早早 2 球领先，下半场前场压制占比与后段射门数会主动回落",
                "kind": "STRUCTURAL_NEWS",
            }
        )
    if sf.get("is_first_recorded_meeting") and is_home:
        overlay.append(
            {
                "source": "历史交锋背景",
                "news_fact": f"{opp_name} 近年首次作客 {stadium}",
                "impact_direction": "HIGH_INTENSITY_OPENING",
                "signal_zh": "客队新鲜感与战意集中在前 20 分钟，开局拼抢往往更凶",
                "data_pull_zh": "开场阶段抢断、对抗与误传可能偏高，但 30 分钟后容易回归实力差",
                "kind": "STRUCTURAL_NEWS",
            }
        )
    if opp_eu.get("rank") and int(opp_eu["rank"]) >= 20 and not opp_st.get("in_relegation_zone"):
        if is_non_domestic_opp:
            eu_sig = "出线边缘孤注一掷或战略放弃呈两极分化"
            eu_pull = "开场 15 分钟抢断与压上幅度就能看出对手是死磕还是留力"
        else:
            eu_sig = "对手同时背负欧战落后压力，双线心理与体能消耗不容忽视"
            eu_pull = "60 分钟后对手体能回落与防线专注度波动可能放大，我方后段机会有望增加"
        overlay.append(
            {
                "source": "双线欧战形势",
                "news_fact": f"{opp_name} 欧战仅排第 {opp_eu['rank']}（{opp_eu.get('pts')} 分）",
                "impact_direction": "HIGH_INTENSITY_OPENING",
                "signal_zh": eu_sig,
                "data_pull_zh": eu_pull,
                "kind": "STRUCTURAL_NEWS",
            }
        )

    news_lead = {
        "headline": headline,
        "paragraphs": paragraphs,
        "boundary_note": "新闻与场外变量不篡改底层数学打分，下方单独标出它可能把真实数据往哪个方向拽偏。",
    }
    return news_lead, overlay


def _build_watchlist_8_items(
    our_team_name: str,
    match_expected: Mapping[str, Any],
    tactical_patterns_view: Mapping[str, Any],
    player_dossier: Mapping[str, Any],
    projected_xi: Sequence[Mapping[str, Any]],
) -> Tuple[List[WatchlistMetricSpec], List[Dict[str, Any]]]:
    """Create 4 TEAM + 4 PLAYER concrete, post-match verifiable watch targets."""
    hl = match_expected.get("headline") or {}
    rm = match_expected.get("raw_metrics") or {}
    exp_f = _sf(hl.get("expected_npxg_for"), 1.35)
    exp_a = _sf(hl.get("expected_npxg_against"), 1.05)
    exp_tilt_pct = _sf(rm.get("half_pitch_tilt"), 0.52) * 100.0

    sp = tactical_patterns_view.get("spatial_grid") or {}
    top_ch = str((sp.get("totals") or {}).get("top_attack_channel") or "Center")
    top_ch_zh = CHANNEL_ZH_MAP.get(top_ch, top_ch)

    t1_thr = _clean_zero(max(0.85, exp_f * 0.88), 2)
    t2_thr = _clean_zero(max(0.65, exp_a * 1.08), 2)
    t3_thr = _clean_zero(max(42.0, exp_tilt_pct - 6.0), 1)
    t4_thr = _clean_zero(max(0.30, exp_f * 0.28), 2)

    specs: List[WatchlistMetricSpec] = [
        WatchlistMetricSpec(
            metric_id="team_npxg_for",
            scope=WatchlistScope.TEAM.value,
            target_name=our_team_name,
            metric_key="npxg_for",
            comparator=ThresholdComparator.GE.value,
            threshold_low=t1_thr,
            unit="球",
            rationale_code="ATTACK_CREATION_FLOOR",
            measurement_mode="direct",
        ),
        WatchlistMetricSpec(
            metric_id="team_npxg_against",
            scope=WatchlistScope.TEAM.value,
            target_name=our_team_name,
            metric_key="npxg_against",
            comparator=ThresholdComparator.LE.value,
            threshold_high=t2_thr,
            unit="球",
            rationale_code="DEFENSE_LIMIT_CEILING",
            measurement_mode="direct",
        ),
        WatchlistMetricSpec(
            metric_id="team_half_pitch_tilt",
            scope=WatchlistScope.TEAM.value,
            target_name=our_team_name,
            metric_key="half_pitch_tilt_pct",
            comparator=ThresholdComparator.GE.value,
            threshold_low=t3_thr,
            unit="%",
            rationale_code="TERRITORY_CONTROL_FLOOR",
            measurement_mode="direct",
        ),
        WatchlistMetricSpec(
            metric_id="team_primary_channel_xg",
            scope=WatchlistScope.TEAM.value,
            target_name=f"{our_team_name}·{top_ch_zh}",
            metric_key=f"channel_npxg_for:{top_ch}",
            comparator=ThresholdComparator.GE.value,
            threshold_low=t4_thr,
            unit="球",
            rationale_code="PRIMARY_CHANNEL_OUTPUT",
            measurement_mode="direct",
        ),
    ]
    display_rows: List[Dict[str, Any]] = [
        {
            "metric_id": "team_npxg_for",
            "scope_zh": "球队",
            "target_label": "全场非点球机会",
            "threshold_label": f"≥ {t1_thr:.2f} 球",
            "why_watch": "检验进攻有没有真正打出来，而不是只控球不射门",
        },
        {
            "metric_id": "team_npxg_against",
            "scope_zh": "球队",
            "target_label": "防守端送出机会",
            "threshold_label": f"≤ {t2_thr:.2f} 球",
            "why_watch": "看防线在对手反击和定位球里有没有漏大空当",
        },
        {
            "metric_id": "team_half_pitch_tilt",
            "scope_zh": "球队",
            "target_label": "前场压制占比",
            "threshold_label": f"≥ {t3_thr:.1f}%",
            "why_watch": "决定比赛是不是按我方习惯的半场围攻节奏在走",
        },
        {
            "metric_id": "team_primary_channel_xg",
            "scope_zh": "球队",
            "target_label": f"主攻走廊「{top_ch_zh}」机会",
            "threshold_label": f"≥ {t4_thr:.2f} 球",
            "why_watch": f"这是我方近期最顺的进攻线路，看对手有没有针对性封死",
        },
    ]

    # 4 PLAYER targets strictly from healthy projected XI
    xi_ids = {int(r["player_id"]) for r in projected_xi if r.get("player_id") is not None}
    all_p = [p for p in (player_dossier.get("all_players") or []) if not p.get("is_unavailable")]
    starters = [p for p in all_p if p.get("player_id") in xi_ids] or [p for p in all_p if p.get("projected_role_status") == "PROJECTED_STARTER"]
    picked_pids: set[int] = set()

    def _add_player_watch(
        mid_key: str,
        p: Mapping[str, Any],
        metric_key: str,
        thr: float,
        unit: str,
        thr_lbl: str,
        why: str,
    ) -> None:
        pid = int(p.get("player_id") or 0)
        if pid > 0:
            picked_pids.add(pid)
        nm = str(p.get("player_name") or "")
        specs.append(
            WatchlistMetricSpec(
                metric_id=mid_key,
                scope=WatchlistScope.PLAYER.value,
                target_name=nm,
                metric_key=metric_key,
                comparator=ThresholdComparator.GE.value,
                threshold_low=_clean_zero(thr, 2),
                unit=unit,
                rationale_code=mid_key.upper(),
                measurement_mode="direct",
                player_id=pid if pid > 0 else None,
            )
        )
        display_rows.append(
            {
                "metric_id": mid_key,
                "scope_zh": "球员",
                "target_label": f"{nm}（{_LINE_ZH.get(str(p.get('line') or ''), '')}）",
                "threshold_label": thr_lbl,
                "why_watch": why,
            }
        )

    # Player 1: Top attacker (xG + xA)
    att_cands = sorted(starters, key=lambda x: _sf(x.get("exp_xg")) + _sf(x.get("exp_xa")), reverse=True)
    if att_cands:
        p1 = att_cands[0]
        thr1 = _clean_zero(max(0.25, (_sf(p1.get("exp_xg")) + _sf(p1.get("exp_xa"))) * 0.75), 2)
        _add_player_watch("player_top_attacker", p1, "player_xg_plus_xa", thr1, "球", f"制造机会 ≥ {thr1:.2f}", "头号锋线箭头，看他能不能把场面优势变成威胁射门")

    # Player 2: Playmaker / highest rating outfield not yet picked
    cre_cands = sorted([p for p in starters if int(p.get("player_id") or -1) not in picked_pids and str(p.get("line")) != "GK"], key=lambda x: _sf(x.get("exp_rating")), reverse=True)
    if cre_cands:
        p2 = cre_cands[0]
        thr2 = _clean_zero(max(6.6, _sf(p2.get("exp_rating"), 6.9) - 0.30), 2)
        _add_player_watch("player_core_engine", p2, "player_rating", thr2, "分", f"赛后评分 ≥ {thr2:.2f}", "中前场节奏器，他的出球质量直接决定推进顺不顺")

    # Player 3: Defensive anchor
    def_cands = sorted([p for p in starters if str(p.get("line")) == "DEF" and int(p.get("player_id") or -1) not in picked_pids], key=lambda x: _sf(x.get("exp_rating")), reverse=True)
    if def_cands:
        p3 = def_cands[0]
        thr3 = _clean_zero(max(6.5, _sf(p3.get("exp_rating"), 6.8) - 0.30), 2)
        _add_player_watch("player_def_anchor", p3, "player_rating", thr3, "分", f"赛后评分 ≥ {thr3:.2f}", "防线主心骨，看正面防空和一对一能不能扛住")

    # Player 4: Starting GK
    gk_cands = [p for p in starters if str(p.get("line")) == "GK"]
    if gk_cands:
        pg = gk_cands[0]
        _add_player_watch("player_gk_anchor", pg, "gk_goals_prevented", -0.15, "球", "门线超额扑救 ≥ -0.15", "关键扑救不掉链子，别让对手靠零星远射偷分")

    return specs, display_rows


def build_pre_match_broadcast_desk(
    *,
    cfg: Mapping[str, Any],
    preview: Mapping[str, Any],
    engine2: Mapping[str, Any],
    engine3_tactical: Optional[Mapping[str, Any]],
    opp_profile: Mapping[str, Any],
    player_dossier: Mapping[str, Any],
    scoreline_forecast: Mapping[str, Any],
    tactical_patterns_view: Optional[Mapping[str, Any]],
    cue_sheet: Mapping[str, Any],
    verified_intel: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build both the 8-step human-readable broadcast desk ViewModel AND the frozen PreMatchPredictionLedger."""
    our_name = str(cfg.get("team_name") or "AC Milan")
    fx = preview.get("fixture") or {}
    opp_name = str(fx.get("opponent") or "对手")
    e3 = engine3_tactical or {}
    our_coach = e3.get("our_coach_profile") or {}
    opp_coach = e3.get("opp_coach_profile") or {}
    our_env = (e3.get("environment") or {}).get("our_environment") or {}
    tact_field = e3.get("tactical_field") or {}
    our_lineup = e3.get("projected_lineup") or {}
    opp_lineup = e3.get("opp_projected_lineup") or {}
    tp_vm = tactical_patterns_view or {}

    # Step 1: Coaches
    step1 = {
        "our_coach": _build_coach_card(our_coach, our_name, env_side=our_env),
        "opp_coach": _build_coach_card(opp_coach, opp_name),
        "clash_zh": _CLASH_HUMAN_ZH.get(str(tact_field.get("clash_code") or ""), "两边拼临场执行与换人时机"),
    }

    # Step 2: Players
    proj_xi = list(our_lineup.get("projected_xi") or [])
    full_xi = list(our_lineup.get("available_full_strength_xi") or [])
    step2 = _build_player_style_highlights(our_name, opp_name, player_dossier, opp_profile, proj_xi)

    # Step 3: Schedule & stakes
    step3 = _build_schedule_story(fx, engine2, our_env)

    # Step 4: Verified external/media intel (optional, strictly never injected into model)
    intel_notes = _normalize_verified_intel(verified_intel)
    step4 = {
        "has_intel": len(intel_notes) > 0,
        "notes": [n.to_dict() for n in intel_notes],
        "empty_notice": "本场暂无额外确认的场外/媒体消息，以下判断全部基于赛前公开数据。",
        "boundary_notice": "场外确认消息仅放在解说台置顶提醒，绝不混入算法打分。",
    }

    # Step 5: Formations & Dual XI (when rotation_propensity >= 0.40)
    rot_prop = _sf(our_env.get("rotation_propensity"), _sf(our_lineup.get("rotation_propensity_applied"), 0.0))
    show_dual_xi = bool(rot_prop >= 0.40 and len(full_xi) == 11 and len(our_lineup.get("rotation_swap_ledger") or []) > 0)
    unavail_names = [
        str(u.get("player_name"))
        if not str(u.get("reason") or "").strip() or str(u.get("reason") or "").strip() in ("缺阵", "OUT", "UNAVAILABLE_OUT")
        else f"{u.get('player_name')}({u.get('reason')})"
        for u in (our_lineup.get("unavailable_ledger") or [])
        if u.get("player_name")
    ]
    step5 = {
        "our_formation": str(our_lineup.get("formation") or our_coach.get("primary_formation") or "—"),
        "opp_formation": str(opp_lineup.get("formation") or opp_coach.get("primary_formation") or "—"),
        "rotation_propensity": round(rot_prop, 3),
        "show_dual_xi": show_dual_xi,
        "projected_xi": [
            {"slot": str(r.get("slot_code") or ""), "name": str(r.get("player_name") or ""), "p_start_pct": int(round(_sf(r.get("p_start"), 0.75) * 100))}
            for r in proj_xi
        ],
        "full_strength_xi": [
            {"slot": str(r.get("slot_code") or ""), "name": str(r.get("player_name") or "")}
            for r in full_xi
        ] if show_dual_xi else [],
        "rotation_swaps": list(our_lineup.get("rotation_swap_ledger") or []) if show_dual_xi else [],
        "our_unavailable": unavail_names,
        "opp_unavailable": [str(u.get("player_name")) for u in (opp_profile.get("unavailable_players") or []) if u.get("player_name")][:6],
    }

    # Step 6: Attack & Defense patterns summary
    att_pats = list(tp_vm.get("attack_patterns") or [])
    def_pats = list(tp_vm.get("defense_patterns") or [])
    top_att = max(att_pats, key=lambda x: _sf(x.get("net_ev")), default=None)
    top_def_risk = min(def_pats, key=lambda x: _sf(x.get("net_ev")), default=None)
    step6 = {
        "available": bool(tp_vm.get("available")),
        "overall_net_ev": _clean_zero(_sf((tp_vm.get("net_ev_summary") or {}).get("overall_net_ev")), 2),
        "primary_attack_zh": f"{top_att['label_zh']}（走{top_att['spatial_chain_zh']}）" if top_att else "阵地推进结合边肋渗透",
        "primary_defense_risk_zh": f"防线最怕「{top_def_risk['label_zh']}」（重点守住{top_def_risk['spatial_chain_zh']}）" if top_def_risk else "守好肋部与转换防反",
        "summary_lines": list(tp_vm.get("summary_lines") or [])[:3],
    }

    # Step 7: Watchlist (4 Team + 4 Player concrete thresholds)
    wl_specs, wl_display = _build_watchlist_8_items(
        our_name,
        preview.get("match_expected") or {},
        tp_vm,
        player_dossier,
        proj_xi,
    )
    step7 = {
        "total_items": len(wl_display),
        "team_items": [x for x in wl_display if x["scope_zh"] == "球队"],
        "player_items": [x for x in wl_display if x["scope_zh"] == "球员"],
    }

    # Step 8: Key storylines & conditional game-state branches
    probs = scoreline_forecast.get("outcome_probs") or {}
    w_p = _clean_zero(_sf(probs.get("win_pct")), 1)
    d_p = _clean_zero(_sf(probs.get("draw_pct")), 1)
    l_p = _clean_zero(_sf(probs.get("loss_pct")), 1)
    hl_exp = (preview.get("match_expected") or {}).get("headline") or {}
    exp_f = _clean_zero(_sf(hl_exp.get("expected_npxg_for"), 1.3), 2)
    exp_a = _clean_zero(_sf(hl_exp.get("expected_npxg_against"), 1.0), 2)
    fav = "W" if (w_p >= d_p and w_p >= l_p) else ("D" if d_p >= l_p else "L")
    fav_zh = f"{our_name}胜面占优" if fav == "W" else ("平局胶着面最大" if fav == "D" else f"{opp_name}略占上风")

    branches = [
        {
            "branch_code": "EARLY_LEAD_CONTROL",
            "title": "剧本一：前 30 分钟先破僵 → 稳控降速拿 3 分",
            "detail": f"只要早早打穿对手第一道防线，对手被迫压出，我方就能收着踢、留力下轮，净胜 2 球以上的概率会明显拉高。",
        },
        {
            "branch_code": "GRINDING_STALEMATE",
            "title": "剧本二：上半场久攻不下 → 60 分钟体能拐点拼换人",
            "detail": f"若被对手拖进消耗战，60-65 分钟谁先上生力军冲边肋、谁不吃反击，就成了 1 球定胜负的关键。",
        },
        {
            "branch_code": "CONCEDE_FIRST_CHASE",
            "title": "剧本三：被对手偷鸡先丢球 → 高位压上防二次打穿",
            "detail": f"一旦落后必须大举压上，身后空间暴露，门将扑救和后腰战术延缓决定能不能扳回来。",
        },
    ]

    step8 = {
        "headline_verdict": f"{fav_zh}（胜 {w_p:.1f}% / 平 {d_p:.1f}% / 负 {l_p:.1f}%，预期机会 {exp_f:.2f} 比 {exp_a:.2f}）",
        "win_pct": w_p,
        "draw_pct": d_p,
        "loss_pct": l_p,
        "favorite_outcome": fav,
        "branches": branches,
        "storylines": list(cue_sheet.get("three_storylines") or [])[:3],
        "watch_windows": list(cue_sheet.get("watch_windows") or [])[:3],
    }

    from src.app.match_intel.action_viewmodel import build_action_metrics_viewmodel

    action_vm = build_action_metrics_viewmodel(e3, mode="preview")
    news_lead, media_overlay = _build_news_lead_and_media_overlay(
        our_name=our_name,
        opp_name=opp_name,
        fixture=fx,
        story_facts=e3.get("story_facts") or {},
        our_coach=our_coach,
        opp_coach=opp_coach,
        intel_notes=intel_notes,
        rot_prop=rot_prop,
    )

    desk_vm = {
        "available": True,
        "protocol_version": BRIEFING_PROTOCOL_VERSION,
        "news_lead": news_lead,
        "media_impact_overlay": media_overlay,
        "action_metrics": action_vm,
        "step1_coaches": step1,
        "step2_players": step2,
        "step3_schedule": step3,
        "step4_verified_intel": step4,
        "step5_lineups": step5,
        "step6_patterns": step6,
        "step7_watchlist": step7,
        "step8_storylines_and_outlook": step8,
    }

    ledger = PreMatchPredictionLedger(
        match_id=fx.get("match_id"),
        opponent_id=fx.get("opponent_id"),
        opponent_name=opp_name,
        competition=str(fx.get("competition") or ""),
        kickoff_utc=fx.get("kickoff_utc"),
        is_home=bool(fx.get("is_home", True)),
        rotation_propensity=rot_prop,
        strategic_posture=str(our_env.get("strategic_posture") or "FULL_STRENGTH"),
        our_formation=step5["our_formation"],
        opp_formation=step5["opp_formation"],
        clash_code=str(tact_field.get("clash_code") or "BALANCED_TACTICAL_CLASH"),
        projected_xi_ids=tuple(int(r["player_id"]) for r in proj_xi if r.get("player_id") is not None),
        projected_xi_names=tuple(str(r.get("player_name") or "") for r in proj_xi if r.get("player_name")),
        full_strength_xi_ids=tuple(int(r["player_id"]) for r in full_xi if r.get("player_id") is not None),
        full_strength_xi_names=tuple(str(r.get("player_name") or "") for r in full_xi if r.get("player_name")),
        expected_npxg_for=exp_f,
        expected_npxg_against=exp_a,
        win_prob=w_p / 100.0,
        draw_prob=d_p / 100.0,
        loss_prob=l_p / 100.0,
        favorite_outcome=fav,
        top_attack_pattern_id=str(top_att.get("pattern_id") or "") if top_att else "",
        top_defense_risk_pattern_id=str(top_def_risk.get("pattern_id") or "") if top_def_risk else "",
        overall_net_ev=step6["overall_net_ev"],
        watchlist=tuple(wl_specs),
        verified_intel=tuple(intel_notes),
        meta={
            "our_team_name": our_name,
            "our_coach_name": step1["our_coach"]["coach_name"],
            "opp_coach_name": step1["opp_coach"]["coach_name"],
            "top_attack_channel": str(((tp_vm.get("spatial_grid") or {}).get("totals") or {}).get("top_attack_channel") or "Center"),
            "team_expected_actions": (e3.get("action_metrics") or {}).get("team_expected") or {},
            "media_impact_overlay": media_overlay,
        },
    )
    return desk_vm, ledger.to_dict()
