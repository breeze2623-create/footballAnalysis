from __future__ import annotations

from typing import Any, Dict, Optional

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

LIGHT_COLORS: Dict[str, str] = {
    "RED_HIGH_RISK": "#DC2626",
    "AMBER_WATCH": "#D97706",
    "GREEN_OK": "#16A34A",
}

TIER_COLORS: Dict[str, str] = {
    "RED_HIGH_RISK": "#DC2626",
    "AMBER_WATCH": "#D97706",
    "GREEN_READY": "#16A34A",
    "UNAVAILABLE_OUT": "#64748B",
}


def clean_signed_zero(val: Any, tol: float = 0.05, digits: Optional[int] = None) -> float:
    """Eliminate IEEE-754 '-0.0' / '(-0)' display artifacts on small deltas (including banker's rounding at -0.5)."""
    try:
        f = float(val)
    except Exception:
        return 0.0
    if digits is not None:
        r = round(f, int(digits))
        return 0.0 if r == 0.0 else f
    return 0.0 if abs(f) <= float(tol) + 1e-12 else f


def resolve_starting_60m_protection_names(
    player_dossier: Optional[Dict[str, Any]] = None,
    pre_readiness_ctx: Optional[Dict[str, Any]] = None,
    limit: int = 3,
) -> list[str]:
    """
    Single source of truth for single-match 60-65' protective sub-off candidates:
    NEVER includes bench players! Prefers Pass-1 depth-aware `ifab_top3_protection_slots`
    (guaranteed projected outfield starters), then falls back to Pass-0
    `rest_or_medical_red + sub_cap_60m_q2` strictly intersected with `projected_xi` (non-GK).
    """
    pdos = player_dossier if isinstance(player_dossier, dict) else {}
    xi = pdos.get("projected_xi") or []
    xi_names_l = {
        str(p.get("player_name") or "").strip().lower()
        for p in xi
        if str(p.get("line") or "").upper() != "GK" and p.get("player_name")
    }
    out: list[str] = []
    seen: set[str] = set()
    rl_gov = pdos.get("rl_rotation_governance") if isinstance(pdos, dict) else None
    if isinstance(rl_gov, dict) and rl_gov.get("available"):
        for sl in (rl_gov.get("ifab_top3_protection_slots") or []):
            nm = str(sl.get("player_name") or "").strip()
            if nm and nm.lower() not in seen and (not xi_names_l or nm.lower() in xi_names_l):
                out.append(nm)
                seen.add(nm.lower())
                if len(out) >= limit:
                    return out
    rot = (pre_readiness_ctx or {}).get("rotation_plan", {}) if isinstance(pre_readiness_ctx, dict) else {}
    for x in list(rot.get("rest_or_medical_red") or []) + list(rot.get("sub_cap_60m_q2") or []):
        nm = str(x.get("player_name") or "").strip()
        if nm and nm.lower() not in seen and (not xi_names_l or nm.lower() in xi_names_l):
            out.append(nm)
            seen.add(nm.lower())
            if len(out) >= limit:
                return out
    return out


def fmt_val(val: Any, fmt: str = "{:.2f}") -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
        if abs(f) < 1e-9:
            f = 0.0
        return fmt.format(f)
    except Exception:
        return str(val)


def fmt_axis_raw(ax_key: str, val: float) -> str:
    v = clean_signed_zero(val, tol=1e-4)
    if ax_key == "half_pitch_tilt":
        return f"{v:.1%}"
    if ax_key in ("set_play_xg_diff", "finishing_edge", "gk_goals_prevented"):
        return f"{v:+.2f}"
    return f"{v:.2f}"


def fmt_axis_delta(ax_key: str, val: float) -> str:
    v = clean_signed_zero(val, tol=0.0005 if ax_key == "half_pitch_tilt" else 0.005)
    if ax_key == "half_pitch_tilt":
        return f"{v:+.1%}"
    return f"{v:+.2f}"


_QUADRANT_ZH: Dict[str, str] = {
    "Q1_FRESH_STRONG": "体能预期充沛",
    "Q2_OVERLOAD_RISK": "负荷逼近上限·预期受限（建议60-65m保护）",
    "Q3_FATIGUE_COLLAPSE": "体能预期下调·透支高危（建议轮休/替补≤25m）",
    "Q4_NON_LOAD_DECLINE": "负荷充沛但跑动预期异常偏低（第10项核查）",
    "UNAVAILABLE_OUT": "伤停缺阵",
}

_QUADRANT_SHORT_ZH: Dict[str, str] = {
    "Q1_FRESH_STRONG": "体能预期充沛",
    "Q2_OVERLOAD_RISK": "负荷逼近上限",
    "Q3_FATIGUE_COLLAPSE": "透支高危",
    "Q4_NON_LOAD_DECLINE": "低负荷跑动偏低",
    "UNAVAILABLE_OUT": "伤停缺阵",
}

_STATUS_ZH: Dict[str, str] = {
    "OVERPERFORMED": "超出预期",
    "UNDERPERFORMED": "低于预期",
    "ON_EXPECTATION": "符合预期",
    "CONTEXT_CONSERVED": "情境留力·按部署执行",
}

_ROLE_ZH: Dict[str, str] = {
    "GK": "门将",
    "CB": "中卫",
    "WB_FB": "边卫/翼卫",
    "FB_WB": "边卫/翼卫",
    "FB_4BACK": "边后卫",
    "WB_3BACK": "边翼卫",
    "CM_DM": "中前卫/后腰",
    "DM_ANCHOR": "拖后后腰",
    "CM_B2B": "全能中场",
    "DM": "后腰",
    "B2B_CM": "全能中场",
    "AM_W": "边锋/前腰",
    "WING_AM": "边锋/前腰",
    "ST": "中锋",
    "CF": "中锋",
    "DEF": "后卫",
    "MID": "中场",
    "FWD": "前锋",
    "SQUAD": "一线队",
}

_AVAIL_STATUS_ZH: Dict[str, str] = {
    "AVAILABLE": "健康可用",
    "UNAVAILABLE_INJURED": "伤病缺阵",
    "UNAVAILABLE_SUSPENDED": "停赛缺阵",
    "UNAVAILABLE_INTERNATIONAL": "国家队征召缺阵",
    "DOUBTFUL_INJURY_SUB": "上场伤退出战存疑",
    "DOUBTFUL_TRAINING": "出战存疑",
    "CUSTOM_RESTED": "推演指定轮休",
}


def fmt_avail_status_zh(status: Any) -> str:
    s = str(status or "").strip()
    return _AVAIL_STATUS_ZH.get(s, "伤停缺阵")


_MONTH_ZH: Dict[str, str] = {
    "january": "1月", "jan": "1月",
    "february": "2月", "feb": "2月",
    "march": "3月", "mar": "3月",
    "april": "4月", "apr": "4月",
    "may": "5月",
    "june": "6月", "jun": "6月",
    "july": "7月", "jul": "7月",
    "august": "8月", "aug": "8月",
    "september": "9月", "sep": "9月", "sept": "9月",
    "october": "10月", "oct": "10月",
    "november": "11月", "nov": "11月",
    "december": "12月", "dec": "12月",
}

_PERIOD_ZH: Dict[str, str] = {
    "early": "上旬",
    "mid": "中旬",
    "middle": "中旬",
    "late": "下旬",
    "end": "底",
}


def fmt_expected_return_zh(ret: Any) -> str:
    """Localize FotMob English expected_return dates (e.g. 'Early January 2027', 'About 2-3 weeks') into clean Chinese."""
    import re as _re

    s = str(ret or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in ("unknown", "none", "n/a", "tbd", "?"):
        return "复出时间待定"
    if "back in training" in low:
        return "已恢复合练"
    if "a few days" in low:
        return "数日内"
    if "a few weeks" in low:
        return "数周后"
    if "doubtful" in low:
        return "出战存疑"
    m_wk = _re.match(r"^(?:about\s+)?(\d+(?:\s*-\s*\d+)?)\s+weeks?$", low)
    if m_wk:
        return f"约{m_wk.group(1).replace(' ', '')}周"
    m_day = _re.match(r"^(?:about\s+)?(\d+(?:\s*-\s*\d+)?)\s+days?$", low)
    if m_day:
        return f"约{m_day.group(1).replace(' ', '')}天"
    m_mon = _re.match(r"^(?:about\s+)?(\d+(?:\s*-\s*\d+)?)\s+months?$", low)
    if m_mon:
        return f"约{m_mon.group(1).replace(' ', '')}个月"
    # e.g. "Early January 2027" / "Late December 2026" / "Mid-February 2027"
    m_pm = _re.match(r"^(early|mid|middle|late|end)[\s-]+([a-z]+)(?:\s+(\d{4}))?$", low)
    if m_pm and m_pm.group(2) in _MONTH_ZH:
        yr = f"{m_pm.group(3)}年" if m_pm.group(3) else ""
        return f"{yr}{_MONTH_ZH[m_pm.group(2)]}{_PERIOD_ZH[m_pm.group(1)]}"
    # e.g. "January 2027"
    m_my = _re.match(r"^([a-z]+)\s+(\d{4})$", low)
    if m_my and m_my.group(1) in _MONTH_ZH:
        return f"{m_my.group(2)}年{_MONTH_ZH[m_my.group(1)]}"
    # e.g. "12 Jan 2027" / "Jan 12, 2027"
    m_dmy = _re.match(r"^(\d{1,2})\s+([a-z]+)\s+(\d{4})$", low)
    if m_dmy and m_dmy.group(2) in _MONTH_ZH:
        return f"{m_dmy.group(3)}年{_MONTH_ZH[m_dmy.group(2)]}{int(m_dmy.group(1))}日"
    m_mdy = _re.match(r"^([a-z]+)\s+(\d{1,2}),?\s+(\d{4})$", low)
    if m_mdy and m_mdy.group(1) in _MONTH_ZH:
        return f"{m_mdy.group(3)}年{_MONTH_ZH[m_mdy.group(1)]}{int(m_mdy.group(2))}日"
    return s


_AVAIL_SOURCE_ZH: Dict[str, str] = {
    "fotmob_squad": "官方阵容伤停名单",
    "fotmob_last_lineup": "近场官方缺阵名单",
    "match_injured_sub_out": "上场因伤退场记录",
    "latest_match_unavailable": "最近一场缺阵记录",
    "transfermarkt_injury": "转会市场伤病库",
    "transfermarkt": "转会市场伤病库",
}


def _localize_avail_sources_zh(s: str) -> str:
    out = s
    for raw_k, zh_v in sorted(_AVAIL_SOURCE_ZH.items(), key=lambda kv: -len(kv[0])):
        if raw_k in out:
            out = out.replace(raw_k, zh_v)
    return out


def fmt_injury_label_zh(label: Any) -> str:
    """Localize embedded English status codes, raw source keys, and return dates inside injury/ML driver strings."""
    s = str(label or "").strip()
    if not s:
        return "伤停缺阵"
    for code, zh in sorted(_AVAIL_STATUS_ZH.items(), key=lambda kv: -len(kv[0])):
        if code in s:
            s = s.replace(code, zh)
    s = _localize_avail_sources_zh(s)
    marker = "预计复出:"
    if marker in s:
        prefix, rest = s.split(marker, 1)
        sep_idx = -1
        for sep in (";", "；", "）", ")"):
            idx = rest.find(sep)
            if idx != -1 and (sep_idx == -1 or idx < sep_idx):
                sep_idx = idx
        if sep_idx != -1:
            inner = rest[:sep_idx].strip()
            tail = rest[sep_idx:]
        else:
            inner = rest.strip()
            tail = ""
        loc = fmt_expected_return_zh(inner)
        return f"{prefix}{marker} {loc}{tail}"
    return s


_LIGHT_ZH: Dict[str, str] = {
    "RED_HIGH_RISK": "红灯高危",
    "AMBER_WATCH": "黄灯警戒",
    "GREEN_OK": "绿灯正常",
}


def fmt_quadrant_zh(quad: Any) -> str:
    s = str(quad or "").strip()
    return _QUADRANT_ZH.get(s, s or "平稳")


def fmt_quadrant_shift_zh(shift: Any) -> str:
    s = str(shift or "").strip()
    if not s:
        return "平稳"
    if "->" in s:
        a, b = [x.strip() for x in s.split("->", 1)]
        return f"{fmt_quadrant_zh(a)} → {fmt_quadrant_zh(b)}"
    if "→" in s:
        a, b = [x.strip() for x in s.split("→", 1)]
        return f"{fmt_quadrant_zh(a)} → {fmt_quadrant_zh(b)}"
    if s.startswith("HOLD "):
        q = s[5:].strip()
        return f"保持{fmt_quadrant_zh(q)}"
    if s.startswith("维持"):
        q = s.replace("维持", "").strip()
        return f"保持{fmt_quadrant_zh(q)}"
    return fmt_quadrant_zh(s)


def fmt_status_zh(status: Any) -> str:
    return _STATUS_ZH.get(str(status or "").strip(), "符合预期")


def fmt_role_zh(role: Any) -> str:
    s = str(role or "").strip()
    return _ROLE_ZH.get(s, s or "—")


def fmt_load_light_zh(light: Any) -> str:
    return _LIGHT_ZH.get(str(light or "").strip(), "正常")


def fmt_baseline_source_zh(src: Any) -> str:
    s = str(src or "").strip()
    if s.startswith("causal_prior_history"):
        # e.g. 'causal_prior_history (657m, 10场)' -> '近10场(657分钟)'
        if "(" in s and ")" in s:
            inner = s[s.find("(") + 1 : s.rfind(")")]
            parts = [p.strip() for p in inner.split(",")]
            if len(parts) == 2:
                return f"近{parts[1]}({parts[0].replace('m', '分钟')})"
            return inner
        return "近期历史均值"
    if "position_prior" in s:
        return "同位置参考均值"
    return s or "近期样本"


def fmt_kickoff_zh(ko: Any) -> str:
    s = str(ko or "").strip()
    if not s:
        return "待定"
    s = s.replace("T", " ").replace("Z", "")
    if len(s) >= 16:
        s = s[:16]
    return f"{s} UTC"


def fmt_driver_zh(drv: Any) -> str:
    """Translate raw Engine 2.5 ML feature driver strings into clean human football language."""
    s = str(drv or "").strip()
    if not s:
        return "状态平稳"
    if any(k in s for k in _AVAIL_SOURCE_ZH) or "来源:" in s or "官方伤停" in s:
        return fmt_injury_label_zh(s)
    if "injuredPlayerOut" in s or "因伤被换下" in s:
        return "上一场因伤提前退场"
    if "恢复半衰期较长" in s or "τ=" in s:
        return "老将赛后体能恢复周期偏长"
    if "慢性等效负荷偏高" in s or "28天慢性" in s:
        return "近四周累计出场消耗偏高"
    if "门将低代谢" in s:
        return "门将位置消耗较低，体能储备充足"
    if "生理负荷平稳" in s:
        return "体能储备充沛，近期竞技状态平稳"
    if "Kalman个体运动水平低于基线" in s:
        return "近期场上跑动与对抗水平低于个人常态"
    if "Kalman个体运动水平高于基线" in s:
        return "近期场上竞技活跃度高于个人常态"
    if "地面对抗/过人成功率下滑" in s:
        return "近期地面对抗与过人成功率走低"
    if "地面对抗/过人成功率" in s:
        return "近期地面对抗与突破效率走高"
    if "1v1被过/被断/犯规上升" in s:
        return "近期一对一防守吃亏与失误增多"
    if "跑动覆盖代理" in s and "下滑" in s:
        return "近期跑动覆盖与反抢活跃度下降"
    if "跑动覆盖" in s:
        return "近期跑动覆盖与回追积极性充沛"
    if "近期赛程负荷偏高" in s or "ATL" in s or "ACWR" in s:
        return "近期连续出战负荷偏高，肌肉疲劳累积明显"
    return _localize_avail_sources_zh(
        s.split("(Z=")[0].split("(-")[0].split("(τ=")[0].split("(injuredPlayerOut")[0].strip() or s
    )


def fmt_cap_zh(cap: Any) -> str:
    s = str(cap or "").strip()
    if "触发第10项人工核查" in s:
        return "赛前核实身体与状态（警惕隐性轻伤或状态波动）"
    if "90m OK" in s:
        return "状态充沛，可正常打满全场"
    if "60" in s and ("保护" in s or "限" in s):
        return "可首发，建议第60分钟左右保护性换下"
    if "轮休" in s or "医疗" in s:
        return "高危负荷，建议优先轮休或严格控制替补时间"
    return s or "正常使用"


# === V3.2 Engine 3 (Coach / Environment / Cross-Matchup / Factor Bus) Resilient Translators ===
_STYLE_CODE_ZH = {
    "POSSESSION_TERRITORIAL_CONTROL": "控球压制·阵地主导",
    "LOW_BLOCK_COUNTER_ATTACK": "低位收口·快速反击",
    "BALANCED_TRANSITION": "攻守均衡·注重转换",
    "HIGH_INTENSITY_PRESS": "高位积极逼抢",
    "COMPACT_AGGRESSIVE_DUEL_BLOCK": "低位紧逼·高对抗围抢",
    "MID_LOW_PASSIVE_BLOCK": "中低位稳守反击",
    "LEFT_FLANK_OVERLOAD": "左路强侧主攻",
    "RIGHT_FLANK_OVERLOAD": "右路强侧主攻",
    "CENTRAL_COMBINATION_FOCUS": "中路肋部渗透为主",
}

_ADAPTATION_ROLE_ZH = {
    "WINGER_CONVERTED_WINGBACK": "边锋改造为进攻型边翼卫",
    "DEFENDER_PUSHED_MIDFIELD": "后卫前提到中场扫荡/推进",
    "MIDFIELDER_AT_CENTERBACK": "中场回撤客串中卫出球",
    "MIDFIELDER_AT_WINGBACK": "中场拉边承担翼卫职责",
    "FORWARD_DROPPED_CENTRAL_MID": "前锋回撤担任组织中场",
    "BALL_PLAYING_PROGRESSIVE_CB": "出球型中卫承担后场推进核心",
    "HIGH_ATTACKING_WINGBACK": "高位进攻型边翼卫频繁杀入禁区",
    "INVERTED_HALFSPACE_PLAYMAKER": "边路内收担任肋部组织核心",
}

_CLASH_CODE_ZH = {
    "POSSESSION_VS_COMPACT_LOW_BLOCK": "阵地控球破密 vs 低位铁桶收口",
    "POSSESSION_VS_HIGH_PRESS": "控球推进 vs 高位逼抢对轰",
    "COUNTER_ATTACK_VS_POSSESSION": "稳守快速反击 vs 控球围攻",
    "BALANCED_TACTICAL_CLASH": "攻守拉锯·中场均势博弈",
}

_POSTURE_ZH = {
    "STRATEGIC_ROTATION_LIKELY": "战略轮换/留力倾向较高",
    "MODERATE_ROTATION_WATCH": "存在适度轮换可能",
    "FULL_STRENGTH": "全主力争胜态势",
}

_STAKES_ZH = {
    "TITLE_AND_UCL_RACE": "联赛争冠与欧冠区直接卡位",
    "UCL_TOP4_RACE": "欧冠区（前四）争夺战",
    "RELEGATION_FIGHT": "保级生死战压力",
    "LEAGUE_MID_TABLE": "联赛中游抢分态势",
    "EURO_DIRECT_TOP8_ZONE": "欧战前八直通区",
    "EURO_PLAYOFF_ELIMINATION_EDGE": "欧战附加赛晋级边缘（容错率低）",
    "EURO_PLAYOFF_MIDDLE_ZONE": "欧战附加赛中段席位",
    "EURO_BELOW_PLAYOFF_CUT": "欧战出线区外（背水一战）",
    "KNOCKOUT_OR_CUP_MATCH": "杯赛淘汰/阶段关键战",
    "CAUSAL_UNAVAILABLE": "历史积分未溯源（严守防未来泄露）",
}

_SANDWICH_ZH = {
    "CUP_BEFORE_LEAGUE_SANDWICH": "夹心赛程（96小时内迎联赛关键战）",
    "LEAGUE_BEFORE_UCL_SANDWICH": "夹心赛程（96小时内迎欧冠大战）",
    "TIGHT_96H_TURNAROUND": "96小时内连续高密度作战",
    "NO_IMMEDIATE_CONGESTION": "赛程间隔相对充裕",
}

_CORRIDOR_ZH = {"left": "左路", "center": "中路", "right": "右路"}

_GATE10_PROMPT_ZH = {
    "VERIFY_SECONDARY_CUP_ROTATION_PRIORITY": "核实俱乐部内部对本场杯赛/欧战的真实战略优先级（临近联赛关键战，确认主帅是否主动大幅轮换主力）",
}

_DOMAIN_ZH = {
    "talent": "实力底盘",
    "schedule": "赛程体能",
    "physical": "个体体能",
    "tactical": "战术博弈",
    "coach": "主帅执教",
    "environment": "赛事环境",
    "goalkeeper": "门线扑救",
}

_TARGET_ZH = {
    "expected_npxg_for": "我方进攻预期",
    "expected_npxg_against": "我方失球风险",
    "attack_defense_net": "攻防净效",
    "proxy_ppda": "高位压迫强度",
    "gk_goals_prevented": "门将兜底预期",
    "lambda_goals_for": "我方预期进球",
    "lambda_goals_against": "对手预期进球",
    "player_turnover_risk": "中后场抗压与丢球风险",
}

_FACTOR_CODE_ZH = {
    "SCHEDULE_RED_ZONE_UNDER_72H": "休整不足72小时红区负荷",
    "SCHEDULE_AMPLE_REST_144H_PLUS": "赛前休整充沛（超过6天）",
    "SCHEDULE_REST_DIFF": "双方赛前休整时间差",
    "SCHEDULE_TRAVEL_LOAD": "近7天客场旅途消耗",
    "PREV_MATCH_EXTRA_TIME": "上场120分钟加时消耗",
    "PREV_MATCH_RED_CARD_DRAIN": "上场少打一人体能透支",
    "PREV_MATCH_LOW_POSSESSION_DRAIN": "上场低控球无球折返消耗",
    "ML_SQUAD_ATTACK_READINESS": "全队进攻线体能就绪状态",
    "ML_SQUAD_DEFENSE_READINESS": "全队防线体能就绪状态",
    "ML_SQUAD_PRESS_READINESS": "全队逼抢体能储备",
    "ML_GK_READINESS_DELTA": "门将竞技状态修正",
    "OPP_STARTING_GK_SHOT_STOPPING": "对手主力门将门线扑救压制",
    "OPP_PRESSURE_PPDA_TRANSMISSION": "对手高位逼抢对出球失误传导",
    "PERSONNEL_INJURY_ATT_DROP": "主力伤缺对位顶替对进攻预期影响",
    "PERSONNEL_INJURY_DEF_DROP": "主力伤缺对位顶替对防线稳固度影响",
    "OPP_PERSONNEL_INJURY_ATT_GAIN": "对手防线/中后场主力伤缺带来的进攻空间红利",
    "OPP_PERSONNEL_INJURY_DEF_GAIN": "对手进攻核心伤缺带来的防守减压收益",
    "LINEUP_ROTATION_ATT_SHIFT": "我方战略轮换阵容对进攻预期影响",
    "LINEUP_ROTATION_DEF_SHIFT": "我方战略轮换阵容对防线稳固度影响",
    "OPP_ROTATION_ATT_GAIN": "对手战略轮换带来的进攻空间红利",
    "OPP_ROTATION_DEF_GAIN": "对手战略轮换带来的防守减压收益",
    "TACTICAL_ATTACK_POSSESSION_VS_COMPACT_LOW_BLOCK": "破密集铁桶阵进攻空间修正",
    "TACTICAL_DEFENSE_POSSESSION_VS_COMPACT_LOW_BLOCK": "对手低位反击对我方防线影响",
    "TACTICAL_ATTACK_POSSESSION_VS_HIGH_PRESS": "高位对攻战进攻转换修正",
    "TACTICAL_DEFENSE_POSSESSION_VS_HIGH_PRESS": "高位对攻战防线身后风险",
    "TACTICAL_ATTACK_BALANCED_TACTICAL_CLASH": "历史同体系对位进攻修正",
    "TACTICAL_DEFENSE_BALANCED_TACTICAL_CLASH": "历史同体系对位防守修正",
    "ENV_OUR_STRATEGIC_ROTATION_LIKELY": "我方多线夹心赛程战略轮换残余强度修正",
    "ENV_OUR_MODERATE_ROTATION_WATCH": "我方多线赛程适度轮换残余强度修正",
    "ENV_OUR_FULL_STRENGTH": "我方焦点战全主力高投入",
    "ENV_OPP_STRATEGIC_ROTATION_LIKELY": "对手多线夹心赛程战略轮换残余强度修正",
    "ENV_OPP_MODERATE_ROTATION_WATCH": "对手适度轮换残余强度修正",
    "ENV_OPP_FULL_STRENGTH": "对手高战意全主力投入",
}

_ROTATION_REASON_ZH = {
    "CUP_BEFORE_LEAGUE_SANDWICH": "夹心赛（下轮联赛硬仗留力）",
    "LEAGUE_BEFORE_UCL_SANDWICH": "夹心赛（下轮欧冠留力）",
    "COACH_CUP_ROTATION_TIER_AFFINITY": "主帅同级杯赛习惯轮换",
    "HIGH_RECENT_LOAD": "近期连续高负荷保护",
    "NEXT_OPP_STRONG_SANDWICH": "下轮迎战强敌战略保留",
    "TIGHT_TURNAROUND_CONGESTION": "96h内连轴高密度赛程",
    "VETERAN_RECOVERY_PROTECTION": "老将负荷保护轮休",
    "STRATEGIC_SQUAD_ROTATION": "多线阵容战略轮换",
}

_TACTICAL_ROLE_ZH = {
    "GK": "门将",
    "CB": "中卫",
    "WB_FB": "边卫/翼卫",
    "FB_4BACK": "边后卫",
    "WB_3BACK": "边翼卫",
    "CM_DM": "中前卫/后腰",
    "DM_ANCHOR": "拖后后腰",
    "CM_B2B": "全能中场",
    "AM_W": "边锋/前腰",
    "ST": "中锋",
    "DEF": "后卫",
    "MID": "中场",
    "FWD": "前锋",
    "SQUAD": "一线队",
}

# === V6.0 Single-Match Radar Axes, Dual-Channel Effort, RL Governance & Anti-Jargon Dictionaries ===
SINGLE_MATCH_AXIS_COMPACT_ZH: Dict[str, str] = {
    "finishing": "终结",
    "creation": "创造",
    "progression": "推进",
    "off_duel": "突破",
    "def_duel": "防守",
    "aerial_pivot": "争顶",
    "physical": "跑动",
    "ball_security": "稳健",
    "gk_shot_stopping": "扑救",
    "gk_sweeping_claims": "出击",
    "pass_accuracy": "出球",
}

SINGLE_MATCH_GK_AXIS_COMPACT_ZH: Dict[str, str] = {
    "gk_shot_stopping": "扑救",
    "gk_sweeping_claims": "出击",
    "pass_accuracy": "出球",
    "progression": "长传",
    "ball_security": "稳健",
}

SINGLE_MATCH_AXIS_FULL_ZH: Dict[str, str] = {
    "finishing": "终结效率",
    "creation": "机会创造",
    "progression": "传导推进",
    "off_duel": "进攻对抗",
    "def_duel": "防守对抗",
    "aerial_pivot": "空中支点",
    "physical": "跑动覆盖",
    "ball_security": "控球稳健",
    "gk_shot_stopping": "门线扑救",
    "gk_sweeping_claims": "出击制空",
    "pass_accuracy": "短传出球",
}

_EFFORT_CHANNEL_ZH: Dict[str, str] = {
    "OPTICAL_DIRECT": "📡 光学追踪实测",
    "EVENT_LOCOMOTOR_PROXY": "📊 赛事动作估算",
    "GK_EXEMPT": "🟢 门将低代谢豁免",
    "UNRATED_CAMEO": "短时登场样本不足",
}

_DIVERGENCE_CODE_ZH: Dict[str, str] = {
    "CROSS_ROLE_BOOST_PRIMARY_SLIP": "⚖️ 功过并存·攻强守漏",
    "CROSS_ROLE_BOOST_PRIMARY_SOLID": "✨ 兼顾有余·跨责加分",
    "PRIMARY_OVERPERFORM": "🌟 主责突出",
    "PRIMARY_UNDERPERFORM": "📉 主责吃紧",
    "PRIMARY_TIGHT_PRESSURE": "➖ 局部承压·对抗偏紧",
    "CONTEXT_CONSERVED_ON_PLAN": "🛡️ 情境留力·按部署执行",
    "PRIMARY_SOLID_MATCH": "✅ 主责稳健",
    "UNRATED_CAMEO": "短时亮相（不作主责评级）",
}

_RL_ACTION_ZH: Dict[str, str] = {
    "A0_REST": "建议本轮轮休",
    "A1_BENCH_SUB": "建议替补登场（≤30m）",
    "A2_STARTER_TACTICAL_CAP": "建议首发·60m保护换下",
    "A3_STARTER_FULL": "状态充沛·可打满90m",
    "GK_AVAILABLE_90M": "门将低代谢豁免（可打满90m）",
    "GK_MEDICAL_GATE10_CHECK": "门将伤情需队医复核",
    "UNAVAILABLE_OUT": "伤停缺阵不可出战",
}

_RL_POLICY_MODE_ZH: Dict[str, str] = {
    "OFFLINE_RL_MBDP_ACTIVE": "生理动力学规划模型生效",
    "OFFLINE_RL_PEVI_ACTIVE": "保守策略价值模型生效",
    "CONSERVATIVE_RULE_FALLBACK": "稳健体能规则护航",
}

_EFFORT_ALERT_ZH: Dict[str, str] = {
    "OPTICAL_EFFORT_DROP_CONFIRMED": "光学跑动显著低于场景预期",
    "EFFORT_DOWNGRADE_CONFIRMED": "持续跑动覆盖低于场景预期",
    "PROXY_WATCH_SOFT": "单场覆盖偏低（软提醒·待观察）",
    "ABOVE_CONTEXT_EXPECTATION": "跑动覆盖高于场景预期",
    "CONSERVED_ON_PLAN": "按赛程/比分部署合理降速",
    "ON_CONTEXT_EXPECTATION": "跑动覆盖贴合场景预期",
    "EFFORT_NORMAL": "跑动覆盖处于正常区间",
    "GK_EXEMPT": "门将低代谢豁免",
    "UNRATED_CAMEO": "出场不足15m暂不评估",
}

_MATURITY_TIER_ZH: Dict[str, str] = {
    "CORE_ESTABLISHED": "核心稳定样本",
    "PROSPECT_SMALL_SAMPLE": "小样本观察",
}

_SAMPLE_RELIABILITY_ZH: Dict[str, str] = {
    "HIGH": "完整时长样本",
    "MEDIUM": "中等时长样本",
    "LOW_SUB_SHRUNK": "短时替补收缩口径",
    "UNRATED_CAMEO": "短时亮相（不作单场雷达评级）",
}

_ADHERENCE_ZH = {
    "EXECUTED_AS_PLANNED": "整体按赛前战术预案平稳落地",
    "PRE_MATCH_FORMATION_SWITCH": "主帅赛前主动变阵应对",
    "SIGNIFICANT_HALFTIME_CORRIDOR_PIVOT": "中场休息完成明显主攻走廊转移",
    "CHANNEL_EXECUTION_DRIFT": "场上实际进攻落点较赛季常态明显偏移",
}

_MISSING_FACTOR_LOGGED: set = set()


def fmt_quadrant_short_zh(quad: Any) -> str:
    s = str(quad or "").strip()
    return _QUADRANT_SHORT_ZH.get(s, fmt_quadrant_zh(s))


def fmt_radar_axis_zh(axis_key: Any, *, is_gk: bool = False, compact: bool = True) -> str:
    k = str(axis_key or "").strip()
    if compact:
        if is_gk and k in SINGLE_MATCH_GK_AXIS_COMPACT_ZH:
            return SINGLE_MATCH_GK_AXIS_COMPACT_ZH[k]
        return SINGLE_MATCH_AXIS_COMPACT_ZH.get(k, k)
    if is_gk and k == "progression":
        return "长传发动"
    return SINGLE_MATCH_AXIS_FULL_ZH.get(k, k)


def fmt_effort_channel_zh(channel: Any) -> str:
    return _EFFORT_CHANNEL_ZH.get(str(channel or "").strip(), "📊 赛事动作估算")


def fmt_divergence_code_zh(code: Any) -> str:
    return _DIVERGENCE_CODE_ZH.get(str(code or "").strip(), "✅ 主责稳健")


def fmt_rl_action_zh(action: Any) -> str:
    return _RL_ACTION_ZH.get(str(action or "").strip(), "按常规体能节奏使用")


def fmt_rl_policy_mode_zh(mode: Any) -> str:
    return _RL_POLICY_MODE_ZH.get(str(mode or "").strip(), "稳健体能规则护航")


def fmt_effort_alert_zh(code: Any) -> str:
    return _EFFORT_ALERT_ZH.get(str(code or "").strip(), "跑动覆盖处于正常区间")


def fmt_maturity_tier_zh(tier: Any) -> str:
    return _MATURITY_TIER_ZH.get(str(tier or "").strip(), "常规样本")


def fmt_sample_reliability_zh(rel: Any) -> str:
    return _SAMPLE_RELIABILITY_ZH.get(str(rel or "").strip(), "常规样本")


def fmt_depth_warning_zh(code: Any) -> str:
    c = str(code or "").strip()
    if c == "SEVERE_DEPTH_DROP_WARNING":
        return "⚠️ 替补深度断层警示（慎做大幅轮换）"
    return ""


def fmt_fifa_window_alert_zh(active: Any) -> str:
    return "🌍 国际比赛日窗口归队（赛前需队医核查国家队消耗）" if bool(active) else ""


def fmt_cf_freshness_zh(cf_n: Any) -> str:
    """Format 0m/30m/60m/90m counterfactual next-match freshness cleanly (never prints raw dicts)."""
    if not isinstance(cf_n, dict) or not cf_n:
        return "—"
    parts: list[str] = []
    for k in ("0m", "30m", "60m", "90m"):
        entry = cf_n.get(k)
        val = entry.get("next_freshness") if isinstance(entry, dict) else entry
        if val is not None:
            try:
                parts.append(f"{float(val):.1f}")
            except Exception:
                parts.append("—")
        else:
            parts.append("—")
    return " / ".join(parts)


def is_sandwich_rotation(rot_starters: Any) -> bool:
    """Return True iff rotated starters include a genuine sandwich/cup/congestion reason code."""
    if not rot_starters:
        return False
    items = [rot_starters] if isinstance(rot_starters, dict) else list(rot_starters)
    for r in items:
        codes = (r.get("reason_codes") or []) if isinstance(r, dict) else []
        if any(any(tok in str(c).upper() for tok in ("SANDWICH", "CUP", "CONGESTION")) for c in codes):
            return True
    return False


def fmt_context_tag_zh(
    *,
    is_starter: bool,
    minutes: int,
    sub_on_min: int = 0,
    entry_gd: Optional[float] = None,
    w_lead2_plus: float = 0.0,
    hours_to_next: Optional[float] = None,
    next_opponent_name: str = "",
    c_sched_player: float = 0.0,
    is_prematch: bool = False,
) -> str:
    """Human-friendly Chinese context tag explaining schedule conservation & on-pitch game state."""
    parts: list[str] = []
    if is_prematch:
        if not is_starter and minutes > 0:
            est_on = max(90 - int(minutes), 55)
            parts.append(f"预计{est_on}'替补")
        elif int(minutes) < 45 and int(minutes) > 0:
            parts.append("短时替补口径")
    else:
        if not is_starter:
            gd_s = ""
            if entry_gd is not None:
                gd_i = int(round(float(entry_gd)))
                if gd_i > 0:
                    gd_s = f"(+{gd_i}领先)"
                elif gd_i < 0:
                    gd_s = f"({gd_i}落后)"
                else:
                    gd_s = "(平局)"
            parts.append(f"{int(sub_on_min)}'入场{gd_s}")
        elif int(minutes) < 55:
            parts.append(f"首发{int(minutes)}m早换")
        if w_lead2_plus >= 0.50:
            parts.append("大比分领先控场")

    if hours_to_next is not None and float(hours_to_next) <= 108.0 and c_sched_player >= 0.10:
        opp_s = f"战{next_opponent_name}" if next_opponent_name else "迎下轮"
        parts.append(f"{int(round(float(hours_to_next)))}h{opp_s}留力")
    elif c_sched_player >= 0.16:
        parts.append("多线赛程留力")

    return " · ".join(parts) if parts else ("短时替补口径" if (int(minutes) < 45 and int(minutes) > 0) else "常规竞争局面")


def fmt_style_code_zh(code: Any) -> str:
    return _STYLE_CODE_ZH.get(str(code or ""), "攻守均衡")


def fmt_adaptation_role_zh(code: Any) -> str:
    return _ADAPTATION_ROLE_ZH.get(str(code or ""), "主帅专项战术部署")


def fmt_clash_code_zh(code: Any) -> str:
    return _CLASH_CODE_ZH.get(str(code or ""), "中场均势博弈")


def fmt_environment_posture_zh(code: Any) -> str:
    return _POSTURE_ZH.get(str(code or ""), "常规全主力态势")


def fmt_stakes_zh(code: Any) -> str:
    return _STAKES_ZH.get(str(code or ""), "常规抢分阶段")


def fmt_sandwich_zh(code: Any) -> str:
    return _SANDWICH_ZH.get(str(code or ""), "常规赛程节奏")


def fmt_corridor_zh(corridor: Any) -> str:
    return _CORRIDOR_ZH.get(str(corridor or "").lower(), "中路")


def fmt_gate10_prompt_zh(code: Any) -> str:
    return _GATE10_PROMPT_ZH.get(str(code or ""), "核实俱乐部赛前战意与非公开轮换安排")


def fmt_adherence_zh(code: Any) -> str:
    return _ADHERENCE_ZH.get(str(code or ""), "整体执行平稳")


def fmt_rotation_reasons_zh(codes: Any) -> str:
    if not codes:
        return "多线赛程战略轮休"
    labels = [_ROTATION_REASON_ZH.get(str(c), str(c)) for c in codes]
    return " · ".join(dict.fromkeys(labels))


def fmt_tactical_role_zh(role: Any, fallback_line: Any = "") -> str:
    r = str(role or "").strip()
    if r in _TACTICAL_ROLE_ZH:
        return _TACTICAL_ROLE_ZH[r]
    fl = str(fallback_line or "").strip().upper()
    return _TACTICAL_ROLE_ZH.get(fl, r or fl or "—")


def fmt_what_if_title_zh(code: Any, meta: Optional[Dict[str, Any]] = None) -> str:
    c = str(code or "")
    m = meta or {}
    if c == "ALT_COACH_SECONDARY_FORMATION":
        alt = m.get("alt_formation") or "备选阵型"
        return f"备选变阵情景（切至 {alt}）"
    if c == "FULL_STRENGTH_NO_ROTATION":
        restored = m.get("restored_starters") or []
        names = [
            str(x.get("player_name") if isinstance(x, dict) else x)
            for x in restored
            if (x.get("player_name") if isinstance(x, dict) else x)
        ]
        if names:
            return f"全主力硬拼情景（回归 {'、'.join(names[:3])}）"
        return "全主力硬拼情景（拒绝留力）"
    if c == "PROTECTIVE_ROTATION_3_STARTERS":
        rested = m.get("rested_candidates") or []
        suffix = f"（轮休 {', '.join(rested[:2])} 等）" if rested else "（轮休 3 名高负荷主力）"
        return f"主力轮换保护情景{suffix}"
    if c == "CUSTOM_WHAT_IF":
        parts = []
        if m.get("formation"):
            parts.append(f"变阵 {m['formation']}")
        if m.get("rest_players"):
            parts.append(f"轮休 {', '.join(m['rest_players'][:3])}")
        return f"指定推演情景（{' · '.join(parts)}）" if parts else "指定战术推演情景"
    return "战术/轮换对比情景"


def fmt_factor_contribution_zh(fc: Dict[str, Any]) -> Dict[str, str]:
    """
    Resilient presentation formatter for any Engine FactorContribution.
    Sign-aware for directional tactical factors; unknown future codes gracefully fall back
    to clean neutral Chinese domain/target phrasing.
    """
    code = str(fc.get("factor_code") or "")
    domain = _DOMAIN_ZH.get(str(fc.get("domain") or ""), "综合修正")
    target = _TARGET_ZH.get(str(fc.get("target_metric") or ""), "本场预期")
    val = float(fc.get("value", 0.0))
    mode = str(fc.get("mode") or "delta")

    label = _FACTOR_CODE_ZH.get(code)
    if code == "OPP_PRESSURE_PPDA_TRANSMISSION":
        ev = fc.get("evidence") or {}
        if ev.get("opp_avg_tilt") is not None and float(ev.get("opp_avg_tilt")) < 0.44:
            label = "对手中低位紧逼围抢对出球失误传导"
    elif code == "TACTICAL_ATTACK_POSSESSION_VS_COMPACT_LOW_BLOCK":
        label = "破密集铁桶阵进攻空间压缩" if val < 1.0 else "破密防体系进攻转化红利"
    elif code == "TACTICAL_DEFENSE_POSSESSION_VS_COMPACT_LOW_BLOCK":
        label = "对手低位反击对我方防线考验" if val > 1.0 else "对手低位防反受制·我方防线减压"
    elif code == "TACTICAL_ATTACK_POSSESSION_VS_HIGH_PRESS":
        label = "高位对攻战进攻转换红利" if val >= 1.0 else "对手高压逼抢压制我方进攻组织"
    elif code == "TACTICAL_DEFENSE_POSSESSION_VS_HIGH_PRESS":
        label = "高位对攻战防线身后风险" if val > 1.0 else "高位反压制有效封锁对手进攻"
    elif code == "OPP_ROTATION_ATT_GAIN":
        label = "对手战略轮换带来的防线松动红利" if val >= 1.0 else "对手轮换防线补强带来的进攻收窄"
    elif code == "OPP_ROTATION_DEF_GAIN":
        label = "对手战略轮换带来的防守减压收益" if val <= 1.0 else "对手轮换生力军冲击带来的防线承压"
    if not label:
        if code and code not in _MISSING_FACTOR_LOGGED:
            from src.common.logging_setup import get_logger

            _MISSING_FACTOR_LOGGED.add(code)
            get_logger("app.rendering.theme").info(
                "Auto-discovered new engine factor_code=%s (domain=%s); using resilient neutral Chinese fallback",
                code,
                fc.get("domain"),
            )
        label = f"{domain}因素对{target}的自动修正"

    if mode == "multiplier":
        pct = (val - 1.0) * 100.0
        impact = f"{pct:+.1f}%"
    elif str(fc.get("unit") or "") == "goals":
        impact = f"{val:+.2f} 球"
    elif str(fc.get("unit") or "") == "km":
        impact = f"{val * 100.0:+.1f}%"
    else:
        impact = f"{val * 100.0:+.1f}%"

    return {"domain_zh": domain, "label_zh": label, "target_zh": target, "impact_zh": impact}


def build_base_html_css(accent_hex: str = "#C8102E", header_gradient: str = "linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #7F1D1D 100%)") -> str:
    """Unified zero-CDN CSS stylesheet shared across Full, Preview, and Review HTML deliverables."""
    return f"""
  :root {{
    --bg: #F8FAFC; --card: #FFFFFF; --text: #0F172A; --muted: #64748B; --border: #E2E8F0;
    --accent: {accent_hex}; --red: #C8102E; --blue: #2563EB; --teal: #0D9488; --amber: #D97706; --green: #16A34A;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: {FONT_STACK}; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .container {{ max-width: 1440px; margin: 0 auto; padding: 24px 20px 60px; }}
  header {{ background: {header_gradient}; color: #FFF; padding: 26px 30px; border-radius: 16px; margin-bottom: 22px; }}
  header h1 {{ margin: 0 0 8px; font-size: 23px; }}
  header .sub {{ color: #CBD5E1; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 21px; font-weight: 700; margin-top: 4px; }}
  section {{ margin-bottom: 30px; }}
  h2 {{ font-size: 19px; border-left: 4px solid var(--accent); padding-left: 10px; margin: 0 0 14px; }}
  h3 {{ font-size: 15.5px; margin: 0 0 10px; color: #1E293B; }}
  h4 {{ font-size: 13.5px; margin: 12px 0 6px; color: #334155; }}
  .grid-2 {{ display: grid; grid-template-columns: minmax(340px, 1fr) minmax(380px, 1.15fr); gap: 18px; align-items: start; }}
  .grid-2-wide {{ display: grid; grid-template-columns: minmax(340px, 0.95fr) minmax(420px, 1.35fr); gap: 18px; align-items: start; }}
  @media (max-width: 1020px) {{ .grid-2, .grid-2-wide {{ grid-template-columns: 1fr; }} }}
  .chart-card, .table-card, .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .chart-card svg, .card svg {{ width: 100%; height: auto; display: block; }}
  .table-scroll {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #F1F5F9; text-align: left; white-space: nowrap; }}
  th {{ background: #F8FAFC; color: #475569; font-weight: 600; position: sticky; top: 0; }}
  .muted {{ color: var(--muted); font-size: 11px; }}
  .muted-sm {{ color: var(--muted); font-size: 11px; white-space: normal; min-width: 170px; }}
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
  .badge-blue {{ background: #DBEAFE; color: #1D4ED8; }}
  .line-section {{ margin-bottom: 20px; }}
  .gate-card {{ background: #FFFBEB; border: 1px solid #FDE68A; border-radius: 12px; padding: 16px 20px; margin-top: 20px; }}
  .empty {{ padding: 20px; text-align: center; color: var(--muted); background: #F8FAFC; border-radius: 10px; }}
  .cue-desk {{ background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%); border: 1.5px solid #CBD5E1; border-radius: 14px; padding: 18px 22px; margin-bottom: 22px; }}
  .cue-desk .pitch {{ font-size: 14.5px; font-weight: 600; color: #0F172A; margin: 0 0 12px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .spot-card {{ background: #FFFFFF; border: 1px solid var(--border); border-radius: 11px; padding: 12px 14px; }}
  .spot-card .tag {{ font-size: 11px; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.3px; }}
  .spot-card .name {{ font-size: 15px; font-weight: 700; margin: 3px 0; }}
  .spot-card .hl {{ font-size: 12.5px; color: #1E293B; font-weight: 600; }}
  .spot-card .dt {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
  .panel-pos {{ background: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 12px; padding: 14px 16px; }}
  .panel-neg {{ background: #FEF2F2; border: 1px solid #FECACA; border-radius: 12px; padding: 14px 16px; }}
  .panel-info {{ background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px; padding: 14px 16px; }}
  .insight-card {{ background: #FFFFFF; border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 10px; padding: 12px 14px; }}
  .insight-card .cat {{ font-size: 11px; font-weight: 700; color: var(--accent); }}
  .insight-card .ttl {{ font-size: 13.5px; font-weight: 700; margin: 3px 0 4px; color: #0F172A; }}
  .insight-card p {{ margin: 0; font-size: 12.2px; color: #334155; }}
  .scenario-card {{ background: #FFFFFF; border: 1px solid var(--border); border-top: 3px solid var(--blue); border-radius: 11px; padding: 14px 16px; }}
  .scenario-card.risk {{ border-top-color: var(--red); }}
  .scenario-card.fast {{ border-top-color: var(--green); }}
  .scenario-card ul {{ margin: 8px 0; padding-left: 18px; font-size: 12.3px; color: #334155; }}
  .timeline-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; }}
  .timeline-list li {{ font-size: 12.5px; padding: 6px 10px; background: #F8FAFC; border-left: 3px solid #94A3B8; border-radius: 6px; }}
  .timeline-list li.ev-goal {{ border-left-color: #16A34A; background: #F0FDF4; }}
  .timeline-list li.ev-warn {{ border-left-color: #DC2626; background: #FEF2F2; }}
  .wrap-cell {{ white-space: normal; min-width: 180px; }}
  .radar-toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 12px; }}
  .radar-pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .radar-pill {{ border: 1px solid #CBD5E1; background: #F8FAFC; color: #334155; padding: 4px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 600; cursor: pointer; }}
  .radar-pill.active {{ background: var(--accent); color: #FFFFFF; border-color: var(--accent); }}
  .radar-toggles {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; color: #334155; }}
  .radar-toggles label {{ display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }}
  .radar-row-btn {{ cursor: pointer; }}
  .radar-row-btn:hover {{ background: #F1F5F9; }}
  .radar-row-btn.selected {{ background: #EFF6FF; }}
  .badge-amber-contrast {{ background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; }}
"""
