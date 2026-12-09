from __future__ import annotations

from typing import Any, Dict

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
}


def fmt_val(val: Any, fmt: str = "{:.2f}") -> str:
    if val is None:
        return "—"
    try:
        return fmt.format(float(val))
    except Exception:
        return str(val)


def fmt_axis_raw(ax_key: str, val: float) -> str:
    if ax_key == "half_pitch_tilt":
        return f"{val:.1%}"
    if ax_key in ("set_play_xg_diff", "finishing_edge", "gk_goals_prevented"):
        return f"{val:+.2f}"
    return f"{val:.2f}"


def fmt_axis_delta(ax_key: str, val: float) -> str:
    if ax_key == "half_pitch_tilt":
        return f"{val:+.1%}"
    return f"{val:+.2f}"


_QUADRANT_ZH: Dict[str, str] = {
    "Q1_FRESH_STRONG": "充沛稳健",
    "Q2_OVERLOAD_RISK": "负荷偏高",
    "Q3_FATIGUE_COLLAPSE": "疲劳高危",
    "Q4_NON_LOAD_DECLINE": "状态异常下滑",
}

_STATUS_ZH: Dict[str, str] = {
    "OVERPERFORMED": "超出预期",
    "UNDERPERFORMED": "低于预期",
    "ON_EXPECTATION": "符合预期",
}

_ROLE_ZH: Dict[str, str] = {
    "GK": "门将",
    "CB": "中卫",
    "WB_FB": "边卫/翼卫",
    "FB_WB": "边卫/翼卫",
    "CM_DM": "中前卫/后腰",
    "DM": "后腰",
    "B2B_CM": "全能中场",
    "AM_W": "边锋/前腰",
    "WING_AM": "边锋/前腰",
    "ST": "中锋",
    "CF": "中锋",
    "DEF": "后卫",
    "MID": "中场",
    "FWD": "前锋",
}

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
    if "→" in s:
        a, b = [x.strip() for x in s.split("→", 1)]
        return f"{fmt_quadrant_zh(a)} → {fmt_quadrant_zh(b)}"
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
    return s.split("(Z=")[0].split("(-")[0].strip() or s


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
"""
