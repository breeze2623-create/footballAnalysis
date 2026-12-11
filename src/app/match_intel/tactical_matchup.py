from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.math_utils import CHANNEL_KEYS, CHANNEL_ZH_MAP, compute_five_channels_from_shots
from src.engine.facade import compute_fixture_importance, compute_schedule_conservation, integrate_team_timeline
from src.storage.repositories import StorageFacade


_FLANK_KEYS = ("Left_Wing", "Left_HalfSpace", "Right_HalfSpace", "Right_Wing")


def _format_channel_focus(ch_map: Optional[Dict[str, Any]], primary_key: str, metric_field: str) -> str:
    """When primary shot channel is Center, append the strongest non-Center flank/half-space for richer tactical contrast."""
    base_zh = CHANNEL_ZH_MAP.get(primary_key, primary_key)
    if primary_key != "Center" or not isinstance(ch_map, dict):
        return base_zh
    sec_key = max(_FLANK_KEYS, key=lambda k: float((ch_map.get(k) or {}).get(metric_field, 0.0)))
    sec_val = float((ch_map.get(sec_key) or {}).get(metric_field, 0.0))
    if sec_val > 0.05:
        return f"{base_zh}+{CHANNEL_ZH_MAP[sec_key]}"
    return base_zh


def _summarize_our_channels(engine1: Dict[str, Any]) -> Dict[str, Any]:
    ch_map = (engine1.get("team_engine1") or {}).get("five_channels") or {} if isinstance(engine1, dict) else {}
    if not ch_map:
        return {"available": False}
    best_att = max(CHANNEL_KEYS, key=lambda k: float((ch_map.get(k) or {}).get("npxg_for", 0.0)))
    best_net = max(CHANNEL_KEYS, key=lambda k: float((ch_map.get(k) or {}).get("npxg_for", 0.0)) - float((ch_map.get(k) or {}).get("npxg_against", 0.0)))
    leakiest = max(CHANNEL_KEYS, key=lambda k: float((ch_map.get(k) or {}).get("npxg_against", 0.0)))
    return {
        "available": True,
        "channels": ch_map,
        "strongest_attack_key": best_att,
        "strongest_attack_zh": _format_channel_focus(ch_map, best_att, "npxg_for"),
        "strongest_net_key": best_net,
        "strongest_net_zh": CHANNEL_ZH_MAP[best_net],
        "leakiest_defense_key": leakiest,
        "leakiest_defense_zh": _format_channel_focus(ch_map, leakiest, "npxg_against"),
    }


def build_pre_match_tactical_matchup(
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    preview_core: Dict[str, Any],
    opp_profile: Dict[str, Any],
    player_dossier: Dict[str, Any],
    engine3_tactical: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build Bidirectional Pre-Match Tactical Analysis considering BOTH teams across 5 MECE dimensions:
    1) Formation & Spatial Channels
    2) Possession & Territorial Control (Tilt)
    3) High Press vs Build-up Resistance (PPDA)
    4) Set Pieces & Aerial Duels
    5) Physical Tempo, Rest Diff & 60m Substitution Chess
    """
    our_name = str(cfg.get("team_name", "我方"))
    opp_name = str(opp_profile.get("opponent_name") or (preview_core.get("fixture") or {}).get("opponent", "对手"))
    is_home = bool((preview_core.get("fixture") or {}).get("is_home", True))
    venue_zh = "主场" if is_home else "客场"

    t1 = engine1.get("team_engine1", {}) if isinstance(engine1, dict) else {}
    exp = preview_core.get("match_expected") or {}
    exp_raw = exp.get("raw_metrics") or {}
    exp_hl = exp.get("headline") or {}
    fat = exp.get("fatigue_adjustment") or {}
    pm_ctx = preview_core.get("pre_match_readiness_context") or {}
    opp_m = opp_profile.get("tactical_metrics") or {}
    opp_b = exp.get("opponent_baseline") or {}
    opp_tier = opp_profile.get("data_tier", "BASELINE_FALLBACK")

    our_form = player_dossier.get("projected_formation") or "4-3-3"
    opp_form = opp_profile.get("primary_formation") or "未入库(基准推演)"
    our_ch = _summarize_our_channels(engine1)
    opp_ch = opp_profile.get("five_channels")

    # 1. Match Tone Classification (aligned with Engine 3 clash_code and opponent half-pitch tilt)
    exp_tilt = float(exp_raw.get("half_pitch_tilt", 0.50))
    exp_net = float(exp_hl.get("expected_net_npxg", 0.0))
    exp_ppda = float(exp_raw.get("proxy_ppda", 11.0))
    opp_tilt_val = float(opp_m["avg_half_pitch_tilt"]) if opp_m.get("avg_half_pitch_tilt") is not None else None
    opp_ppda_val = float(opp_m["avg_proxy_ppda"]) if opp_m.get("avg_proxy_ppda") is not None else None
    opp_true_high_press = bool(opp_ppda_val is not None and opp_ppda_val <= 9.5 and (opp_tilt_val is None or opp_tilt_val >= 0.44))
    tf = ((engine3_tactical or {}).get("tactical_field") or {}) if isinstance(engine3_tactical, dict) else {}
    e3_clash = str(tf.get("clash_code") or "")
    cc = (tf.get("channel_coupling") or {}) if tf.get("available") else {}
    coupled_att_zh = ""
    coupled_def_zh = ""
    if cc.get("available"):
        p_exp = str(cc.get("our_primary_exploit_channel") or "")
        s_exp = str(cc.get("our_secondary_flank_exploit") or "")
        p_thr = str(cc.get("opp_primary_counter_channel") or "")
        s_thr = str(cc.get("opp_secondary_flank_counter") or "")
        if p_exp:
            if p_exp == "Center" and s_exp and s_exp != "Center":
                coupled_att_zh = f"{CHANNEL_ZH_MAP.get(p_exp, p_exp)}+{CHANNEL_ZH_MAP.get(s_exp, s_exp)}"
            else:
                coupled_att_zh = CHANNEL_ZH_MAP.get(p_exp, p_exp)
        if p_thr:
            if p_thr == "Center" and s_thr and s_thr != "Center":
                coupled_def_zh = f"{CHANNEL_ZH_MAP.get(p_thr, p_thr)}+{CHANNEL_ZH_MAP.get(s_thr, s_thr)}"
            else:
                coupled_def_zh = CHANNEL_ZH_MAP.get(p_thr, p_thr)
        if our_ch.get("available"):
            our_ch["season_strongest_attack_zh"] = our_ch.get("strongest_attack_zh")
            our_ch["season_leakiest_defense_zh"] = our_ch.get("leakiest_defense_zh")
            if coupled_att_zh:
                our_ch["strongest_attack_zh"] = coupled_att_zh
                our_ch["strongest_attack_key"] = p_exp
            if coupled_def_zh:
                our_ch["leakiest_defense_zh"] = coupled_def_zh
                our_ch["leakiest_defense_key"] = p_thr
            our_ch["coupled_from_engine3"] = True

    if e3_clash == "POSSESSION_VS_COMPACT_LOW_BLOCK" or (exp_tilt >= 0.55 and opp_tilt_val is not None and opp_tilt_val <= 0.44):
        tone = f"{venue_zh}控球压制·阵地破密战"
    elif exp_tilt >= 0.55 and exp_net >= 0.30:
        tone = f"{venue_zh}控球压制·阵地破密战"
    elif exp_tilt <= 0.45 and exp_net <= -0.15:
        tone = f"{venue_zh}承压守转·高效防反考验"
    elif exp_ppda <= 9.5 and opp_true_high_press:
        tone = "双高位逼抢·中场高速转换对攻"
    elif abs(exp_net) <= 0.25:
        tone = "势均力敌拉锯·细节与换人决胜"
    else:
        tone = f"{venue_zh}主动掌控·节奏主导博弈"

    # 2. Five Bidirectional Axes
    axes_matrix: List[Dict[str, Any]] = []

    # Axis 1: Formation & Channels (SSoT aligned with Engine 3.5 channel_coupling)
    season_att_ch = our_ch.get("season_strongest_attack_zh") or our_ch.get("strongest_attack_zh", "中肋通道") if our_ch.get("available") else "常规阵地"
    our_att_ch = coupled_att_zh or (our_ch.get("strongest_attack_zh", "中肋通道") if our_ch.get("available") else "常规阵地")
    our_leak_ch = coupled_def_zh or (our_ch.get("leakiest_defense_zh", "肋部转换") if our_ch.get("available") else "转换身后")
    if opp_ch:
        opp_att_label = _format_channel_focus(opp_ch.get("channels"), str(opp_ch.get("strongest_attack_channel", "")), "npxg_for")
        opp_leak_label = _format_channel_focus(opp_ch.get("channels"), str(opp_ch.get("leakiest_defense_channel", "")), "npxg_against")
        opp_side_str = f"常用 {opp_form}；进攻主通道「{opp_att_label}」，防守失位高发「{opp_leak_label}」"
        ch_verdict = f"结合双方通道耦合，重点沿「{our_att_ch}」精准冲击对手「{opp_leak_label}」软肋，同时严防对手沿「{opp_att_label}」反击我方「{our_leak_ch}」。"
    elif opp_tier != "BASELINE_FALLBACK":
        opp_side_str = f"近期常用 {opp_form}（{'·'.join(opp_profile.get('style_tags', [])[:2])}）；场均失 NPxG {opp_m.get('avg_npxg_against', '—')}"
        ch_verdict = f"{our_form} 对位 {opp_form}：发挥我方「{our_att_ch}」主攻火力，同时在「{our_leak_ch}」配置协防保护。"
    else:
        opp_side_str = f"无近场阵型语料；联赛防守基准失 xG {opp_b.get('opp_smoothed_xg_against', 1.32):.2f}/场"
        ch_verdict = f"立足我方 {our_form} 与「{our_att_ch}」优势通道组织强攻，并重点补强「{our_leak_ch}」防反保护。"

    our_axis1_desc = (
        f"常用 {our_form}；本场耦合最优突破口「{our_att_ch}」（赛季常态「{season_att_ch}」），重点防线协防「{our_leak_ch}」"
        if (coupled_att_zh and season_att_ch and coupled_att_zh != season_att_ch)
        else f"常用 {our_form}；进攻最强「{our_att_ch}」，防守失位最多「{our_leak_ch}」"
    )
    axes_matrix.append({
        "dimension": "1. 阵型与空间通道对位",
        "our_side": our_axis1_desc,
        "opp_side": opp_side_str,
        "verdict": ch_verdict,
    })

    # Axis 2: Possession & Territorial Tilt
    our_tilt = float(t1.get("avg_half_pitch_tilt", 0.50))
    if opp_m.get("avg_half_pitch_tilt") is not None:
        opp_tilt = float(opp_m["avg_half_pitch_tilt"])
        opp_poss = float(opp_m.get("avg_possession_pct", 50.0))
        opp_ctrl_str = f"近场均控球 {opp_poss:.1f}%｜半场倾斜 {opp_tilt:.1%}"
        if exp_tilt >= opp_tilt + 0.04:
            ctrl_v = f"{our_name} 将掌握球权与阵地主动（预期倾斜 {exp_tilt:.1%}），须警惕攻防转换时中卫身后大片空间。"
        elif opp_tilt >= exp_tilt + 0.04:
            ctrl_v = f"{opp_name} 更习惯前压控盘（倾斜 {opp_tilt:.1%}），{our_name} 可适度诱导对手压上后打纵深直塞。"
        else:
            ctrl_v = f"双方阵地压制势均力敌（我方预期 {exp_tilt:.1%} vs 对手 {opp_tilt:.1%}），中场第一脚推进成功率决定主控权。"
    else:
        opp_ctrl_str = f"联赛基准攻防 {opp_b.get('opp_smoothed_xg_for', 1.32):.2f} / {opp_b.get('opp_smoothed_xg_against', 1.32):.2f}"
        ctrl_v = f"本场预期半场倾斜 {exp_tilt:.1%}（赛季均值 {our_tilt:.1%}），{'有望将对手压回深区' if exp_tilt >= 0.53 else '预计呈均势或防反格局'}。"

    axes_matrix.append({
        "dimension": "2. 控球权与半场压制",
        "our_side": f"赛季半场倾斜 {our_tilt:.1%} → 本场预期 {exp_tilt:.1%}",
        "opp_side": opp_ctrl_str,
        "verdict": ctrl_v,
    })

    # Axis 3: High Press vs Buildup (PPDA)
    our_ppda = float(t1.get("avg_proxy_ppda", 11.0))
    ppda_mult = float(fat.get("ppda_multiplier", 1.0))
    if opp_ppda_val is not None:
        opp_ppda = opp_ppda_val
        opp_press_str = f"近场压迫强度 PPDA {opp_ppda:.1f}，对抗密度 {opp_m.get('avg_duels_density', 0):.0f}"
        if opp_true_high_press:
            press_v = f"对手前场逼抢很凶（PPDA {opp_ppda:.1f}，前场压制 {opp_tilt_val:.1%}），我方后场出球需防失误；受赛程消耗影响，我方本场更适合分段施压而非全场死抢。" if opp_tilt_val is not None else f"对手前场逼抢很凶（PPDA {opp_ppda:.1f}），我方后场出球需防失误；受赛程消耗影响，我方本场更适合分段施压而非全场死抢。"
        elif opp_ppda <= 9.5 and opp_tilt_val is not None and opp_tilt_val < 0.44:
            press_v = f"对手虽以低位落位为主（半场倾斜仅 {opp_tilt_val:.1%}），但本方半场围抢凶狠（PPDA {opp_ppda:.1f}，高强度肉搏）；我方在肋部背身接球须加快一脚出球节奏，避免落入局部包夹陷阱。"
        else:
            press_v = f"对手逼抢偏温和（PPDA {opp_ppda:.1f}），我方中后场从容组织空间充裕；可在前30分钟加强前场反抢直接制造机会。"
    else:
        opp_press_str = "暂缺对手近场逼抢样本"
        press_v = f"我方预期压迫强度 PPDA {exp_ppda:.1f}（赛季常态 {our_ppda:.1f}），{'受赛程消耗拖累，建议中区设陷阱抢断' if ppda_mult >= 1.05 else '体能充沛，具备持续前场施压资本'}。"

    axes_matrix.append({
        "dimension": "3. 高位压迫与后场出球",
        "our_side": f"赛季 PPDA {our_ppda:.1f}，本场预期 {exp_ppda:.1f}",
        "opp_side": opp_press_str,
        "verdict": press_v,
    })

    # Axis 4: Set Pieces & Aerial
    our_sp_tot = float(t1.get("set_play_xg_diff_total", 0.0))
    exp_sp_diff = float(exp_raw.get("set_play_xg_diff", 0.0))
    if opp_m.get("avg_set_play_xg_for") is not None:
        opp_sp_str = f"近场定位球场均攻 {opp_m['avg_set_play_xg_for']:.2f} / 丢 {opp_m['avg_set_play_xg_against']:.2f} 预期进球"
        sp_v = (
            f"我方本场单场定位球净预期 {exp_sp_diff:+.2f}，而对手定位球防守场均要丢 {opp_m['avg_set_play_xg_against']:.2f} 预期进球，"
            + ("角球与前场任意球是破密集的绝佳武器。" if exp_sp_diff >= 0.06 or opp_m["avg_set_play_xg_against"] >= 0.35 else "死球防守盯人与二点保护不容疏漏。")
        )
    else:
        opp_sp_str = "暂缺对手近期定位球细分数据"
        sp_v = f"我方赛季累计定位球净差 {our_sp_tot:+.2f}，本场单场预期 {exp_sp_diff:+.2f}，{'具备死球得分红利' if exp_sp_diff >= 0.05 else '须守牢角球前点与后点空当'}。"

    axes_matrix.append({
        "dimension": "4. 定位球与高空攻防",
        "our_side": f"赛季累计净差 {our_sp_tot:+.2f}｜本场预期 {exp_sp_diff:+.2f}",
        "opp_side": opp_sp_str,
        "verdict": sp_v,
    })

    # Axis 5: Physical Tempo, Rest & Rotation Chess
    up = engine2.get("upcoming_schedule", {}) if isinstance(engine2, dict) else {}
    rest_h = up.get("rest_hours_before_next_match", up.get("rest_hours_since_last_match"))
    rest_diff = up.get("rest_diff_vs_opponent_hours")
    from src.app.rendering.theme import resolve_starting_60m_protection_names

    rot = pm_ctx.get("rotation_plan", {}) if isinstance(pm_ctx, dict) else {}
    q2_list = resolve_starting_60m_protection_names(player_dossier, pm_ctx, limit=3)
    red_list = [x["player_name"] for x in rot.get("rest_or_medical_red", [])]
    opp_unavail = [u["player_name"] for u in opp_profile.get("unavailable_players", [])][:5]

    our_phys_str = (
        f"赛前休整 {rest_h if rest_h is not None else '—'} 小时"
        + (f"（比对手{'多' if rest_diff >= 0 else '少'}歇 {abs(rest_diff):.0f} 小时）" if rest_diff is not None else "")
        + (f"；需控时保护：{'、'.join(q2_list[:3])}" if q2_list else "")
        + (f"；高危预警：{'、'.join(red_list[:2])}" if red_list else "")
    )
    opp_phys_str = (
        f"近5场走势 {opp_profile.get('recent_record', {}).get('form_string') or '—'}"
        + (f"，伤停：{'、'.join(opp_unavail)}" if opp_unavail else "，暂无伤停报告")
    )
    if rest_diff is not None and rest_diff <= -24.0:
        phys_v = f"我方比对手少歇 {abs(rest_diff):.0f} 小时，下半场60分钟后的体能管理很关键，开局不宜盲目消耗、须果断启用替补。"
    elif rest_diff is not None and rest_diff >= 24.0:
        phys_v = f"我方比对手多歇 {rest_diff:.0f} 小时，60分钟后可通过提速与前场逼抢放大体能优势。"
    elif q2_list or red_list:
        phys_v = f"双方休整接近，但我方个别主力负荷偏高（{'、'.join((red_list + q2_list)[:3])}），下半场换人节奏将左右胜负。"
    else:
        phys_v = "我方整体体能结构均衡，90分钟攻防延续性有保障。"

    axes_matrix.append({
        "dimension": "5. 体能节奏与换人博弈",
        "our_side": our_phys_str,
        "opp_side": opp_phys_str,
        "verdict": phys_v,
    })

    # 3. Key 1v1 / Positional Battles (strictly excluding confirmed unavailable opponent players!)
    key_battles: List[Dict[str, str]] = []
    proj_xi = player_dossier.get("projected_xi") or []
    opp_kp = opp_profile.get("key_players") or {}
    our_fwds = [p for p in proj_xi if p["line"] in ("FWD", "MID")]
    our_defs = [p for p in proj_xi if p["line"] == "DEF"]
    our_gks = [p for p in proj_xi if p["line"] == "GK"]
    avail_opp_defs = [p for p in (opp_kp.get("defensive_anchors") or []) if not p.get("is_unavailable")]
    avail_opp_atts = [p for p in (opp_kp.get("top_attackers") or []) if not p.get("is_unavailable")]
    avail_opp_cres = [p for p in (opp_kp.get("top_creators") or []) if not p.get("is_unavailable")]
    opp_gk = opp_kp.get("goalkeeper")
    if isinstance(opp_gk, dict) and opp_gk.get("is_unavailable"):
        opp_gk = None

    if our_fwds and opp_kp.get("available") and avail_opp_defs:
        prim_core = player_dossier.get("primary_attacking_core")
        if isinstance(prim_core, dict) and prim_core.get("player_name"):
            att0 = prim_core
        else:
            att0 = max(our_fwds, key=lambda x: x["exp_goal_involvement"])
        odef0 = avail_opp_defs[0]
        key_battles.append({
            "matchup": f"{att0['player_name']} ({our_name}) vs {odef0['player_name']} ({opp_name})",
            "focus": f"我方进攻核心（本场预期 xG+xA {att0['exp_goal_involvement']:.2f}，预期评分 {att0.get('exp_rating') or '—'}）直面对手防线枢纽（防守动作 {odef0['def_actions_p90']:.1f}/90，评分 {odef0['avg_rating']:.2f}）。",
        })
    if our_defs and opp_kp.get("available") and avail_opp_atts:
        def0 = max(our_defs, key=lambda x: float(x.get("def_actions_p90", 0.0)))
        oatt0 = avail_opp_atts[0]
        oatt_role = "头号射手" if (int(oatt0.get("goals", 0)) >= 1 or float(oatt0.get("xg_p90", 0.0)) >= 0.15) else "锋线主攻点"
        key_battles.append({
            "matchup": f"{def0['player_name']} ({our_name}) vs {oatt0['player_name']} ({opp_name})",
            "focus": f"我方防线大闸（预期防守 {def0['exp_def_actions']:.1f} 次）盯防对手{oatt_role}（近场 xG/90 {oatt0['xg_p90']:.2f}，{oatt0['goals']}球）。",
        })
    if our_gks and opp_kp.get("available") and opp_gk:
        gk0 = our_gks[0]
        ogk0 = opp_gk
        our_gp_p90 = gk0.get("gk_goals_prevented_p90")
        our_gp_m = int(gk0.get("gk_matches_season") or 0)
        our_gk_str = (
            f"近{our_gp_m}场场均超额扑救 {our_gp_p90:+.2f} 球（本场模型收缩预计 {gk0.get('exp_goals_prevented', 0.0):+.2f} 球；近900m窗口累计 {gk0['gk_goals_prevented']:+.2f}）"
            if (our_gp_p90 is not None and our_gp_m > 0)
            else f"近900m窗口累计拯救 {gk0['gk_goals_prevented']:+.2f}（本场预计面对 xGOT {gk0['exp_xgot_faced']:.2f}）"
        )
        key_battles.append({
            "matchup": f"门将兜底对决：{gk0['player_name']} vs {ogk0['player_name']}",
            "focus": f"我方门将{our_gk_str} vs 对手门将近{ogk0.get('matches', 0)}场累计拯救 {ogk0['goals_prevented']:+.2f}（{ogk0['saves']}扑救）。",
        })
    if not key_battles:
        key_battles.append({
            "matchup": f"我方「{our_att_ch}」主攻群 vs {opp_name} 防线体系",
            "focus": f"围绕预期净 NPxG {exp_net:+.2f} 与半场倾斜 {exp_tilt:.1%}，测试对手防线（基准失 xG {opp_b.get('opp_smoothed_xg_against', 1.32):.2f}/场）承压极限。",
        })

    # Actionable Tactical Keys for Both Sides (strictly aligned with coupled channel SSoT)
    our_keys = [
        f"主攻路线：聚焦本场耦合高杠杆通道「{our_att_ch}」，力争将本场期望 NPxG {exp_hl.get('expected_npxg_for', 1.3):.2f} 转化为高质门框内射门（xGOT）。",
        f"压迫与控盘：维持预期半场倾斜 {exp_tilt:.1%}，{'控制压迫节奏避免 60 分钟体能崩塌' if ppda_mult >= 1.05 else '利用前场反抢在对方出球端制造直接射门'}。",
        f"换人时间窗：{'提前锁定第 60–65 分钟轮换 ' + '、'.join(q2_list[:3]) if q2_list else '65 分钟后视比分启用替补边路/锋线速度点改变节奏'}。",
    ]
    opp_threat_keys = []
    if opp_kp.get("available") and avail_opp_atts:
        oa = avail_opp_atts[0]
        opp_threat_keys.append(f"头号终结点：{oa['player_name']}（近场 {oa['goals']}球，xG/90 {oa['xg_p90']:.2f}），必须切断其禁区肋部接球路线。")
    if opp_kp.get("available") and avail_opp_cres:
        oc = avail_opp_cres[0]
        opp_threat_keys.append(f"头号发动点：{oc['player_name']}（xA/90 {oc['xa_p90']:.2f}，创机 {oc['chances_created_p90']:.1f}/90），限制其正面持球观察时间。")
    if opp_ch:
        opp_threat_keys.append(f"对手最强侧翼/通道为「{opp_ch['strongest_attack_zh']}」，须与我方「{our_leak_ch}」防守补位联动。")
    if not opp_threat_keys:
        opp_threat_keys.append(f"对手赛季平滑进攻 {opp_b.get('opp_smoothed_xg_for', 1.32):.2f} xG/场，须严防我方「{our_leak_ch}」转换失位与死球二点。")

    return {
        "match_tone_label": tone,
        "our_formation": our_form,
        "opp_formation": opp_form,
        "data_tier": opp_tier,
        "axes_matrix": axes_matrix,
        "key_1v1_battles": key_battles,
        "our_tactical_keys": our_keys,
        "opponent_threat_keys": opp_threat_keys,
        "our_channels_summary": our_ch,
    }


def _extract_match_events_timeline(
    df_shots: pd.DataFrame,
    df_players: pd.DataFrame,
    our_team_id: int,
    our_team_name: str,
    opp_team_name: str,
) -> List[Dict[str, Any]]:
    """Reconstruct chronological match key events (goals, cards, subs, injury sub-outs) purely from DuckDB."""
    events: List[Dict[str, Any]] = []

    if df_shots is not None and not df_shots.empty:
        goals = df_shots[df_shots["is_goal"] == True]  # noqa: E712
        for _, g in goals.iterrows():
            is_ours = int(g["team_id"]) == int(our_team_id)
            side = our_team_name if is_ours else opp_team_name
            pen_tag = " (点球)" if bool(g["is_penalty"]) else ""
            events.append({
                "minute": int(g["minute"]),
                "type": "GOAL",
                "team": side,
                "is_ours": is_ours,
                "text": f"⚽ 进球{pen_tag}：{g['player_name']} ({side})，单射 xG {float(g['xg']):.2f} / xGOT {float(g['xgot']):.2f}",
            })

    if df_players is not None and not df_players.empty:
        for _, p in df_players.iterrows():
            pname = str(p["player_name"])
            if int(p["red_cards"]) > 0:
                events.append({
                    "minute": int(p["sub_off_min"]) if int(p["sub_off_min"]) > 0 else 60,
                    "type": "RED_CARD",
                    "team": our_team_name,
                    "is_ours": True,
                    "text": f"🟥 红牌：{pname} 染红离场",
                })
            if bool(p["injured_sub_out"]):
                events.append({
                    "minute": int(p["sub_off_min"]),
                    "type": "INJURY_SUB",
                    "team": our_team_name,
                    "is_ours": True,
                    "text": f"🚑 伤退换下：{pname} 第 {int(p['sub_off_min'])} 分钟因伤离场",
                })
            elif (not bool(p["is_starter"])) and int(p["minutes_played"]) > 0:
                r_val = float(p["rating"]) if pd.notna(p["rating"]) else 0.0
                r_txt = f"评分 {r_val:.1f}" if r_val > 0.0 else "无评分"
                events.append({
                    "minute": int(p["sub_on_min"]),
                    "type": "SUB_ON",
                    "team": our_team_name,
                    "is_ours": True,
                    "text": f"🔄 替补登场：{pname}（踢 {int(p['minutes_played'])}m，{r_txt}）",
                })

    events.sort(key=lambda x: (x["minute"], 0 if x["type"] == "GOAL" else (1 if x["type"] in ("RED_CARD", "INJURY_SUB") else 2)))
    return events


def build_post_match_tactical_review(
    conn,
    cfg: Dict[str, Any],
    match_id: int,
    kickoff_utc: datetime,
    review_core: Dict[str, Any],
    opp_profile: Dict[str, Any],
    player_eval: Dict[str, Any],
    corpus_conn=None,
    opponent_conn=None,
) -> Dict[str, Any]:
    """
    Post-Match Bidirectional Tactical Review:
    - Single-match 5-channel actual vs pre-match season per-match average (strictly zero-leakage)
    - Match key events timeline
    - Both-teams observed match context mirror (when opponent context for match_id is available)
    - Explicit Tactical Deviations vs Pre-Match Plan, Tactical Highlights (✅), and Tactical Flaws (❌)
    """
    tid = int(cfg["fotmob_team_id"])
    mid = int(match_id)
    our_name = str(cfg.get("team_name", "我方"))
    mi = review_core.get("match_info") or {}
    opp_id = int(mi.get("opponent_id", 0))
    opp_name = str(mi.get("opponent", "对手"))
    hl = review_core.get("headline") or {}

    store = StorageFacade(conn)
    df_match_shots = store.matches.get_match_shots(mid)
    df_prior_shots = store.matches.get_team_shots_before(tid, kickoff_utc)
    prior_matches_cnt = max(int(mi.get("prior_matches_count", 1)), 1)
    df_our_players = store.players.get_match_players(mid, team_id=tid, only_played=True)

    # Single-match 5 channels vs strictly causal pre-match per-match average
    match_ch = compute_five_channels_from_shots(df_match_shots, tid, only_11v11=True)
    prior_ch_tot = compute_five_channels_from_shots(df_prior_shots, tid, only_11v11=True)
    channel_comparison: List[Dict[str, Any]] = []
    for ck in CHANNEL_KEYS:
        m_f = match_ch[ck]["npxg_for"]
        m_a = match_ch[ck]["npxg_against"]
        p_f_pm = round(prior_ch_tot[ck]["npxg_for"] / prior_matches_cnt, 3) if not df_prior_shots.empty else 0.0
        p_a_pm = round(prior_ch_tot[ck]["npxg_against"] / prior_matches_cnt, 3) if not df_prior_shots.empty else 0.0
        channel_comparison.append({
            "channel_key": ck,
            "channel_zh": CHANNEL_ZH_MAP[ck],
            "match_npxg_for": round(m_f, 2),
            "match_shots_for": match_ch[ck]["shots_for"],
            "season_avg_npxg_for": round(p_f_pm, 2),
            "delta_attack_vs_avg": round(m_f - p_f_pm, 2),
            "match_npxg_against": round(m_a, 2),
            "match_shots_against": match_ch[ck]["shots_against"],
            "season_avg_npxg_against": round(p_a_pm, 2),
            "delta_defense_vs_avg": round(m_a - p_a_pm, 2),
            "match_net_npxg": round(m_f - m_a, 2),
        })

    # Our formation & opponent formation/context in THIS specific match
    our_forms = [str(f).strip() for f in df_our_players[df_our_players["is_starter"] == True]["formation"].dropna().tolist() if str(f).strip()] if not df_our_players.empty else []  # noqa: E712
    our_form_actual = pd.Series(our_forms).mode().iloc[0] if our_forms else None
    opp_mp_info = player_eval.get("opponent_match_players") or {}
    opp_form_actual = opp_mp_info.get("formation") or opp_profile.get("primary_formation")

    df_our_ctx = store.matches.get_match_context_for_team(mid, tid)
    our_ctx = df_our_ctx.iloc[0].to_dict() if not df_our_ctx.empty else {}
    opp_ctx: Dict[str, Any] = {}
    if opp_id > 0:
        for c_cand in (opponent_conn, corpus_conn, conn):
            if c_cand is None:
                continue
            try:
                df_oc = StorageFacade(c_cand).matches.get_match_context_for_team(mid, opp_id)
                if not df_oc.empty:
                    opp_ctx = df_oc.iloc[0].to_dict()
                    break
            except Exception:
                continue

    # Match events timeline & V6.0 game-state / schedule conservation context
    timeline = _extract_match_events_timeline(df_match_shots, df_our_players, tid, our_name, opp_name)
    tl_df = store.matches.get_match_timeline_events(mid)
    tl_events = tl_df.to_dict("records") if (tl_df is not None and not tl_df.empty) else []
    m_gf_ctx = int(our_ctx.get("goals_for") or 0)
    m_ga_ctx = int(our_ctx.get("goals_against") or 0)
    m_tot_ctx = int(mi.get("total_mins") or our_ctx.get("total_mins") or 90)
    tl_team = integrate_team_timeline(
        tl_events,
        is_home=bool(our_ctx.get("is_home", True)),
        total_mins=m_tot_ctx,
    )
    lead2_mins = float(tl_team.get("lead2_plus_mins", 0.0))
    if not tl_events and (m_gf_ctx - m_ga_ctx) >= 2:
        lead2_mins = max(lead2_mins, 35.0)
    c_sched_team = 0.0
    next_opp_brief = ""
    hours_to_next_brief: Optional[float] = None
    try:
        hz_t = store.environment.get_lookahead_fixtures(tid, kickoff_utc, target_match_id=mid, horizon_days=10)
        if hz_t is not None and not hz_t.empty:
            r0 = hz_t.iloc[0]
            f0 = pd.Timestamp(r0["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            hours_to_next_brief = max((f0 - kickoff_utc.replace(tzinfo=None)).total_seconds() / 3600.0, 24.0)
            next_opp_brief = str(r0.get("opponent_name") or "")
            u_next_t = compute_fixture_importance(
                competition_id=int(r0.get("competition_id") or 0),
                competition_name=str(r0.get("competition_name") or ""),
                opp_strength_pct=0.60,
                is_home=bool(r0.get("is_home", True)),
            )
            u_curr_t = compute_fixture_importance(
                competition_id=int(our_ctx.get("competition_id") or 0),
                competition_name=str(mi.get("competition") or our_ctx.get("competition") or ""),
                opp_strength_pct=0.50,
                is_home=bool(our_ctx.get("is_home", True)),
            )
            cs_t = compute_schedule_conservation(
                u_curr=u_curr_t,
                u_next=u_next_t,
                hours_to_next=hours_to_next_brief,
                upcoming_matches_10d=int(len(hz_t)),
                w_lead2_plus=float(tl_team.get("w_lead2_plus", 0.0)),
                w_lead1=float(tl_team.get("w_lead1", 0.0)),
                w_trail=float(tl_team.get("w_trail", 0.0)),
                player_elasticity=1.0,
            )
            c_sched_team = float(cs_t.get("c_sched_team", 0.0))
    except Exception:
        c_sched_team = 0.0

    # Extract Tactical Deviations, Highlights, and Flaws deterministically from 7-axis table + 5-channel + events
    table_by_key = {r["axis_key"]: r for r in review_core.get("comparison_table", [])}
    deviations: List[Dict[str, str]] = []
    highlights: List[Dict[str, str]] = []
    flaws: List[Dict[str, str]] = []

    op_row = table_by_key.get("open_play_xg_for")
    sp_row = table_by_key.get("set_play_xg_diff")
    fin_row = table_by_key.get("finishing_edge")
    tilt_row = table_by_key.get("half_pitch_tilt")
    ppda_row = table_by_key.get("proxy_ppda")
    def_row = table_by_key.get("npxg_against")
    gk_row = table_by_key.get("gk_goals_prevented")

    def_controlled = bool(
        def_row is not None
        and (
            float(def_row["actual_raw"]) <= float(def_row["expected_raw"]) + 0.15
            or float(def_row["actual_raw"]) < 0.75
        )
    )
    big_lead_control = bool(
        (lead2_mins >= 20.0 or (m_gf_ctx - m_ga_ctx) >= 2)
        and def_controlled
        and int(mi.get("red_card_mins_for", 0)) == 0
    )
    sched_tail = (
        f"（兼顾 {int(round(hours_to_next_brief))}h 后迎战 {next_opp_brief} 留力节奏）"
        if (hours_to_next_brief is not None and hours_to_next_brief <= 108.0 and next_opp_brief)
        else ("（兼顾密集赛程蓄力）" if c_sched_team >= 0.15 else "")
    )

    # 1) Open-play creation
    if op_row:
        d = float(op_row["actual_vs_expected_raw"])
        if d >= 0.25:
            highlights.append({
                "tag": "运动战破密",
                "title": "阵地/转换运动战进攻火力远超赛前预期",
                "evidence": f"本场运动战 xG {op_row['actual_raw']:.2f} vs 赛前期望 {op_row['expected_raw']:.2f} ({d:+.2f})，去噪修正后仍高达 {op_row['adjusted_raw']:.2f}。",
            })
            deviations.append({
                "area": "运动战创造",
                "expected": f"{op_row['expected_raw']:.2f} xG",
                "actual": f"{op_row['actual_raw']:.2f} xG (修正 {op_row['adjusted_raw']:.2f})",
                "reason": "前场穿插与通道渗透明显好于赛前模型保守预期。",
            })
        elif d <= -0.25:
            flaws.append({
                "tag": "运动战滞涩",
                "title": "阵地战渗透乏力，运动战创造大幅低于预期",
                "evidence": f"本场运动战 xG 仅 {op_row['actual_raw']:.2f} vs 赛前期望 {op_row['expected_raw']:.2f} ({d:+.2f})，去噪修正 {op_row['adjusted_raw']:.2f}。",
            })
            deviations.append({
                "area": "运动战创造",
                "expected": f"{op_row['expected_raw']:.2f} xG",
                "actual": f"{op_row['actual_raw']:.2f} xG (修正 {op_row['adjusted_raw']:.2f})",
                "reason": "破对手中低位组织缺少有效肋部撞墙与纵深冲击。",
            })

    # 2) Territorial control (Tilt — context-aware for big-lead conservation!)
    if tilt_row:
        dt = float(tilt_row["actual_vs_expected_raw"])
        if dt >= 0.05:
            highlights.append({
                "tag": "阵地压制",
                "title": "半场压制力强于赛前预期，牢牢掌控进攻三区",
                "evidence": f"实际半场倾斜 {tilt_row['actual_raw']:.1%} vs 期望 {tilt_row['expected_raw']:.1%} ({dt:+.1%})，控球率 {float(our_ctx.get('possession_pct', 50.0)):.1f}%。",
            })
        elif dt <= -0.05:
            if big_lead_control:
                highlights.append({
                    "tag": "控场降速",
                    "title": f"大比分领先后主动回收降速控场{sched_tail}",
                    "evidence": f"两球以上领先长达 {lead2_mins:.0f} 分钟，半场倾斜主动回落至 {tilt_row['actual_raw']:.1%}（期望 {tilt_row['expected_raw']:.1%}），但仅让对手打出 {def_row['actual_raw']:.2f} NPxGA，防线完全受控。",
                })
                deviations.append({
                    "area": "阵地与控盘",
                    "expected": f"倾斜 {tilt_row['expected_raw']:.1%}",
                    "actual": f"倾斜 {tilt_row['actual_raw']:.1%} (修正 {tilt_row['adjusted_raw']:.1%})",
                    "reason": f"大比分领先后主动回收降速控场{sched_tail}，主动让渡低威胁外围控球以保存体能，防守端零失控。",
                })
            else:
                red_note = f"（含我方红牌少打 {mi.get('red_card_mins_for', 0)}m 影响）" if int(mi.get("red_card_mins_for", 0)) > 0 else ""
                flaws.append({
                    "tag": "阵地失守",
                    "title": f"中场控盘与半场压制失位{red_note}",
                    "evidence": f"实际半场倾斜 {tilt_row['actual_raw']:.1%} vs 期望 {tilt_row['expected_raw']:.1%} ({dt:+.1%})，对手在关键时段反客为主。",
                })
                deviations.append({
                    "area": "阵地与控盘",
                    "expected": f"倾斜 {tilt_row['expected_raw']:.1%}",
                    "actual": f"倾斜 {tilt_row['actual_raw']:.1%} (修正 {tilt_row['adjusted_raw']:.1%})",
                    "reason": f"对手中场逼抢/控球强于预期{red_note}，导致我方出球承压。",
                })

    # 3) High press (PPDA: lower is better — context-aware for big-lead conservation!)
    if ppda_row:
        dp = float(ppda_row["actual_vs_expected_raw"])
        if dp <= -1.8:
            highlights.append({
                "tag": "高位逼抢",
                "title": "前场压迫执行极其坚决，逼抢效率远超预期",
                "evidence": f"实际 Proxy PPDA {ppda_row['actual_raw']:.2f} vs 赛前期望 {ppda_row['expected_raw']:.2f}（越低越凶，快 {abs(dp):.2f} 脚传球即完成拦截/施压）。",
            })
            deviations.append({
                "area": "高位压迫",
                "expected": f"PPDA {ppda_row['expected_raw']:.2f}",
                "actual": f"PPDA {ppda_row['actual_raw']:.2f}",
                "reason": "前场压迫协同性拉满，未出现赛前担心的体能拖累。",
            })
        elif dp >= 2.2:
            if big_lead_control:
                deviations.append({
                    "area": "高位压迫",
                    "expected": f"PPDA {ppda_row['expected_raw']:.2f}",
                    "actual": f"PPDA {ppda_row['actual_raw']:.2f}",
                    "reason": f"大比分领先后主动回收降速控场{sched_tail}，刻意降低高位盲目上抢频率，防线限制效果依然稳固。",
                })
            else:
                flaws.append({
                    "tag": "压迫脱节",
                    "title": "高位逼抢强度明显偏软，对手后场出球过于从容",
                    "evidence": f"实际 Proxy PPDA {ppda_row['actual_raw']:.2f} vs 期望 {ppda_row['expected_raw']:.2f} ({dp:+.2f})，防线被迫回撤被动挨打。",
                })
                deviations.append({
                    "area": "高位压迫",
                    "expected": f"PPDA {ppda_row['expected_raw']:.2f}",
                    "actual": f"PPDA {ppda_row['actual_raw']:.2f}",
                    "reason": "逼抢触发点不统一或体能下降导致中前场第一道防线漏风。",
                })

    # 4) Defense (NPxGA: lower is better)
    if def_row:
        da = float(def_row["actual_vs_expected_raw"])
        if da <= -0.25:
            highlights.append({
                "tag": "防线铁壁",
                "title": "防守结构极其严密，成功锁死对手高质量机会",
                "evidence": f"仅让对手打出 {def_row['actual_raw']:.2f} NPxGA（赛前预期 {def_row['expected_raw']:.2f}，少丢 {abs(da):.2f} xG 威胁）。",
            })
        elif da >= 0.30:
            flaws.append({
                "tag": "防守漏风",
                "title": "防守端让出过多高威胁射门，失位显著超预期",
                "evidence": f"实际被对手打出 {def_row['actual_raw']:.2f} NPxGA vs 赛前预期 {def_row['expected_raw']:.2f} ({da:+.2f})，去噪修正仍达 {def_row['adjusted_raw']:.2f}。",
            })
            deviations.append({
                "area": "防守限制",
                "expected": f"{def_row['expected_raw']:.2f} NPxGA",
                "actual": f"{def_row['actual_raw']:.2f} NPxGA (修正 {def_row['adjusted_raw']:.2f})",
                "reason": "转换退防速度与禁区肋部保护出现系统性空当。",
            })

    # 5) Set plays
    if sp_row:
        ds = float(sp_row["actual_vs_expected_raw"])
        if sp_row["actual_raw"] >= 0.30 or ds >= 0.25:
            highlights.append({
                "tag": "定位球制胜",
                "title": "定位球战术设计奏效，成为重要得分/威胁来源",
                "evidence": f"定位球净 xG {sp_row['actual_raw']:+.2f} vs 赛前预期 {sp_row['expected_raw']:+.2f}。",
            })
        elif sp_row["actual_raw"] <= -0.30 or ds <= -0.25:
            flaws.append({
                "tag": "死球失防",
                "title": "定位球防守盯人漏人，送给对手高危死球机会",
                "evidence": f"定位球净 xG {sp_row['actual_raw']:+.2f} vs 赛前预期 {sp_row['expected_raw']:+.2f}。",
            })

    # 6) Finishing & GK
    if fin_row:
        if float(fin_row["actual_raw"]) >= 0.40:
            highlights.append({
                "tag": "射术爆发",
                "title": "锋线脚法精湛，射正质量大幅放大进球转化",
                "evidence": f"纯射术 (xGOT - xG) 达 {fin_row['actual_raw']:+.2f}（高于预期 {fin_row['expected_raw']:+.2f}）。",
            })
        elif float(fin_row["actual_raw"]) <= -0.40:
            flaws.append({
                "tag": "终结浪射",
                "title": "门前把握能力严重拉胯，浪费大量创造出的机会",
                "evidence": f"纯射术 (xGOT - xG) 低至 {fin_row['actual_raw']:+.2f}（全场进 {mi.get('goals_for', 0)} 球 vs NPxG {hl.get('actual_npxg_for', 0):.2f}）。",
            })
    if gk_row:
        if float(gk_row["actual_raw"]) >= 0.45:
            highlights.append({
                "tag": "门神救主",
                "title": "门将超额扑救兜底，直接拯救防线",
                "evidence": f"门将超额扑救 {gk_row['actual_raw']:+.2f} 球（高于期望 {gk_row['expected_raw']:+.2f}）。",
            })
        elif float(gk_row["actual_raw"]) <= -0.45:
            flaws.append({
                "tag": "门将失守",
                "title": "门将扑救未能提供兜底，失球多于对手射正质量预期",
                "evidence": f"门将超额扑救 {gk_row['actual_raw']:+.2f} 球。",
            })

    # 7) Five-channel match spotlight (strictly gated on positive surprise/concession delta vs season avg!)
    att_surging = [
        c for c in channel_comparison
        if float(c["match_npxg_for"]) >= 0.35 and float(c["delta_attack_vs_avg"]) >= 0.12
    ]
    if att_surging:
        best_ch = max(att_surging, key=lambda c: (float(c["delta_attack_vs_avg"]), float(c["match_npxg_for"])))
        d_att = float(best_ch["delta_attack_vs_avg"])
        highlights.append({
            "tag": f"主攻通道·{best_ch['channel_zh']}",
            "title": f"「{best_ch['channel_zh']}」通道火力显著超额打穿对手防线",
            "evidence": f"该通道创造 {best_ch['match_npxg_for']:.2f} NPxG（{best_ch['match_shots_for']}射，高于赛季场均 {best_ch['season_avg_npxg_for']:.2f}，增量 {d_att:+.2f}）。",
        })
    def_leaking = [
        c for c in channel_comparison
        if float(c["match_npxg_against"]) >= 0.40 and float(c["delta_defense_vs_avg"]) >= 0.15
    ]
    if def_leaking:
        worst_ch = max(def_leaking, key=lambda c: (float(c["delta_defense_vs_avg"]), float(c["match_npxg_against"])))
        d_def = float(worst_ch["delta_defense_vs_avg"])
        flaws.append({
            "tag": f"防守通道承压·{worst_ch['channel_zh']}",
            "title": f"「{worst_ch['channel_zh']}」通道失守幅度明显超出赛季常态",
            "evidence": f"该通道被对手打出 {worst_ch['match_npxg_against']:.2f} NPxG（{worst_ch['match_shots_against']}射，高于赛季场均失 {worst_ch['season_avg_npxg_against']:.2f}，增量 {d_def:+.2f}）。",
        })

    # Ensure non-empty MECE presentation
    if not highlights:
        highlights.append({
            "tag": "战术底盘",
            "title": "整体阵型结构基本按赛前部署运行",
            "evidence": f"实际净 NPxG {hl.get('actual_net_npxg', 0):+.2f}（去噪修正 {hl.get('adjusted_net_npxg', 0):+.2f}），未出现系统性崩盘。",
        })
    if not flaws:
        flaws.append({
            "tag": "细节优化空间",
            "title": "未见重大结构性战术败笔，可关注末段体能与机会转化微调",
            "evidence": f"实际 NPxGA {hl.get('actual_npxg_against', 0):.2f} 处于可控区间，核心焦点转向下轮恢复。",
        })
    if not deviations:
        deviations.append({
            "area": "整体节奏",
            "expected": f"净 NPxG {float(hl.get('expected_npxg_for', 0)) - float(hl.get('expected_npxg_against', 0)):+.2f}",
            "actual": f"净 NPxG {hl.get('actual_net_npxg', 0):+.2f} (修正 {hl.get('adjusted_net_npxg', 0):+.2f})",
            "reason": "本场整体比赛走势与赛前双引擎推演高度吻合。",
        })

    # Both-teams observed mirror summary
    both_teams_mirror = {
        "our_team": our_name,
        "opp_team": opp_name,
        "our_formation": our_form_actual or "—",
        "opp_formation": opp_form_actual or "—",
        "our_possession_pct": round(float(our_ctx.get("possession_pct", 50.0)), 1) if our_ctx else None,
        "opp_possession_pct": (
            round(float(opp_ctx["possession_pct"]), 1)
            if opp_ctx and pd.notna(opp_ctx.get("possession_pct"))
            else (round(100.0 - float(our_ctx["possession_pct"]), 1) if our_ctx and pd.notna(our_ctx.get("possession_pct")) else None)
        ),
        "our_npxg": hl.get("actual_npxg_for"),
        "opp_npxg": hl.get("actual_npxg_against"),
        "our_box_touches": int(our_ctx["box_touches_for"]) if our_ctx and "box_touches_for" in our_ctx and pd.notna(our_ctx["box_touches_for"]) else None,
        "opp_box_touches": int(our_ctx["box_touches_against"]) if our_ctx and "box_touches_against" in our_ctx and pd.notna(our_ctx["box_touches_against"]) else None,
        "duels_density": int(our_ctx["total_duels_density"]) if our_ctx and pd.notna(our_ctx.get("total_duels_density")) else None,
        "opp_context_rich": bool(opp_ctx),
    }

    return {
        "both_teams_mirror": both_teams_mirror,
        "channel_comparison": channel_comparison,
        "match_events_timeline": timeline,
        "tactical_deviations": deviations,
        "tactical_highlights": highlights[:5],
        "tactical_flaws": flaws[:5],
    }
