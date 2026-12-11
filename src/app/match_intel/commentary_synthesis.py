from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.app.match_intel.scoreline_model import compute_scoreline_forecast, rank_actual_scoreline


def synthesize_pre_match_commentary(
    team_name: str,
    preview_core: Dict[str, Any],
    opp_profile: Dict[str, Any],
    player_dossier: Dict[str, Any],
    tactical_matchup: Dict[str, Any],
    scoreline_forecast: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build Broadcaster 60-Second Pre-Match Cue Sheet from deterministic engine & intel payloads."""
    fx = preview_core.get("fixture") or {}
    hl = (preview_core.get("match_expected") or {}).get("headline") or {}
    fat = (preview_core.get("match_expected") or {}).get("fatigue_adjustment") or {}
    op = scoreline_forecast.get("outcome_probs") or {}
    top3 = scoreline_forecast.get("top_scorelines", [])[:3]
    top3_str = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in top3)
    opp_name = str(fx.get("opponent", "对手"))
    venue = str(fx.get("venue_label", "主场"))
    tone = tactical_matchup.get("match_tone_label", "均势博弈")

    exp_for = float(hl.get("expected_npxg_for", 0.0))
    exp_ag = float(hl.get("expected_npxg_against", 0.0))
    exp_net = exp_for - exp_ag
    if exp_net >= 0.15:
        net_phrase = f"{team_name} 预期机会净值占优"
    elif exp_net <= -0.15:
        net_phrase = f"{team_name} 本场预期场面承压"
    else:
        net_phrase = "双方预期机会旗鼓相当"

    from src.app.rendering.theme import is_sandwich_rotation

    rot_starters = list(player_dossier.get("rotated_out_healthy_starters") or [])
    rot_is_sandwich = is_sandwich_rotation(rot_starters)
    rot_names = [str(r.get("player_name") or "") for r in rot_starters if r.get("player_name")]
    rot_att_mid_names = [
        str(r.get("player_name") or "")
        for r in rot_starters
        if r.get("player_name") and str(r.get("expected_role") or r.get("tactical_role") or "") not in ("CB", "GK")
    ]
    if rot_names:
        rot_pitch = (
            f"（结合多线夹心赛程与主帅轮换倾向，预计对 {'、'.join(rot_names[:3])} 等联赛主力执行战略留力）"
            if rot_is_sandwich
            else f"（结合近期连续高负荷与位置体能保护，预计对 {'、'.join(rot_names[:3])} 执行轮换保护）"
        )
    else:
        rot_pitch = ""

    headline_pitch = (
        f"{fx.get('competition', '')}，{team_name}（{venue}）迎战 {opp_name}，整体比赛基调偏向「{tone}」{rot_pitch}。"
        f"{net_phrase}（预期非点球机会 {exp_for:.2f} 比 {exp_ag:.2f}），"
        f"胜/平/负概率为 {op.get('win_pct', 0):.1f}% / {op.get('draw_pct', 0):.1f}% / {op.get('loss_pct', 0):.1f}%，"
        f"最有可能出现的比分为 {top3_str}。"
    )

    storylines: List[str] = []
    # Storyline 1: Tactical matchup / channels
    axes_m = tactical_matchup.get("axes_matrix") or []
    if axes_m:
        storylines.append(f"战术主轴：{axes_m[0]['verdict']}")
    # Storyline 2: Key player expectation / 1v1 (or strategic rotation spotlight)
    battles = tactical_matchup.get("key_1v1_battles") or []
    spotlights = player_dossier.get("spotlights") or []
    if battles:
        storylines.append(f"胜负手对位：{battles[0]['matchup']}——{battles[0]['focus']}")
    elif spotlights:
        storylines.append(f"核心球员看点：{spotlights[0]['player_name']}（{spotlights[0]['role_tag']}），{spotlights[0]['headline']}")
    # Storyline 3: Rotation / Opponent context
    opp_tier = opp_profile.get("data_tier", "BASELINE_FALLBACK")
    if opp_tier != "BASELINE_FALLBACK":
        rec = opp_profile.get("recent_record") or {}
        opp_tags = "、".join((opp_profile.get("style_tags") or [])[:2])
        if rot_names:
            rot_story = (
                f"我方预计战略轮休 {'、'.join(rot_names[:3])} 留力下轮；"
                if rot_is_sandwich
                else f"我方预计对高负荷主力 {'、'.join(rot_names[:3])} 执行保护轮换；"
            )
        else:
            rot_story = ""
        opp_rec_n = int(rec.get("matches") or opp_profile.get("matches_analyzed") or (int(rec.get("wins", 0)) + int(rec.get("draws", 0)) + int(rec.get("losses", 0))))
        storylines.append(
            f"阵容与对手近况：{rot_story}{opp_name} 常用 {opp_profile.get('primary_formation') or '—'}（风格偏{opp_tags}），"
            f"近{opp_rec_n}场实测战绩 {rec.get('wins', 0)}胜{rec.get('draws', 0)}平{rec.get('losses', 0)}负（近5场 {rec.get('form_string') or '—'}），"
            f"目前公开伤停 {len(opp_profile.get('unavailable_players') or [])} 人。"
        )
    else:
        storylines.append(
            f"对手背景：暂缺 {opp_name} 近期细粒度比赛样本，按联赛攻防基准其场均预期进球 "
            f"{opp_profile.get('baseline', {}).get('xg_for', 1.32) if opp_profile.get('baseline') else 1.32:.2f}。"
        )

    # Watch Windows (unified impact_sub_pool + archetype-aware 75' phrasing + projected-XI-filtered 60' protection)
    from src.app.rendering.theme import resolve_starting_60m_protection_names

    pm_ctx = preview_core.get("pre_match_readiness_context") or {}
    rot = pm_ctx.get("rotation_plan", {}) if isinstance(pm_ctx, dict) else {}
    q2_names = resolve_starting_60m_protection_names(player_dossier, pm_ctx, limit=3)
    red_names = [x["player_name"] for x in rot.get("rest_or_medical_red", [])][:3]
    q4_names = [x["player_name"] for x in rot.get("manual_gate_10_q4", [])][:3]

    xi_names = {str(p.get("player_name", "")).strip().lower() for p in (player_dossier.get("projected_xi") or [])}
    sub_pool = [
        p for p in (player_dossier.get("impact_sub_pool") or player_dossier.get("projected_bench") or [])
        if str(p.get("line", "")) != "GK"
        and str(p.get("ml_tactical_role", "")) != "CB"
        and str(p.get("player_name", "")).strip().lower() not in xi_names
    ][:3]
    sub_names = [str(p["player_name"]) for p in sub_pool]

    # Archetype-aware 75' phrasing (never label a veteran deep-lying playmaker as a "speed burst" sub!)
    n_tempo_ctrl = sum(
        1 for p in sub_pool
        if str(p.get("ml_tactical_role") or "") == "CM_DM" or float(p.get("age") or 26.0) >= 33.0
    )
    n_wing_burst = sum(
        1 for p in sub_pool
        if str(p.get("ml_tactical_role") or "") in ("AM_W", "ST", "WB_FB") and float(p.get("age") or 26.0) < 33.0
    )
    if sub_pool and n_tempo_ctrl == len(sub_pool):
        sub_style_zh = "节奏控制与控球梳理"
    elif sub_pool and n_wing_burst == len(sub_pool):
        sub_style_zh = "边路冲击与防线身后提速"
    else:
        sub_style_zh = "中前场节奏变化与禁区终结冲击"

    rot_60_names = rot_att_mid_names[:2] or rot_names[:2]
    rot_60_action = "接管中前场节奏" if rot_att_mid_names else "稳固防线并调整阵型节奏"
    rot_60_lbl = "战略轮休" if rot_is_sandwich else "负荷轮换"
    if q2_names and rot_60_names:
        win_60 = (
            f"60至65分钟（体能拐点与主力后手）：紧盯高负荷主力 {'、'.join(q2_names)} 的保护性换人时机；"
            f"若场面仍僵持，{rot_60_lbl}待命的 {'、'.join(rot_60_names)} 将是改写战局的首选后手。"
        )
    elif q2_names:
        win_60 = f"60至65分钟（体能拐点）：紧盯高负荷主力 {'、'.join(q2_names)} 的保护性换人时机，防逼抢断电与拉伤。"
    elif rot_60_names:
        win_60 = f"60至65分钟（后手变招窗口）：视场上比分决定是否启用替补席{rot_60_lbl}主力（{'、'.join(rot_60_names)}）{rot_60_action}。"
    else:
        win_60 = "60至65分钟（体能拐点）：双方逼抢开始掉速、第一波战术换人登场，中场节奏大概率在此易手。"

    exp_tilt_pre = float((preview_core.get("match_expected") or {}).get("raw_metrics", {}).get("half_pitch_tilt", 0.5))
    loss_pct_pre = float(op.get("loss_pct", 0.0))
    if exp_tilt_pre < 0.48 or loss_pct_pre >= 42.0:
        win_25 = (
            f"前25分钟（立足防反与抗压）：{team_name} 预计处于客场/承压态势（预期前场占比 {exp_tilt_pre:.1%}），"
            "重点观察防线站位紧凑度以及通过优势边路打对手身后的反击效率。"
        )
    else:
        win_25 = f"前25分钟（开局定调）：观察 {team_name} 能否打穿优势通道，兑现 {exp_tilt_pre:.1%} 的前场压制预期。"

    watch_windows = [
        win_25,
        win_60,
        f"75分钟后（收官变招）：{'重点关注替补席 ' + '、'.join(sub_names) + f' 登场后的{sub_style_zh}。' if sub_names else '定位球与反击效率将成为绝杀关键。'}",
    ]

    risks: List[str] = []
    if rot_names:
        risks.append(
            f"多线夹心赛战略轮休倾向：预计留力 {'、'.join(rot_names[:3])}"
            if rot_is_sandwich
            else f"近期高负荷保护轮换：预计安排 {'、'.join(rot_names[:3])} 替补待命"
        )
    if red_names:
        risks.append(f"高负荷伤病预警：{'、'.join(red_names)}")
    if q4_names:
        risks.append(f"近期状态异常走低（赛前须重点核实身体与心态）：{'、'.join(q4_names)}")
    all_unav_our = [p["player_name"] for p in (player_dossier.get("unavailable_watch") or [])]
    if all_unav_our:
        unav_str = "、".join(all_unav_our[:4]) + (f"等{len(all_unav_our)}人" if len(all_unav_our) > 4 else "")
        risks.append(f"伤停缺阵：{unav_str}")
    key_risk_alert = "；".join(risks) if risks else "当前无高危体能红灯，按赛前常规流程核实更衣室与轻伤情况即可。"

    return {
        "match_tone_label": tone,
        "headline_pitch": headline_pitch,
        "top_scoreline_summary": top3_str,
        "win_draw_loss_str": f"胜 {op.get('win_pct', 0):.1f}% / 平 {op.get('draw_pct', 0):.1f}% / 负 {op.get('loss_pct', 0):.1f}%",
        "three_storylines": storylines[:3],
        "watch_windows": watch_windows,
        "key_risk_alert": key_risk_alert,
    }


def synthesize_post_match_commentary(
    team_name: str,
    cfg: Dict[str, Any],
    review_core: Dict[str, Any],
    player_eval: Dict[str, Any],
    tactical_review: Dict[str, Any],
    opp_profile: Dict[str, Any],
    saved_snapshot: Optional[Dict[str, Any]] = None,
    engine1: Optional[Dict[str, Any]] = None,
    engine2: Optional[Dict[str, Any]] = None,
    engine2_ml: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build complete Broadcaster Post-Match Synthesis:
      1) Verdict Banner
      2) Pre-Match vs Post-Match Diff (reconciling saved snapshot OR causal reconstructed baseline)
      3) Player Highlights & Flaws (including opponent spotlight)
      4) 4-6 Key Insights
      5) Key Data Updates Ledger
    """
    mi = review_core.get("match_info") or {}
    hl = review_core.get("headline") or {}
    bp = review_core.get("bayesian_posterior_update") or {}
    pre_exp = review_core.get("pre_match_expected") or {}
    pa = review_core.get("post_match_physical_audit") or {}

    gf, ga = int(mi.get("goals_for", 0)), int(mi.get("goals_against", 0))
    goal_diff = gf - ga
    act_net = float(hl.get("actual_net_npxg", 0.0))
    adj_net = float(hl.get("adjusted_net_npxg", 0.0))
    exp_net = round(float(hl.get("expected_npxg_for", 0.0)) - float(hl.get("expected_npxg_against", 0.0)), 2)

    # 1. Pre-Match Forecast vs Reality Reconciliation
    if isinstance(saved_snapshot, dict) and saved_snapshot.get("scoreline_forecast"):
        pre_forecast = saved_snapshot["scoreline_forecast"]
        snap_source = "saved_pre_match_snapshot"
        snap_label = "已对照本场开球前归档的赛前预测"
        snap_exp_hl = ((saved_snapshot.get("match_expected") or {}).get("headline") or hl)
    else:
        pre_raw = pre_exp.get("raw_metrics") or {}
        pre_forecast = compute_scoreline_forecast(
            expected_npxg_for=float(hl.get("expected_npxg_for", 1.3)),
            expected_npxg_against=float(hl.get("expected_npxg_against", 1.3)),
            expected_finishing_edge=float(pre_raw.get("finishing_edge", 0.0)),
            expected_gk_prevented=float(pre_raw.get("gk_goals_prevented", 0.0)),
            is_home=bool(mi.get("is_home", True)),
            expected_tilt=float(pre_raw.get("half_pitch_tilt", 0.5)),
            expected_ppda=float(pre_raw.get("proxy_ppda", 11.0)),
            expected_set_play_diff=float(pre_raw.get("set_play_xg_diff", 0.0)),
            our_team_name=team_name,
            opp_team_name=str(mi.get("opponent", "对手")),
        )
        snap_source = "causal_reconstructed_zero_leakage"
        snap_label = "按开球前历史状态还原赛前预测基线"
        snap_exp_hl = {
            "expected_npxg_for": hl.get("expected_npxg_for", 0.0),
            "expected_npxg_against": hl.get("expected_npxg_against", 0.0),
            "expected_net_npxg": exp_net,
        }

    score_check = rank_actual_scoreline(pre_forecast, gf, ga)
    op_pre = pre_forecast.get("outcome_probs") or {}

    diff_bullets: List[str] = []
    if score_check.get("available"):
        rank_s = f"第 {score_check['actual_score_pre_rank']} 位" if score_check.get("actual_score_pre_rank") else "冷门区间"
        diff_bullets.append(
            f"比分印证：{mi['score']} 在赛前预测中排在{rank_s}（赛前概率 {score_check['actual_score_pre_prob_pct']:.1f}%），"
            f"对照赛前 {op_pre.get('win_pct', 0):.1f}% / {op_pre.get('draw_pct', 0):.1f}% / {op_pre.get('loss_pct', 0):.1f}% 的胜平负判断，属于「{score_check['calibration_tag']}」。"
        )
    diff_bullets.append(
        f"场面含金量对比：赛前预期净机会 {exp_net:+.2f}，实际踢出 {act_net:+.2f}（差值 {act_net - exp_net:+.2f}）；"
        f"按对手强弱与主客场折算后的真实含金量净值为 {adj_net:+.2f}。"
    )
    all_pe_rows = (player_eval.get("all_players") or []) if player_eval.get("available") else []
    max_w_l2 = max((float((p.get("timeline_context") or {}).get("w_lead2_plus", 0.0)) for p in all_pe_rows), default=0.0)
    # Largest positive & negative 7-axis surprises
    comp_tbl = review_core.get("comparison_table") or []
    if comp_tbl:
        def _axis_surprise(r: Dict[str, Any]) -> float:
            return float(r["actual_score"]) - float(r["expected_score"])
        best_ax = max(comp_tbl, key=_axis_surprise)
        worst_ax = min(comp_tbl, key=_axis_surprise)
        tilt_note = (
            "（主因大比分领先后主动回撤控场、节省消耗）"
            if (worst_ax.get("axis_key") == "half_pitch_tilt" and (max_w_l2 >= 0.45 or goal_diff >= 2))
            else ""
        )
        diff_bullets.append(
            f"最大亮点环节在「{best_ax['axis_zh']}」（雷达评分由预期 {best_ax['expected_score']:.1f} 升至 {best_ax['actual_score']:.1f}）；"
            f"最大落差环节在「{worst_ax['axis_zh']}」（由预期 {worst_ax['expected_score']:.1f} 跌至 {worst_ax['actual_score']:.1f}{tilt_note}）。"
        )

    # V6.0 Player expectation context calibration bridge note (pre-match vs on-pitch/schedule-adjusted)
    ctx_conserved_names = [str(p["player_name"]) for p in all_pe_rows if p.get("context_conserved_flag")]
    short_sub_names = [
        str(p["player_name"])
        for p in all_pe_rows
        if (not p.get("is_starter")) and int(p.get("minutes_played") or 0) < 35 and int(p.get("minutes_played") or 0) >= 10
    ]
    if ctx_conserved_names or short_sub_names:
        sample_names = "、".join((short_sub_names or ctx_conserved_names)[:3])
        diff_bullets.append(
            f"球员期望口径对账：赛前预测按预设首发/常规比分展开，赛后复盘已按实际入场时段、在场比分差与下轮赛程留力动态校正（如 {sample_names} 等），避免将大比分领先控场或短时替补误判为状态低迷。"
        )

    pre_vs_post_diff = {
        "snapshot_source": snap_source,
        "snapshot_label": snap_label,
        "snapshot_saved_utc": saved_snapshot.get("saved_utc") if isinstance(saved_snapshot, dict) else None,
        "pre_match_outcome_probs": op_pre,
        "pre_match_top3_scores": pre_forecast.get("top_scorelines", [])[:3],
        "scoreline_check": score_check,
        "expected_npxg_for": snap_exp_hl.get("expected_npxg_for", hl.get("expected_npxg_for")),
        "expected_npxg_against": snap_exp_hl.get("expected_npxg_against", hl.get("expected_npxg_against")),
        "actual_npxg_for": hl.get("actual_npxg_for"),
        "actual_npxg_against": hl.get("actual_npxg_against"),
        "adjusted_npxg_for": hl.get("adjusted_npxg_for"),
        "adjusted_npxg_against": hl.get("adjusted_npxg_against"),
        "narrative_diff_bullets": diff_bullets,
    }

    # 2. Match Authenticity Verdict Banner
    tbl_by_ax = {r.get("axis_key"): r for r in comp_tbl}
    fin_act = float((tbl_by_ax.get("finishing_edge") or {}).get("actual_raw", 0.0))
    gk_act = float((tbl_by_ax.get("gk_goals_prevented") or {}).get("actual_raw", 0.0))

    if goal_diff > 0 and adj_net >= 0.35:
        auth_tag = "实至名归·过程与结果双赢"
        auth_tone = "green"
    elif goal_diff > 0 and adj_net < 0.05:
        if fin_act + gk_act >= 0.35:
            auth_tag = "效率掩盖过程·靠射术与门将抢下三分"
        elif act_net >= 0.30:
            auth_tag = "场面占优但含金量偏低·围攻低效险胜"
        else:
            auth_tag = "险胜抢下三分·比赛过程偏紧须警惕"
        auth_tone = "amber"
    elif goal_diff < 0 and adj_net >= 0.25:
        auth_tag = "过程占优反遭惩罚·终结与运气欠债"
        auth_tone = "amber"
    elif goal_diff < 0 and adj_net <= -0.35:
        auth_tag = "场面与结果全面落于下风·须战术纠偏"
        auth_tone = "red"
    elif goal_diff == 0 and abs(adj_net) >= 0.45:
        auth_tag = "平局掩盖场面差距·" + ("本应全取三分" if adj_net > 0 else "客/主场侥幸抢分")
        auth_tone = "amber"
    else:
        auth_tag = "势均力敌拉锯·细节决定归属"
        auth_tone = "blue"

    mvp = player_eval.get("mvp") if player_eval.get("available") else None
    overs = player_eval.get("overperformers", []) if player_eval.get("available") else []
    unders = player_eval.get("underperformers", []) if player_eval.get("available") else []
    inj_outs = (pa.get("summary") or {}).get("injured_sub_outs", []) if isinstance(pa, dict) else []

    # Deduplicate MVP vs Top Surprise (prefer next overperformer or notable cross-role contrast player)
    mvp_pid = int(mvp["player_id"]) if mvp and mvp.get("player_id") is not None else -1
    non_mvp_overs = [p for p in overs if int(p.get("player_id") or -2) != mvp_pid]
    cross_contrast = [
        p for p in all_pe_rows
        if p.get("role_divergence_code") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"
        and int(p.get("player_id") or -2) != mvp_pid
    ]
    if non_mvp_overs:
        top_ov = non_mvp_overs[0]
        top_ov_text = f"{top_ov['player_name']}（偏差 {top_ov['perf_vs_exp_score']:+.2f}，{top_ov['causes'][0]}）"
    elif cross_contrast:
        cc0 = cross_contrast[0]
        top_ov_text = f"{cc0['player_name']}（⚖️ 功过并存·攻强守漏，{cc0['causes'][0]}）"
    elif overs:
        top_ov_text = f"{overs[0]['player_name']}（与MVP同人，偏差 {overs[0]['perf_vs_exp_score']:+.2f}，{overs[0]['causes'][0]}）"
    else:
        top_ov_text = "全队发挥大体贴合赛前预期"

    verdict_banner = {
        "authenticity_tag": auth_tag,
        "authenticity_tone": auth_tone,
        "headline_summary": (
            f"{team_name}（{mi.get('venue_label', '')}）{mi.get('score', '')} 战胜 {mi.get('opponent', '')}，本场定性为「{auth_tag}」："
            if goal_diff > 0
            else f"{team_name}（{mi.get('venue_label', '')}）{mi.get('score', '')} {mi.get('opponent', '')}，本场定性为「{auth_tag}」："
        ) + (
            f"全场非点球机会 {hl.get('actual_npxg_for', 0):.2f} 比 {hl.get('actual_npxg_against', 0):.2f}，"
            f"扣除对手强弱与主客场红利后的含金量表现为 {hl.get('adjusted_npxg_for', 0):.2f} 比 {hl.get('adjusted_npxg_against', 0):.2f}（净值 {adj_net:+.2f}）。"
        ),
        "mvp_text": (
            f"{mvp['player_name']}（评分 {mvp['actual_rating']:.1f}，超出预期 {mvp['perf_vs_exp_score']:+.2f}，{mvp['causes'][0]}）"
            if mvp
            else "—"
        ),
        "top_overperformer_text": top_ov_text,
        "top_underperformer_text": (
            f"{unders[0]['player_name']}（偏差 {unders[0]['perf_vs_exp_score']:+.2f}，{unders[0]['causes'][0]}）"
            if unders
            else "全队无明显掉链子球员"
        ),
        "injury_alert_text": f"{'、'.join(inj_outs)} 比赛中伤退离场" if inj_outs else "本场未出现伤退减员",
    }

    # 3. Player Highlights & Flaws (explicitly preserving CROSS_ROLE_BOOST_PRIMARY_SLIP contrast)
    p_highlights: List[Dict[str, Any]] = []
    seen_hi = set()
    if mvp:
        p_highlights.append({
            "badge": "🌟 全场 MVP",
            "player_name": mvp["player_name"],
            "line": mvp["line"],
            "tactical_role": mvp.get("fine_tactical_role") or mvp.get("tactical_role") or "",
            "rating": mvp["actual_rating"],
            "perf_vs_exp": mvp["perf_vs_exp_score"],
            "stat_line": (
                f"出场{mvp['minutes_played']}分钟，评分 {mvp['actual_rating']:.1f}（赛前预期 {mvp['exp_rating']:.1f}），"
                + (
                    f"{mvp['saves']}次扑救、超额化解 {mvp['actual_goals_prevented']:+.2f} 球"
                    if mvp["line"] == "GK"
                    else f"{mvp['goals']}球{mvp['assists']}助，预期进球 {mvp['actual_xg']:.2f} / 预期助攻 {mvp['actual_xa']:.2f}，{mvp['actual_def_actions']}次防守"
                )
            ),
            "commentary": "；".join(mvp["causes"][:2]),
        })
        seen_hi.add(mvp["player_id"])

    for p in overs[:4]:
        if p["player_id"] in seen_hi:
            continue
        is_cross_slip = p.get("role_divergence_code") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"
        p_highlights.append({
            "badge": "⚖️ 功过并存·攻强守漏" if is_cross_slip else "📈 显著超预期",
            "player_name": p["player_name"],
            "line": p["line"],
            "tactical_role": p.get("fine_tactical_role") or p.get("tactical_role") or "",
            "rating": p["actual_rating"],
            "perf_vs_exp": p["perf_vs_exp_score"],
            "stat_line": (
                f"出场{p['minutes_played']}分钟，评分 {p['actual_rating']:.1f}（预期 {p['exp_rating']:.1f}），"
                + (f"超额扑救 {p['actual_goals_prevented']:+.2f} 球" if p["line"] == "GK" else f"{p['goals']}球{p['assists']}助，预期进球 {p['actual_xg']:.2f} / 预期助攻 {p['actual_xa']:.2f}")
            ),
            "commentary": "；".join(p["causes"][:2]),
        })
        seen_hi.add(p["player_id"])

    p_flaws: List[Dict[str, Any]] = []
    seen_fl = set()
    for p in unders[:4]:
        r_str = f"{p['actual_rating']:.1f}" if float(p.get("actual_rating") or 0.0) > 0.1 else "—"
        is_cross_slip = p.get("role_divergence_code") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"
        p_flaws.append({
            "badge": "⚖️ 功过并存·攻强守漏" if is_cross_slip else "📉 低于预期",
            "player_name": p["player_name"],
            "line": p["line"],
            "tactical_role": p.get("fine_tactical_role") or p.get("tactical_role") or "",
            "rating": p["actual_rating"],
            "perf_vs_exp": p["perf_vs_exp_score"],
            "stat_line": (
                f"出场{p['minutes_played']}分钟，评分 {r_str}（预期 {p['exp_rating']:.1f}），"
                f"预期进球 {p['actual_xg']:.2f}（本场预期 {p['exp_xg']:.2f}），预期助攻 {p['actual_xa']:.2f}（本场预期 {p['exp_xa']:.2f}）"
            ),
            "commentary": "；".join(p["causes"][:2]),
        })
        seen_fl.add(p["player_id"])

    # Also capture major mistake / injury sub-out / CROSS_ROLE_BOOST_PRIMARY_SLIP even if scalar rating was borderline
    for p in all_pe_rows:
        if p["player_id"] in seen_fl:
            continue
        is_cross_slip = p.get("role_divergence_code") == "CROSS_ROLE_BOOST_PRIMARY_SLIP"
        if p["errors_led_shot"] >= 1 or p["red_cards"] >= 1 or p["injured_sub_out"] or p["big_chances_missed"] >= 2 or is_cross_slip:
            badge = (
                "🚑 伤退警报"
                if p["injured_sub_out"]
                else (
                    "🟥 红牌代价"
                    if p["red_cards"] >= 1
                    else (
                        "⚖️ 功过并存·攻强守漏"
                        if is_cross_slip
                        else "⚠️ 关键失误/浪费机会"
                    )
                )
            )
            r_str = f"{p['actual_rating']:.1f}" if float(p.get("actual_rating") or 0.0) > 0.1 else "—"
            stat_tail = (
                "，比赛中途伤退"
                if p["injured_sub_out"]
                else (
                    f"，主责雷达 {float(p.get('primary_role_delta', 0.0)):+.1f} / 跨责 {float(p.get('cross_role_delta', 0.0)):+.1f}"
                    if is_cross_slip
                    else f"，失误 {p['errors_led_shot']} 次 / 错失绝佳机会 {p['big_chances_missed']} 次"
                )
            )
            p_flaws.append({
                "badge": badge,
                "player_name": p["player_name"],
                "line": p["line"],
                "tactical_role": p.get("fine_tactical_role") or p.get("tactical_role") or "",
                "rating": p["actual_rating"],
                "perf_vs_exp": p["perf_vs_exp_score"],
                "stat_line": f"出场{p['minutes_played']}分钟，评分 {r_str}{stat_tail}",
                "commentary": "；".join(p["causes"][:2]),
            })
            seen_fl.add(p["player_id"])

    player_highlights_and_flaws = {
        "highlights": p_highlights,
        "flaws": p_flaws,
        "opponent_spotlight": player_eval.get("opponent_match_players") or {"available": False},
    }

    # 4. Key Insights (4-5 Broadcaster & Sporting Director Takeaways)
    insights: List[Dict[str, str]] = []
    # Insight 1: Process vs Result
    insights.append({
        "category": "含金量与过程透视",
        "title": f"「{auth_tag}」—— 含金量净值 {adj_net:+.2f} vs 净胜球 {goal_diff:+d}",
        "detail": (
            f"本场门前射术转化 {fin_act:+.2f}、门将超额扑救 {gk_act:+.2f}，临门一脚与门线合计贡献 {fin_act + gk_act:+.2f} 球；"
            f"在结合对手实力与主客场折算后，真实过程净值为 {adj_net:+.2f}（{'具备强队可持续赢球底盘' if adj_net >= 0.30 else ('整体过程偏紧，若终结效率不回暖后续仍有失分风险' if adj_net < 0 else '整体处于势均力敌区间')}）。"
        ),
    })

    # Insight 2: Tactical Structure & Channels
    ch_cmp = tactical_review.get("channel_comparison") or []
    if ch_cmp:
        top_att_ch = max(ch_cmp, key=lambda x: x["match_npxg_for"])
        top_def_ch = max(ch_cmp, key=lambda x: x["match_npxg_against"])
        att_avg = float(top_att_ch.get("season_avg_for", max(0.0, float(top_att_ch["match_npxg_for"]) - float(top_att_ch["delta_attack_vs_avg"]))))
        def_avg = float(top_def_ch.get("season_avg_against", max(0.0, float(top_def_ch["match_npxg_against"]) - float(top_def_ch["delta_defense_vs_avg"]))))
        att_cmp = f"高出赛季场均({att_avg:.2f}) {abs(top_att_ch['delta_attack_vs_avg']):.2f}" if top_att_ch["delta_attack_vs_avg"] >= 0 else f"低于赛季场均({att_avg:.2f}) {abs(top_att_ch['delta_attack_vs_avg']):.2f}"
        def_cmp = f"较赛季场均({def_avg:.2f})多 {abs(top_def_ch['delta_defense_vs_avg']):.2f}" if top_def_ch["delta_defense_vs_avg"] >= 0 else f"较赛季场均({def_avg:.2f})少 {abs(top_def_ch['delta_defense_vs_avg']):.2f}"
        insights.append({
            "category": "进攻落点与防线承压",
            "title": f"火力集中在「{top_att_ch['channel_zh']}」，防线主要考验在「{top_def_ch['channel_zh']}」",
            "detail": (
                f"「{top_att_ch['channel_zh']}」打出 {top_att_ch['match_npxg_for']:.2f} 预期进球（{att_cmp}）；"
                f"防守端「{top_def_ch['channel_zh']}」被对手拿到 {top_def_ch['match_npxg_against']:.2f} 预期进球（{def_cmp}）。"
                f"下一场针对对手特点，可重点优化肋部渗透与对应防区的协防保护。"
            ),
        })

    # Insight 3: Player Expectation Divergence (direction, position & cross-role contrast aware)
    if overs or unders or cross_contrast:
        ov_str = "、".join(x["player_name"] for x in overs[:2])
        un_str = "、".join(x["player_name"] for x in unders[:2])
        if overs and unders:
            un_role_zh = "锋线" if unders[0].get("line") == "FWD" else "关键点"
            ins3_title = f"亮点挺身而出（{ov_str}）vs {un_role_zh}状态偏低（{un_str}）"
        elif overs:
            ins3_title = f"亮点表现突出（{ov_str}），全队无明显低迷短板"
        elif cross_contrast:
            ins3_title = f"职责分化显现（{cross_contrast[0]['player_name']} 功过并存）"
        else:
            ins3_title = f"整体发挥贴合预期，局部低迷需警觉（{un_str}）"
        cross_tail = (
            f"职责分化方面，{cross_contrast[0]['player_name']}呈现「攻强守漏」分化（主责雷达 {float(cross_contrast[0].get('primary_role_delta', 0.0)):+.1f} / 跨责 {float(cross_contrast[0].get('cross_role_delta', 0.0)):+.1f}）。"
            if cross_contrast
            else ""
        )
        insights.append({
            "category": "球员表现分化与归因",
            "title": ins3_title,
            "detail": (
                (f"亮点方面，{overs[0]['player_name']}{overs[0]['causes'][0]}。" if overs else "")
                + (f"低迷方面，{unders[0]['player_name']}{unders[0]['causes'][0]}。" if unders else "")
                + cross_tail
            ),
        })

    # Insight 4: Physical Readiness & Next-Match Domino Effect (STRICTLY split Q2/Q3 load vs Q4 non-load!)
    pas = pa.get("summary") or {} if isinstance(pa, dict) else {}
    down_list = pas.get("quadrant_downgrades") or []
    g10_list = pas.get("manual_gate_10_triggers") or []
    pa_audit_rows = (pa.get("player_audit_rows") or []) if isinstance(pa, dict) else []
    audit_by_name = {str(r.get("player_name") or ""): r for r in pa_audit_rows}
    load_down_names = [
        nm for nm in down_list
        if str((audit_by_name.get(nm) or {}).get("post_quadrant") or "") in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE")
    ]
    non_load_q4_names = [
        nm for nm in down_list
        if str((audit_by_name.get(nm) or {}).get("post_quadrant") or "") == "Q4_NON_LOAD_DECLINE"
    ]
    other_down_names = [nm for nm in down_list if nm not in load_down_names and nm not in non_load_q4_names]

    confirmed_out_names = {
        str(p.get("player_name", "")).strip().lower()
        for p in ((engine2_ml or {}).get("players") or [])
        if str(p.get("risk_tier") or "") == "UNAVAILABLE_OUT" or not p.get("is_available_for_selection", True)
    } | {
        str(p.get("player_name", "")).strip().lower()
        for p in pa_audit_rows
        if str(p.get("post_quadrant") or "") == "UNAVAILABLE_OUT"
    }
    if inj_outs or down_list or g10_list:
        parts_phys = []
        if inj_outs:
            conf_inj = [nm for nm in inj_outs if str(nm).strip().lower() in confirmed_out_names]
            pend_inj = [nm for nm in inj_outs if str(nm).strip().lower() not in confirmed_out_names]
            if conf_inj:
                parts_phys.append(f"{'、'.join(conf_inj)} 比赛中伤退，已进入官方伤停名单、确认缺席下轮")
            if pend_inj:
                parts_phys.append(f"{'、'.join(pend_inj)} 比赛中伤退，下轮出战存疑")
        if load_down_names:
            parts_phys.append(f"{'、'.join(load_down_names)} 赛后因赛程累积负荷进入过载/透支预警，下轮需提前安排对位轮换或60分钟保护，防连续征战诱发二次伤病")
        if non_load_q4_names:
            parts_phys.append(f"{'、'.join(non_load_q4_names)} 负荷储备仍充沛但场上跑动/机能预期偏低，属非负荷型状态走低，建议赛前与队医核查隐性微伤、训练投入或战术适配（非连续征战过载所致）")
        if other_down_names:
            parts_phys.append(f"{'、'.join(other_down_names)} 赛后综合体能预期出现降档")
        if g10_list:
            parts_phys.append(f"赛后建议队医与教练组重点跟进 {'、'.join(g10_list)} 的恢复情况")
        insights.append({
            "category": "体能损耗与下轮轮换预警",
            "title": f"本场折损 {len(inj_outs)} 名伤退球员，{len(load_down_names)} 人负荷降档 / {len(non_load_q4_names)} 人非负荷异常偏低",
            "detail": "；".join(parts_phys) + "。",
        })
    else:
        insights.append({
            "category": "体能损耗与下轮轮换预警",
            "title": "全队经受住本场体能消耗，无新增伤退与象限降档",
            "detail": "出场主力虽经历常规单场急性体能消耗，但经下轮赛前自然恢复后整体储备仍处于可控区间。",
        })

    # Insight 5: Season Trajectory & Opponent Calibration (strictly sign-aware!)
    opp_b = (pre_exp.get("opponent_baseline") or {})
    red_f, red_a = int(mi.get("red_card_mins_for", 0)), int(mi.get("red_card_mins_against", 0))
    red_txt = f"（含红牌少打时间 我方{red_f}分钟/对手{red_a}分钟）" if (red_f > 0 or red_a > 0) else "全程11打11"
    d_att_bp = float(bp.get("delta_npxg_for", 0.0))
    d_def_bp = float(bp.get("delta_npxg_against", 0.0))
    if d_def_bp <= -0.005:
        ins5_title = f"对阵 {mi.get('opponent', '对手')} 后，防守底盘继续稳固"
        def_verb = "进一步压低至"
    elif d_def_bp >= 0.005:
        ins5_title = f"对阵 {mi.get('opponent', '对手')} 后，防线失位信号微幅抬头"
        def_verb = "微幅上移至"
    else:
        ins5_title = f"对阵 {mi.get('opponent', '对手')} 后，赛季攻防底盘保持平稳"
        def_verb = "维持在"
    att_verb = "小幅上修至" if d_att_bp >= 0.005 else ("微幅回调至" if d_att_bp <= -0.005 else "维持在")
    insights.append({
        "category": "赛季走势更新",
        "title": ins5_title,
        "detail": (
            f"本场{red_txt}、僵持时段占比 {mi.get('close_game_ratio', 1.0):.0%}；"
            f"结合 {mi.get('opponent', '对手')} 本赛季攻防基线（场均进攻 {opp_b.get('opp_smoothed_xg_for', 1.32):.2f} / 失防 {opp_b.get('opp_smoothed_xg_against', 1.32):.2f}），"
            f"球队赛季场均进攻基准{att_verb} {bp.get('posterior_smoothed_npxg_for', 0):.2f}（{d_att_bp:+.3f}），"
            f"场均防守失位{def_verb} {bp.get('posterior_smoothed_npxg_against', 0):.2f}（{d_def_bp:+.3f}）。"
        ),
    })

    # 5. Key Data Updates Ledger
    prior_net = round(float(bp.get("prior_smoothed_npxg_for", 0.0)) - float(bp.get("prior_smoothed_npxg_against", 0.0)), 3)
    post_net = round(float(bp.get("posterior_smoothed_npxg_for", 0.0)) - float(bp.get("posterior_smoothed_npxg_against", 0.0)), 3)
    team_updates = [
        {
            "metric": "赛季场均进攻基准（非点球预期进球）",
            "before": f"{bp.get('prior_smoothed_npxg_for', 0):.3f}",
            "after": f"{bp.get('posterior_smoothed_npxg_for', 0):.3f}",
            "delta": f"{bp.get('delta_npxg_for', 0):+.3f}",
            "meaning": "进攻真实实力底盘小幅上修" if float(bp.get("delta_npxg_for", 0)) > 0 else "进攻输出底盘小幅回调",
        },
        {
            "metric": "赛季场均防守基准（非点球预期失球，越低越好）",
            "before": f"{bp.get('prior_smoothed_npxg_against', 0):.3f}",
            "after": f"{bp.get('posterior_smoothed_npxg_against', 0):.3f}",
            "delta": f"{bp.get('delta_npxg_against', 0):+.3f}",
            "meaning": "防线稳健度进一步加固" if float(bp.get("delta_npxg_against", 0)) < 0 else "防线场均失位抬头，需警惕",
        },
        {
            "metric": "赛季净胜实力基准（攻防净差）",
            "before": f"{prior_net:+.3f}",
            "after": f"{post_net:+.3f}",
            "delta": f"{post_net - prior_net:+.3f}",
            "meaning": "球队整体竞争力持续抬升" if (post_net - prior_net) >= 0 else "整体净效小幅回落",
        },
    ]

    # Player threshold crossings (<270m -> >=270m core tier), quadrant migrations, 14d red/amber, Gate 10
    min_thr = int(cfg.get("min_player_minutes", 270))
    threshold_crossings: List[Dict[str, Any]] = []
    for p in (player_eval.get("all_players") or []):
        prev_m = int(p.get("prior_mins", 0))
        new_m = prev_m + int(p.get("minutes_played", 0))
        if prev_m < min_thr <= new_m:
            threshold_crossings.append({
                "player_name": p["player_name"],
                "line": p["line"],
                "prior_mins": prev_m,
                "new_mins": new_m,
                "note": f"本场后累计出勤跨过 {min_thr} 分钟，正式进入常规主力评估区间",
            })

    quadrant_migrations: List[Dict[str, Any]] = []
    if isinstance(pa, dict) and pa.get("available"):
        for ar in pa.get("player_audit_rows", []):
            pre_q = str(ar.get("pre_quadrant") or "")
            post_q = str(ar.get("post_quadrant") or "")
            d_rd = ar.get("delta_readiness")
            if (pre_q and post_q and pre_q != post_q) or ar.get("injured_sub_out"):
                quadrant_migrations.append({
                    "player_name": ar["player_name"],
                    "tactical_role": ar["tactical_role"],
                    "pre_readiness": ar["pre_readiness"],
                    "post_readiness": ar["post_readiness"],
                    "delta_readiness": d_rd,
                    "quadrant_shift": ar["quadrant_shift"],
                    "injured_sub_out": bool(ar["injured_sub_out"]),
                })

    wl_alerts: List[Dict[str, Any]] = []
    if isinstance(engine2, dict):
        for w in engine2.get("player_14d_workload_board") or []:
            if w.get("load_light") in ("RED_HIGH_RISK", "AMBER_WATCH"):
                wl_alerts.append({
                    "player_name": w["player_name"],
                    "line": w["line"],
                    "mins_14d": int(w["mins_14d"]),
                    "games_14d": int(w["games_14d"]),
                    "load_light": w["load_light"],
                })

    wl_alerts.sort(key=lambda r: (0 if r["load_light"] == "RED_HIGH_RISK" else 1, -r["mins_14d"], r["player_name"]))

    key_data_updates = {
        "team_posterior_updates": team_updates,
        "core_threshold_crossings": threshold_crossings,
        "quadrant_migrations": quadrant_migrations,
        "workload_alerts_14d": wl_alerts[:10],
        "gate10_triggers_post": list(g10_list),
    }

    return {
        "verdict_banner": verdict_banner,
        "pre_vs_post_diff": pre_vs_post_diff,
        "player_highlights_and_flaws": player_highlights_and_flaws,
        "key_insights": insights,
        "key_data_updates": key_data_updates,
    }
