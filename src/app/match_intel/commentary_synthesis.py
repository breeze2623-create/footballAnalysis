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

    headline_pitch = (
        f"{fx.get('competition', '')}，{team_name}（{venue}）迎战 {opp_name}，整体比赛基调偏向「{tone}」。"
        f"{team_name} 预期机会净值占优（预期非点球机会 {hl.get('expected_npxg_for', 0):.2f} 比 {hl.get('expected_npxg_against', 0):.2f}），"
        f"胜/平/负概率为 {op.get('win_pct', 0):.1f}% / {op.get('draw_pct', 0):.1f}% / {op.get('loss_pct', 0):.1f}%，"
        f"最有可能出现的比分为 {top3_str}。"
    )

    storylines: List[str] = []
    # Storyline 1: Tactical matchup / channels
    axes_m = tactical_matchup.get("axes_matrix") or []
    if axes_m:
        storylines.append(f"战术主轴：{axes_m[0]['verdict']}")
    # Storyline 2: Key player expectation / 1v1
    battles = tactical_matchup.get("key_1v1_battles") or []
    spotlights = player_dossier.get("spotlights") or []
    if battles:
        storylines.append(f"胜负手对位：{battles[0]['matchup']}——{battles[0]['focus']}")
    elif spotlights:
        storylines.append(f"核心球员看点：{spotlights[0]['player_name']}（{spotlights[0]['role_tag']}），{spotlights[0]['headline']}")
    # Storyline 3: Fatigue / opponent context
    opp_tier = opp_profile.get("data_tier", "BASELINE_FALLBACK")
    if opp_tier != "BASELINE_FALLBACK":
        rec = opp_profile.get("recent_record") or {}
        opp_tags = "、".join((opp_profile.get("style_tags") or [])[:2])
        storylines.append(
            f"对手近况：{opp_name} 常用 {opp_profile.get('primary_formation') or '—'}（风格偏{opp_tags}），"
            f"近阶段战绩 {rec.get('wins', 0)}胜{rec.get('draws', 0)}平{rec.get('losses', 0)}负（近5场 {rec.get('form_string') or '—'}），"
            f"目前公开伤停 {len(opp_profile.get('unavailable_players') or [])} 人。"
        )
    else:
        storylines.append(
            f"对手背景：暂缺 {opp_name} 近期细粒度比赛样本，按联赛攻防基准其场均预期进球 "
            f"{opp_profile.get('baseline', {}).get('xg_for', 1.32) if opp_profile.get('baseline') else 1.32:.2f}。"
        )

    # Watch Windows
    pm_ctx = preview_core.get("pre_match_readiness_context") or {}
    rot = pm_ctx.get("rotation_plan", {}) if isinstance(pm_ctx, dict) else {}
    q2_names = [x["player_name"] for x in rot.get("sub_cap_60m_q2", [])][:3]
    red_names = [x["player_name"] for x in rot.get("rest_or_medical_red", [])][:3]
    q4_names = [x["player_name"] for x in rot.get("manual_gate_10_q4", [])][:3]

    watch_windows = [
        f"前25分钟（开局定调）：观察 {team_name} 能否打穿优势通道，兑现 {float((preview_core.get('match_expected') or {}).get('raw_metrics', {}).get('half_pitch_tilt', 0.5)):.1%} 的前场压制预期。",
        f"60至65分钟（体能拐点）：{'紧盯高负荷主力 ' + '、'.join(q2_names) + ' 的保护性换人时机，防逼抢断电与拉伤。' if q2_names else '双方逼抢开始掉速、第一波战术换人登场，中场节奏大概率在此易手。'}",
        f"75分钟后（收官变招）：{'重点关注替补席 ' + '、'.join(p['player_name'] for p in (player_dossier.get('projected_bench') or [])[:3]) + ' 登场后的速度冲击。' if player_dossier.get('projected_bench') else '定位球与反击效率将成为绝杀关键。'}",
    ]

    risks: List[str] = []
    if red_names:
        risks.append(f"高负荷伤病预警：{'、'.join(red_names)}")
    if q4_names:
        risks.append(f"近期状态异常走低（赛前须重点核实身体与心态）：{'、'.join(q4_names)}")
    unavail_our = [p["player_name"] for p in (player_dossier.get("unavailable_watch") or [])][:4]
    if unavail_our:
        risks.append(f"伤停缺阵：{'、'.join(unavail_our)}")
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
    # Largest positive & negative 7-axis surprises
    comp_tbl = review_core.get("comparison_table") or []
    if comp_tbl:
        def _axis_surprise(r: Dict[str, Any]) -> float:
            return float(r["actual_score"]) - float(r["expected_score"])
        best_ax = max(comp_tbl, key=_axis_surprise)
        worst_ax = min(comp_tbl, key=_axis_surprise)
        diff_bullets.append(
            f"最大亮点环节在「{best_ax['axis_zh']}」（雷达评分由预期 {best_ax['expected_score']:.1f} 升至 {best_ax['actual_score']:.1f}）；"
            f"最大落差环节在「{worst_ax['axis_zh']}」（由预期 {worst_ax['expected_score']:.1f} 跌至 {worst_ax['actual_score']:.1f}）。"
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
        "top_overperformer_text": (
            f"{overs[0]['player_name']}（偏差 {overs[0]['perf_vs_exp_score']:+.2f}，{overs[0]['causes'][0]}）"
            if overs
            else "全队发挥大体贴合赛前预期"
        ),
        "top_underperformer_text": (
            f"{unders[0]['player_name']}（偏差 {unders[0]['perf_vs_exp_score']:+.2f}，{unders[0]['causes'][0]}）"
            if unders
            else "全队无明显掉链子球员"
        ),
        "injury_alert_text": f"{'、'.join(inj_outs)} 比赛中伤退离场" if inj_outs else "本场未出现伤退减员",
    }

    # 3. Player Highlights & Flaws
    p_highlights: List[Dict[str, Any]] = []
    seen_hi = set()
    if mvp:
        p_highlights.append({
            "badge": "🌟 全场 MVP",
            "player_name": mvp["player_name"],
            "line": mvp["line"],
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
        p_highlights.append({
            "badge": "📈 显著超预期",
            "player_name": p["player_name"],
            "line": p["line"],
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
        p_flaws.append({
            "badge": "📉 低于预期",
            "player_name": p["player_name"],
            "line": p["line"],
            "rating": p["actual_rating"],
            "perf_vs_exp": p["perf_vs_exp_score"],
            "stat_line": (
                f"出场{p['minutes_played']}分钟，评分 {p['actual_rating']:.1f}（预期 {p['exp_rating']:.1f}），"
                f"预期进球 {p['actual_xg']:.2f}（常态 {p['exp_xg']:.2f}），预期助攻 {p['actual_xa']:.2f}（常态 {p['exp_xa']:.2f}）"
            ),
            "commentary": "；".join(p["causes"][:2]),
        })
        seen_fl.add(p["player_id"])

    # Also capture major mistake / injury sub-out even if rating was borderline
    for p in (player_eval.get("all_players") or []):
        if p["player_id"] in seen_fl:
            continue
        if p["errors_led_shot"] >= 1 or p["red_cards"] >= 1 or p["injured_sub_out"] or p["big_chances_missed"] >= 2:
            badge = "🚑 伤退警报" if p["injured_sub_out"] else ("🟥 红牌代价" if p["red_cards"] >= 1 else "⚠️ 关键失误/浪费机会")
            p_flaws.append({
                "badge": badge,
                "player_name": p["player_name"],
                "line": p["line"],
                "rating": p["actual_rating"],
                "perf_vs_exp": p["perf_vs_exp_score"],
                "stat_line": f"出场{p['minutes_played']}分钟，评分 {p['actual_rating']:.1f}" + ("，比赛中途伤退" if p["injured_sub_out"] else f"，失误 {p['errors_led_shot']} 次 / 错失绝佳机会 {p['big_chances_missed']} 次"),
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
        att_dir = "高出" if top_att_ch["delta_attack_vs_avg"] >= 0 else "低于"
        def_dir = "多于" if top_def_ch["delta_defense_vs_avg"] >= 0 else "少于"
        insights.append({
            "category": "进攻落点与防线承压",
            "title": f"火力集中在「{top_att_ch['channel_zh']}」，防线主要考验在「{top_def_ch['channel_zh']}」",
            "detail": (
                f"「{top_att_ch['channel_zh']}」打出 {top_att_ch['match_npxg_for']:.2f} 预期进球（{att_dir}赛季场均 {abs(top_att_ch['delta_attack_vs_avg']):.2f}）；"
                f"防守端「{top_def_ch['channel_zh']}」被对手拿到 {top_def_ch['match_npxg_against']:.2f} 预期进球（{def_dir}赛季场均 {abs(top_def_ch['delta_defense_vs_avg']):.2f}）。"
                f"下一场针对对手特点，可重点优化肋部渗透与对应防区的协防保护。"
            ),
        })

    # Insight 3: Player Expectation Divergence
    if overs or unders:
        ov_str = "、".join(x["player_name"] for x in overs[:2]) or "无"
        un_str = "、".join(x["player_name"] for x in unders[:2]) or "无"
        insights.append({
            "category": "球员表现分化与归因",
            "title": f"奇兵挺身而出（{ov_str}）vs 锋线核心失准（{un_str}）",
            "detail": (
                (f"亮点方面，{overs[0]['player_name']}{overs[0]['causes'][0]}。" if overs else "")
                + (f"低迷方面，{unders[0]['player_name']}{unders[0]['causes'][0]}。" if unders else "")
            ),
        })

    # Insight 4: Physical Readiness & Next-Match Domino Effect
    pas = pa.get("summary") or {} if isinstance(pa, dict) else {}
    down_list = pas.get("quadrant_downgrades") or []
    g10_list = pas.get("manual_gate_10_triggers") or []
    if inj_outs or down_list or g10_list:
        parts_phys = []
        if inj_outs:
            parts_phys.append(f"{'、'.join(inj_outs)} 比赛中伤退，下轮出战存疑")
        if down_list:
            parts_phys.append(f"{'、'.join(down_list)} 赛后体能与状态出现明显降档")
        if g10_list:
            parts_phys.append(f"赛后建议队医与教练组重点跟进 {'、'.join(g10_list)} 的恢复情况")
        insights.append({
            "category": "体能损耗与下轮轮换预警",
            "title": f"本场折损 {len(inj_outs)} 名伤退球员，{len(down_list)} 人体能状态明显下滑",
            "detail": "；".join(parts_phys) + "。下轮排兵布阵需提前准备对位轮换，避免连续征战诱发二次伤病。",
        })
    else:
        insights.append({
            "category": "体能损耗与下轮轮换预警",
            "title": "全队经受住本场体能考验，无新增伤退与状态滑坡",
            "detail": "主力框架整体跑动与对抗维持在健康水准，体能底盘足以平稳衔接下一轮赛程。",
        })

    # Insight 5: Season Trajectory & Opponent Calibration
    opp_b = (pre_exp.get("opponent_baseline") or {})
    red_f, red_a = int(mi.get("red_card_mins_for", 0)), int(mi.get("red_card_mins_against", 0))
    red_txt = f"（含红牌少打时间 我方{red_f}分钟/对手{red_a}分钟）" if (red_f > 0 or red_a > 0) else "全程11打11"
    insights.append({
        "category": "赛季走势更新",
        "title": f"对阵 {mi.get('opponent', '对手')} 后，防守底盘继续稳固",
        "detail": (
            f"本场{red_txt}、僵持时段占比 {mi.get('close_game_ratio', 1.0):.0%}；"
            f"结合 {mi.get('opponent', '对手')} 本赛季攻防基线（场均进攻 {opp_b.get('opp_smoothed_xg_for', 1.32):.2f} / 失防 {opp_b.get('opp_smoothed_xg_against', 1.32):.2f}），"
            f"球队赛季场均进攻基准微调至 {bp.get('posterior_smoothed_npxg_for', 0):.2f}（{bp.get('delta_npxg_for', 0):+.3f}），"
            f"场均防守失位进一步压低至 {bp.get('posterior_smoothed_npxg_against', 0):.2f}（{bp.get('delta_npxg_against', 0):+.3f}）。"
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
            if (pre_q and post_q and pre_q != post_q) or (d_rd is not None and abs(float(d_rd)) >= 4.0) or ar.get("injured_sub_out"):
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
