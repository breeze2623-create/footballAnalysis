from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.common.math_utils import clamp
from src.engine.facade import (
    compute_mc_timeline_15m,
    compute_poisson_scoreline_matrix,
    dixon_coles_tau as _dixon_coles_tau,
    poisson_pmf as _poisson_pmf,
)


def compute_scoreline_forecast(
    expected_npxg_for: float,
    expected_npxg_against: float,
    expected_finishing_edge: float = 0.0,
    expected_gk_prevented: float = 0.0,
    penalty_rate_for: float = 0.11,
    penalty_rate_against: float = 0.11,
    is_home: bool = True,
    expected_tilt: float = 0.50,
    expected_ppda: float = 11.0,
    expected_set_play_diff: float = 0.0,
    our_team_name: str = "我方",
    opp_team_name: str = "对手",
    fatigue: Optional[Dict[str, Any]] = None,
    pre_readiness_ctx: Optional[Dict[str, Any]] = None,
    opp_profile: Optional[Dict[str, Any]] = None,
    strongest_channel_zh: Optional[str] = None,
    weakest_channel_zh: Optional[str] = None,
    max_goals: int = 7,
    our_gk_goals_prevented_p90: Optional[float] = None,
    our_gk_ml_delta: float = 0.0,
    opp_gk_goals_prevented_p90: Optional[float] = None,
    our_tempo_weights_15m: Optional[Sequence[float]] = None,
    opp_tempo_weights_15m: Optional[Sequence[float]] = None,
    sim_params: Optional[Dict[str, Any]] = None,
    player_dossier: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Broadcaster scoreline & match-script wrapper.
    Delegates pure numeric bivariate Poisson + Dixon-Coles + 15m MC timeline to `src.engine.facade`,
    and attaches Chinese broadcaster scenario playbooks strictly within `src/app/`.
    """
    core = compute_poisson_scoreline_matrix(
        expected_npxg_for=expected_npxg_for,
        expected_npxg_against=expected_npxg_against,
        expected_finishing_edge=expected_finishing_edge,
        expected_gk_prevented=None if our_gk_goals_prevented_p90 is not None else expected_gk_prevented,
        our_gk_goals_prevented_p90=our_gk_goals_prevented_p90,
        our_gk_ml_delta=our_gk_ml_delta,
        opp_gk_goals_prevented_p90=opp_gk_goals_prevented_p90,
        penalty_rate_for=penalty_rate_for,
        penalty_rate_against=penalty_rate_against,
        max_goals=max_goals,
        sim_params=sim_params,
    )
    lam_for = float(core["lambda_goals_for"])
    lam_ag = float(core["lambda_goals_against"])
    op = core["outcome_probs"]
    mk = core["markets"]

    scenarios = _build_scenario_playbooks(
        our_team_name=our_team_name,
        opp_team_name=opp_team_name,
        is_home=is_home,
        lam_for=lam_for,
        lam_ag=lam_ag,
        win_p=float(op["win"]),
        draw_p=float(op["draw"]),
        loss_p=float(op["loss"]),
        win_pct_disp=float(op["win_pct"]),
        draw_pct_disp=float(op["draw_pct"]),
        loss_pct_disp=float(op["loss_pct"]),
        over25_p=float(mk["over_2_5_pct"]) / 100.0,
        expected_tilt=expected_tilt,
        expected_ppda=expected_ppda,
        expected_set_play_diff=expected_set_play_diff,
        top_scorelines=core["top_scorelines"],
        fatigue=fatigue,
        pre_readiness_ctx=pre_readiness_ctx,
        opp_profile=opp_profile,
        strongest_channel_zh=strongest_channel_zh,
        weakest_channel_zh=weakest_channel_zh,
        player_dossier=player_dossier,
    )
    mc_15m = compute_mc_timeline_15m(
        lam_for=lam_for,
        lam_ag=lam_ag,
        our_tempo_weights=our_tempo_weights_15m,
        opp_tempo_weights=opp_tempo_weights_15m,
    )
    core["scenarios"] = scenarios
    core["mc_timeline_15m"] = mc_15m
    return core


def _build_scenario_playbooks(
    our_team_name: str,
    opp_team_name: str,
    is_home: bool,
    lam_for: float,
    lam_ag: float,
    win_p: float,
    draw_p: float,
    loss_p: float,
    over25_p: float,
    expected_tilt: float,
    expected_ppda: float,
    expected_set_play_diff: float,
    top_scorelines: List[Dict[str, Any]],
    fatigue: Optional[Dict[str, Any]],
    pre_readiness_ctx: Optional[Dict[str, Any]],
    opp_profile: Optional[Dict[str, Any]],
    strongest_channel_zh: Optional[str],
    weakest_channel_zh: Optional[str],
    win_pct_disp: Optional[float] = None,
    draw_pct_disp: Optional[float] = None,
    loss_pct_disp: Optional[float] = None,
    player_dossier: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    from src.app.rendering.theme import resolve_starting_60m_protection_names

    venue_zh = "主场" if is_home else "客场"
    att_ch = strongest_channel_zh or "优势进攻通道"
    def_ch = weakest_channel_zh or "防线薄弱侧"
    q2_names = resolve_starting_60m_protection_names(player_dossier, pre_readiness_ctx, limit=3)
    q2_str = "、".join(q2_names) if q2_names else ""
    opp_form = (opp_profile or {}).get("primary_formation") or "既定阵型"
    opp_tags = "、".join(((opp_profile or {}).get("style_tags") or [])[:2]) or "常规攻防节奏"
    # Distinguish 3/5-back wingbacks from 4-back fullbacks accurately
    opp_form_parts = [int(x) for x in str(opp_form).replace(" ", "").split("-") if x.isdigit()]
    opp_back_line = opp_form_parts[0] if opp_form_parts else 4
    opp_wide_def_zh = "边翼卫" if opp_back_line in (3, 5) else "边后卫"

    base_list = list(top_scorelines[:2])
    base_keys = {s["score"] for s in base_list}
    top3_scores = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in base_list)
    win_scores_distinct = [s for s in top_scorelines if s["outcome"] == "W" and s["score"] not in base_keys]
    win_scores = win_scores_distinct if len(win_scores_distinct) >= 2 else (win_scores_distinct + [s for s in top_scorelines if s["outcome"] == "W" and s["score"] in base_keys])
    adv_scores_distinct = [s for s in top_scorelines if s["outcome"] in ("D", "L") and s["score"] not in base_keys]
    adv_scores = adv_scores_distinct if len(adv_scores_distinct) >= 2 else (adv_scores_distinct + [s for s in top_scorelines if s["outcome"] in ("D", "L") and s["score"] in base_keys])
    best_win = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in win_scores[:2]) or "2-0 / 2-1"
    best_adv = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in adv_scores[:2]) or "1-1 / 0-1"

    tempo_desc = "开放对攻、转换频繁" if over25_p >= 0.55 else ("节奏偏稳、阵地拉锯" if over25_p <= 0.42 else "攻守平衡、中段提速")
    ctrl_desc = (
        f"{our_team_name}以 {expected_tilt:.1%} 预期半场倾斜主动压制"
        if expected_tilt >= 0.53
        else (f"{opp_team_name}具备较强反压制能力，双方中场均势缠斗" if expected_tilt >= 0.47 else f"{our_team_name}客场受压，侧重防反与空间利用")
    )
    sp_edge = (
        f"定位球净预期 {expected_set_play_diff:+.2f} 占优，角球/任意球是破密集僵局的重要武器"
        if expected_set_play_diff >= 0.08
        else (f"定位球净预期 {expected_set_play_diff:+.2f} 偏弱，须警惕对手死球二次进攻" if expected_set_play_diff <= -0.08 else "定位球攻防大体均势")
    )

    fat_note = ""
    if isinstance(fatigue, dict) and float(fatigue.get("ppda_multiplier", 1.0)) >= 1.05:
        fat_note = "受赛程消耗影响，60分钟后前场逼抢强度大概率自然回落。"
    else:
        fat_note = "全队体能储备充沛，下半场中段仍有足够资本维持高强度提速。"

    # Mutually-exclusive normalized 3-branch scenario probabilities summing strictly to 100%
    raw_base = clamp(max(win_p, draw_p, loss_p) * 100.0 + min(draw_p, 0.22) * 35.0, 38.0, 56.0)
    raw_fast = max(12.0, win_p * 100.0 * 0.52)
    raw_adv = max(12.0, (draw_p * 0.45 + loss_p) * 100.0)
    tot_raw = raw_base + raw_fast + raw_adv
    base_pct = int(round(100.0 * raw_base / tot_raw))
    fast_pct = int(round(100.0 * raw_fast / tot_raw))
    adv_pct = max(1, 100 - base_pct - fast_pct)

    w_disp = win_pct_disp if win_pct_disp is not None else round(win_p * 100.0, 1)
    d_disp = draw_pct_disp if draw_pct_disp is not None else round(draw_p * 100.0, 1)
    l_disp = loss_pct_disp if loss_pct_disp is not None else round(loss_p * 100.0, 1)

    # Scenario A: Base / Most Likely Script (explicitly noting penalty-prior inclusion in lambda)
    pen_detail = f"含双方各约0.11球点球先验与门线修正后，总期望进球 {lam_for:.2f} 比 {lam_ag:.2f}"
    if win_p >= 0.50:
        base_title = f"主流走势：{venue_zh}掌控节奏，稳步兑现胜势"
        base_verdict = f"{our_team_name} 占据明显胜面（胜率 {w_disp:.1f}%，{pen_detail}），核心基准比分落在 {top3_scores}。"
    elif loss_p >= 0.42:
        base_title = f"主流走势：{venue_zh}硬仗承压，立足防反周旋"
        base_verdict = f"{opp_team_name} 整体占优（我方胜率 {w_disp:.1f}% / 负率 {l_disp:.1f}%，{pen_detail}），核心基准比分落在 {top3_scores}。"
    else:
        base_title = "主流走势：旗鼓相当拉锯战，胜负取决于门前效率与换人"
        base_verdict = f"双方实力胶着（平局 {d_disp:.1f}%，{pen_detail}），核心基准比分落在 {top3_scores}。"

    base_sub_txt = (
        f"第60至65分钟针对 {q2_str} 的换人调整，直接影响最后半小时的控盘稳健度。"
        if q2_str
        else "第60至65分钟视场上体能走势果断启用生力军，直接影响最后半小时的控盘稳健度。"
    )
    fast_sub_txt = (
        f"领先后在第60分钟果断换下高负荷主力（{q2_str}），用生力军锁死中场节奏与比分。"
        if q2_str
        else "领先后在第60分钟果断轮换体能消耗最大的中前场主力，用生力军锁死中场节奏与比分。"
    )
    adv_sub_txt = (
        f"若高负荷球员（{q2_str}）在60分钟后未能及时换下，逼抢掉速与对抗吃亏会放大被二次反击的风险。"
        if q2_str
        else "若60分钟后仍维持原阵型消耗而不及时换上边路/中场生力军，逼抢掉速会放大被对手反击偷袭的风险。"
    )

    is_underdog_or_counter = (loss_p >= 0.42) or (expected_tilt < 0.48)
    base_cue = (
        f"观赛锚点：开场25分钟观察 {our_team_name} 的低位防线紧凑度与反击出球质量（客场/承压预期前场占比 {expected_tilt:.1%}），能否扛住对手首轮施压并抓「{att_ch}」打身后。"
        if is_underdog_or_counter
        else f"观赛锚点：开场25分钟观察 {our_team_name} 能否把控盘优势（预期前场压制 {expected_tilt:.1%}）转化为实质禁区射门。"
    )
    adv_title = (
        f"逆风隐患：防线退守过深失去反击支点，或「{def_ch}」连续承压率先失守"
        if is_underdog_or_counter
        else f"逆风隐患：久攻不下脚风偏凉，或「{def_ch}」漏防遭对手偷袭"
    )
    adv_summary = (
        f"如果退守过深导致中前场脱节、反击拿不住球，或者「{def_ch}」在 {opp_team_name} 的持续强攻下率先失守，比赛将陷入被动挨打的消耗战。"
        if is_underdog_or_counter
        else f"如果围攻迟迟无法破门、门前浪费机会，或者被 {opp_team_name} 抓反击打穿「{def_ch}」率先丢球，比赛会滑入焦躁的阵地攻坚战。"
    )
    adv_phase1 = (
        f"风险触发：对手在「{def_ch}」形成持续局部人数优势并率先破门，迫使我方阵型前提暴露更大身后空当。"
        if is_underdog_or_counter
        else f"风险触发：对手抓住我方「{def_ch}」退防空当先拔头筹，随后全员退守禁区前沿压缩空间。"
    )

    scenarios = [
        {
            "code": "A_BASE",
            "title": base_title,
            "probability_band": f"基准主线 · 约 {base_pct}%",
            "probability_pct": base_pct,
            "likely_scores": top3_scores,
            "summary": f"{base_verdict} 整体比赛节奏偏向「{tempo_desc}」。",
            "phases": [
                f"前30分钟：{ctrl_desc}；看点在于 {our_team_name} 沿「{att_ch}」能否撕开防线，以及 {opp_team_name}（{opp_form}，{opp_tags}）在高压下的后场出球。",
                f"30至60分钟：中场缠斗与身体对抗升温；{sp_edge}。",
                f"60分钟后：{fat_note} {base_sub_txt}",
            ],
            "broadcast_cue": base_cue,
        },
        {
            "code": "B_FAST_START",
            "title": f"顺风剧本：抢开局打穿「{att_ch}」，早早领先掌控反击空间",
            "probability_band": f"顺风兑现 · 约 {fast_pct}%",
            "probability_pct": fast_pct,
            "likely_scores": best_win,
            "summary": f"一旦 {our_team_name} 在前30分钟抓住对手防线空当率先破门，比赛会立刻倒向我方最擅长的反击与空间收割节奏。",
            "phases": [
                f"破局触发：持续冲击「{att_ch}」制造近距离射门，或借前场高压反抢（预期压迫强度 {expected_ppda:.1f}）直接就地打反击。",
                f"中后段演变：{opp_team_name} 被迫前提阵型压上，防线身后大片空当将大幅放大我方锋线速度优势。",
                f"收官掌控：{fast_sub_txt}",
            ],
            "broadcast_cue": f"观赛锚点：如果早早1-0领先，紧盯对手{opp_wide_def_zh}前提后留下的肋部身后空间，这里最容易诞生第二粒锁定胜局的进球。",
        },
        {
            "code": "C_ADVERSE_GRIND",
            "title": adv_title,
            "probability_band": f"风险走势 · 约 {adv_pct}%",
            "probability_pct": adv_pct,
            "likely_scores": best_adv,
            "summary": adv_summary,
            "phases": [
                adv_phase1,
                f"中段隐忧：{adv_sub_txt}",
                "破局变招：需尽早派上替补边路爆点或高中锋改变进攻层次，同时多利用角球、前场任意球和远射破局。",
            ],
            "broadcast_cue": f"观赛锚点：若踢到60分钟仍未打开局面甚至落后，主帅的换人果断程度与我方「{def_ch}」的防反人数保护将决定能否全身而退。",
        },
    ]
    return scenarios


def rank_actual_scoreline(forecast: Optional[Dict[str, Any]], goals_for: int, goals_against: int) -> Dict[str, Any]:
    """Evaluate how an observed final scoreline compared against a pre-match Poisson forecast."""
    if not isinstance(forecast, dict) or not forecast.get("outcome_probs"):
        return {"available": False}

    actual_score = f"{int(goals_for)}-{int(goals_against)}"
    actual_outcome = "W" if goals_for > goals_against else ("D" if goals_for == goals_against else "L")
    op = forecast["outcome_probs"]
    predicted_fav = max(
        [("W", op["win_pct"]), ("D", op["draw_pct"]), ("L", op["loss_pct"])],
        key=lambda x: x[1],
    )[0]
    lookup = forecast.get("_all_scorelines_lookup") or {}
    sc_info = lookup.get(actual_score)
    if sc_info is None:
        # Rebuild quick lookup from top_scorelines or mark tail event
        for s in forecast.get("top_scorelines", []):
            if s.get("score") == actual_score:
                sc_info = {"rank": s.get("rank"), "prob_pct": s.get("prob_pct"), "outcome": s.get("outcome")}
                break

    actual_prob_pct = sc_info["prob_pct"] if sc_info else 0.5
    actual_rank = sc_info["rank"] if sc_info else None
    outcome_prob_pct = op["win_pct"] if actual_outcome == "W" else (op["draw_pct"] if actual_outcome == "D" else op["loss_pct"])

    if actual_rank is not None and actual_rank <= 3:
        calibration_tag = "精准命中赛前 Top-3 高概率比分"
    elif actual_rank is not None and actual_rank <= 6:
        calibration_tag = "落入赛前 Top-6 常规预期比分带"
    elif actual_outcome == predicted_fav:
        calibration_tag = "赛果方向命中，但具体比分超出常规区间"
    elif outcome_prob_pct >= 25.0:
        calibration_tag = "偏离赛前最热倾向，但属于合理次选结果"
    else:
        calibration_tag = "显著爆冷/低概率小众赛果"

    return {
        "available": True,
        "actual_score": actual_score,
        "actual_outcome": actual_outcome,
        "predicted_favorite_outcome": predicted_fav,
        "favorite_hit": actual_outcome == predicted_fav,
        "actual_outcome_pre_prob_pct": outcome_prob_pct,
        "actual_score_pre_prob_pct": actual_prob_pct,
        "actual_score_pre_rank": actual_rank,
        "calibration_tag": calibration_tag,
    }
