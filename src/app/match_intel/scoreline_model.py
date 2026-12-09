from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from src.common.math_utils import clamp


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float = -0.06) -> float:
    """Mild Dixon-Coles low-score dependence correction for 0-0, 1-0, 0-1, 1-1."""
    if x == 0 and y == 0:
        return max(0.05, 1.0 - lam_x * lam_y * rho)
    if x == 0 and y == 1:
        return max(0.05, 1.0 + lam_x * rho)
    if x == 1 and y == 0:
        return max(0.05, 1.0 + lam_y * rho)
    if x == 1 and y == 1:
        return max(0.05, 1.0 - rho)
    return 1.0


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
) -> Dict[str, Any]:
    """
    Deterministic bivariate Poisson (+ mild Dixon-Coles low-score correction) scoreline &
    match-script forecasting engine derived strictly from deterministic Engine 1/2/2.5 expectations.
    """
    lam_for = clamp(
        float(expected_npxg_for) + float(penalty_rate_for) + 0.35 * float(expected_finishing_edge),
        0.20,
        4.50,
    )
    lam_ag = clamp(
        float(expected_npxg_against) + float(penalty_rate_against) - 0.35 * float(expected_gk_prevented),
        0.20,
        4.50,
    )

    grid: List[List[float]] = []
    total_p = 0.0
    for i in range(max_goals + 1):
        row_p: List[float] = []
        pi = _poisson_pmf(i, lam_for)
        for j in range(max_goals + 1):
            p = pi * _poisson_pmf(j, lam_ag) * _dixon_coles_tau(i, j, lam_for, lam_ag)
            row_p.append(p)
            total_p += p
        grid.append(row_p)

    # Normalize so total probability strictly equals 1.0
    norm = max(total_p, 1e-12)
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            grid[i][j] /= norm

    win_p = 0.0
    draw_p = 0.0
    loss_p = 0.0
    over25_p = 0.0
    btts_p = 0.0
    cs_for_p = 0.0
    cs_ag_p = 0.0
    all_scores: List[Dict[str, Any]] = []

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = grid[i][j]
            if i > j:
                win_p += p
                out = "W"
            elif i == j:
                draw_p += p
                out = "D"
            else:
                loss_p += p
                out = "L"
            if (i + j) >= 3:
                over25_p += p
            if i >= 1 and j >= 1:
                btts_p += p
            if j == 0:
                cs_for_p += p
            if i == 0:
                cs_ag_p += p
            all_scores.append({
                "score": f"{i}-{j}",
                "goals_for": i,
                "goals_against": j,
                "prob": round(p, 4),
                "prob_pct": round(p * 100.0, 1),
                "outcome": out,
            })

    all_scores.sort(key=lambda x: (-x["prob"], abs(x["goals_for"] - x["goals_against"]), x["goals_for"] + x["goals_against"]))
    for rank_idx, sc in enumerate(all_scores, 1):
        sc["rank"] = rank_idx
    top_scorelines = all_scores[:6]

    # 5x5 matrix (0..4+, aggregating >=4 into bucket 4) for heatmap chart
    matrix_5x5: List[List[float]] = [[0.0 for _ in range(5)] for _ in range(5)]
    for i in range(max_goals + 1):
        bi = min(i, 4)
        for j in range(max_goals + 1):
            bj = min(j, 4)
            matrix_5x5[bi][bj] += grid[i][j]
    matrix_5x5 = [[round(v, 4) for v in row] for row in matrix_5x5]

    # Ensure rounded W/D/L display percentages sum cleanly to 100.0
    w_pct = round(win_p * 100.0, 1)
    d_pct = round(draw_p * 100.0, 1)
    l_pct = round(100.0 - w_pct - d_pct, 1)

    scenarios = _build_scenario_playbooks(
        our_team_name=our_team_name,
        opp_team_name=opp_team_name,
        is_home=is_home,
        lam_for=lam_for,
        lam_ag=lam_ag,
        win_p=win_p,
        draw_p=draw_p,
        loss_p=loss_p,
        over25_p=over25_p,
        expected_tilt=expected_tilt,
        expected_ppda=expected_ppda,
        expected_set_play_diff=expected_set_play_diff,
        top_scorelines=top_scorelines,
        fatigue=fatigue,
        pre_readiness_ctx=pre_readiness_ctx,
        opp_profile=opp_profile,
        strongest_channel_zh=strongest_channel_zh,
        weakest_channel_zh=weakest_channel_zh,
    )

    return {
        "model": "Deterministic Bivariate Poisson + Dixon-Coles (rho=-0.06)",
        "lambda_goals_for": round(lam_for, 3),
        "lambda_goals_against": round(lam_ag, 3),
        "expected_total_goals": round(lam_for + lam_ag, 2),
        "outcome_probs": {
            "win": round(win_p, 4),
            "draw": round(draw_p, 4),
            "loss": round(loss_p, 4),
            "win_pct": w_pct,
            "draw_pct": d_pct,
            "loss_pct": l_pct,
        },
        "markets": {
            "over_2_5_pct": round(over25_p * 100.0, 1),
            "under_2_5_pct": round((1.0 - over25_p) * 100.0, 1),
            "btts_pct": round(btts_p * 100.0, 1),
            "clean_sheet_for_pct": round(cs_for_p * 100.0, 1),
            "clean_sheet_against_pct": round(cs_ag_p * 100.0, 1),
        },
        "top_scorelines": top_scorelines,
        "matrix_5x5": matrix_5x5,
        "matrix_labels": ["0", "1", "2", "3", "4+"],
        "scenarios": scenarios,
        "_all_scorelines_lookup": {s["score"]: {"rank": s["rank"], "prob_pct": s["prob_pct"], "outcome": s["outcome"]} for s in all_scores},
    }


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
) -> List[Dict[str, Any]]:
    venue_zh = "主场" if is_home else "客场"
    att_ch = strongest_channel_zh or "优势进攻通道"
    def_ch = weakest_channel_zh or "防线薄弱侧"
    rot = (pre_readiness_ctx or {}).get("rotation_plan", {}) if isinstance(pre_readiness_ctx, dict) else {}
    q2_names = [x["player_name"] for x in rot.get("sub_cap_60m_q2", [])][:3]
    q2_str = "、".join(q2_names) if q2_names else "核心高负荷外场"
    opp_form = (opp_profile or {}).get("primary_formation") or "既定阵型"
    opp_tags = "、".join(((opp_profile or {}).get("style_tags") or [])[:2]) or "常规攻防节奏"

    top3_scores = " / ".join(f"{s['score']}({s['prob_pct']:.1f}%)" for s in top_scorelines[:3])
    win_scores = [s for s in top_scorelines if s["outcome"] == "W"]
    adv_scores = [s for s in top_scorelines if s["outcome"] in ("D", "L")]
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

    base_prob = round(max(win_p, draw_p, loss_p) * 100.0 + min(draw_p, 0.22) * 50.0, 1)
    base_prob = clamp(base_prob, 42.0, 62.0)

    # Scenario A: Base / Most Likely Script
    if win_p >= 0.50:
        base_title = f"主流走势：{venue_zh}掌控节奏，稳步兑现胜势"
        base_verdict = f"{our_team_name} 占据明显胜面（胜率 {win_p*100:.1f}%），最常见比分落在 {top3_scores}。"
    elif loss_p >= 0.42:
        base_title = f"主流走势：{venue_zh}硬仗承压，立足防反周旋"
        base_verdict = f"{opp_team_name} 整体占优（我方胜率 {win_p*100:.1f}% / 负率 {loss_p*100:.1f}%），高频比分集中在 {top3_scores}。"
    else:
        base_title = "主流走势：旗鼓相当拉锯战，胜负取决于门前效率与换人"
        base_verdict = f"双方预期进球接近（{lam_for:.2f} 比 {lam_ag:.2f}，平局 {draw_p*100:.1f}%），焦点比分集中在 {top3_scores}。"

    scenarios = [
        {
            "code": "A_BASE",
            "title": base_title,
            "probability_band": f"基准主线 · 约 {base_prob:.0f}%",
            "likely_scores": top3_scores,
            "summary": f"{base_verdict} 整体比赛节奏偏向「{tempo_desc}」。",
            "phases": [
                f"前30分钟：{ctrl_desc}；看点在于 {our_team_name} 沿「{att_ch}」能否撕开防线，以及 {opp_team_name}（{opp_form}，{opp_tags}）在高压下的后场出球。",
                f"30至60分钟：中场缠斗与身体对抗升温；{sp_edge}。",
                f"60分钟后：{fat_note} 第60至65分钟针对 {q2_str} 的换人调整，直接影响最后半小时的控盘稳健度。",
            ],
            "broadcast_cue": f"观赛锚点：开场25分钟观察 {our_team_name} 能否把控盘优势（预期前场压制 {expected_tilt:.1%}）转化为实质禁区射门。",
        },
        {
            "code": "B_FAST_START",
            "title": f"顺风剧本：抢开局打穿「{att_ch}」，早早领先掌控反击空间",
            "probability_band": f"顺风兑现 · 约 {round(win_p * 100 * 0.65, 0):.0f}%",
            "likely_scores": best_win,
            "summary": f"一旦 {our_team_name} 在前30分钟抓住对手防线空当率先破门，比赛会立刻倒向我方最擅长的反击与空间收割节奏。",
            "phases": [
                f"破局触发：持续冲击「{att_ch}」制造近距离射门，或借前场高压反抢（预期压迫强度 {expected_ppda:.1f}）直接就地打反击。",
                f"中后段演变：{opp_team_name} 被迫前提阵型压上，防线身后大片空当将大幅放大我方锋线速度优势。",
                f"收官掌控：领先后在第60分钟果断换下高负荷主力（{q2_str}），用生力军锁死中场节奏与比分。",
            ],
            "broadcast_cue": "观赛锚点：如果早早1-0领先，紧盯对手边翼卫前提后留下的肋部身后空间，这里最容易诞生第二粒锁定胜局的进球。",
        },
        {
            "code": "C_ADVERSE_GRIND",
            "title": f"逆风隐患：久攻不下脚风偏凉，或「{def_ch}」漏防遭对手偷袭",
            "probability_band": f"风险走势 · 约 {round((draw_p * 0.45 + loss_p) * 100, 0):.0f}%",
            "likely_scores": best_adv,
            "summary": f"如果围攻迟迟无法破门、门前浪费机会，或者被 {opp_team_name} 抓反击打穿「{def_ch}」率先丢球，比赛会滑入焦躁的阵地攻坚战。",
            "phases": [
                f"风险触发：对手抓住我方「{def_ch}」退防空当先拔头筹，随后全员退守禁区前沿压缩空间。",
                f"中段隐忧：若高负荷球员（{q2_str}）在60分钟后未能及时换下，逼抢掉速与对抗吃亏会放大被二次反击的风险。",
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
