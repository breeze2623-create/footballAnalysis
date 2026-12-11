from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.common.math_utils import clamp as _clamp
from src.engine.ml_readiness.physiology import age_recovery_tau_days


def _map_readiness_and_quadrant(
    y_hat: float,
    freshness: float,
    trend_score: float,
    last_inj_out: bool,
    ci_half_sigma: float,
    ml_params: Optional[Dict[str, Any]] = None,
    kalman_level: float = 0.0,
    cusum_neg: float = 0.0,
    last_mins: float = 0.0,
    last_y_ath: float = 0.0,
    kalman_trend: float = 0.0,
) -> Tuple[float, float, float, str, str, str]:
    """Map ML predicted delta + freshness + trend into calibrated 0-100 readiness, CI, tier, quadrant, and minute cap."""
    mp = ml_params or {}
    w_ml = float(mp.get("readiness_ml_weight", 0.40))
    w_fr = float(mp.get("readiness_freshness_weight", 0.25))
    w_tr = max(0.05, 1.0 - w_ml - w_fr)
    w_tot = w_ml + w_fr + w_tr
    w_ml, w_fr, w_tr = w_ml / w_tot, w_fr / w_tot, w_tr / w_tot

    ml_comp = _clamp(73.0 + 28.0 * float(y_hat), 8.0, 98.0)
    readiness = w_ml * ml_comp + w_fr * freshness + w_tr * trend_score
    if last_inj_out:
        readiness = min(readiness, 46.0)
    readiness = round(_clamp(readiness, 5.0, 98.0), 1)

    ci_pts = round(w_ml * 28.0 * float(ci_half_sigma), 1)
    ci_lo = round(_clamp(readiness - ci_pts, 0.0, 100.0), 1)
    ci_hi = round(_clamp(readiness + ci_pts, 0.0, 100.0), 1)

    # MECE Quadrant partition with active-rebound guard & zero dead zone:
    # - Freshness >= 68.0 splits exhaustively into Q4 (sustained non-load decline or extreme low readiness) vs Q1
    # - Freshness < 68.0 keeps precautionary trend < 65.0 split into Q3 vs Q2
    active_rebound = (float(last_mins) >= 25.0 and float(last_y_ath) >= 0.35) or (float(kalman_trend) >= 0.05)
    is_sustained_decline = (not active_rebound) and (
        (trend_score < 60.0)
        or (trend_score < 63.0 and (float(kalman_level) <= -0.25 or float(cusum_neg) >= 0.45))
    )

    if last_inj_out:
        quad = "Q3_FATIGUE_COLLAPSE"
        cap = "上场伤退·必须先过第10项队医核查/建议轮休"
    elif freshness >= 68.0:
        if is_sustained_decline or readiness < 55.0:
            quad = "Q4_NON_LOAD_DECLINE"
            cap = "触发第10项人工核查（低负荷却机能下滑：排查轻伤/心态/战术）"
        else:
            quad = "Q1_FRESH_STRONG"
            cap = "90m OK（状态充沛）"
    elif trend_score >= 65.0:
        quad = "Q2_OVERLOAD_RISK"
        cap = "建议 60-65m 保护性换人（防过载拉伤）"
    else:
        quad = "Q3_FATIGUE_COLLAPSE"
        cap = "强烈建议轮休或替补 20-30m（高负荷+机能下滑）"

    # Canonical V5.0 risk_tier enum strictly aligned with quadrant (zero badge contradiction, 0 L2 break)
    if last_inj_out or quad == "Q3_FATIGUE_COLLAPSE" or readiness < 55.0:
        tier = "RED_HIGH_RISK"
    elif quad in ("Q2_OVERLOAD_RISK", "Q4_NON_LOAD_DECLINE"):
        tier = "AMBER_WATCH"
    else:
        tier = "GREEN_READY"

    return readiness, ci_lo, ci_hi, tier, quad, cap


def _build_top_drivers(
    feats: Dict[str, Any],
    role: str,
    age: int,
    freshness: float,
    trend_score: float,
    contribs: Dict[str, float],
) -> List[str]:
    drivers: List[Tuple[float, str]] = []
    if feats["last_match_injured_out"]:
        drivers.append((9.9, "上一场因伤被换下(injuredPlayerOut=True)"))
    elif feats["post_injury_return_flag"]:
        drivers.append((5.0, "近21天有公开伤缺复出记录"))

    if role == "GK":
        drivers.append((3.0, f"门将低代谢系数(0.25×)，14天等效负荷仅{feats['eq_mins_14d']:.0f}m"))
    else:
        if feats["atl_eq"] >= 140.0 or feats["acwr"] >= 1.25:
            drivers.append((abs(contribs.get("atl_eq_scaled", 0.0)) + 2.5, f"{role}高负荷累积(ATL={feats['atl_eq']:.0f}, ACWR={feats['acwr']:.2f})"))
        if feats["eq_mins_28d"] >= 420.0:
            drivers.append((abs(contribs.get("eq_mins_28d_scaled", 0.0)) + 1.8, f"28天慢性等效负荷偏高({feats['eq_mins_28d']:.0f}m)"))
        if feats["short_rest_penalty"] > 0.15 and feats["rest_hours"] is not None:
            drivers.append((abs(contribs.get("short_rest_penalty", 0.0)) + 2.0, f"短休整间隔({feats['rest_hours']:.0f}h)"))
        if age >= 30 and feats["atl_eq"] >= 90.0:
            drivers.append((abs(contribs.get("age_x_atl", 0.0)) + 1.5, f"{age}岁恢复半衰期较长(τ={age_recovery_tau_days(age):.1f}天)"))
        if feats["kalman_level"] <= -0.18:
            drivers.append((abs(feats["kalman_level"]) * 3.0 + 2.3, f"Kalman个体运动水平低于基线({feats['kalman_level']:+.2f}σ)"))
        if feats["duel_ewma_z"] <= -0.18:
            drivers.append((abs(feats["duel_ewma_z"]) + 2.2, f"近期地面对抗/过人成功率下滑(Z={feats['duel_ewma_z']:+.2f})"))
        elif feats["duel_ewma_z"] >= 0.30:
            drivers.append((abs(feats["duel_ewma_z"]) + 0.8, f"近期对抗成功率高于个人基线(Z={feats['duel_ewma_z']:+.2f})"))
        if feats["workrate_ewma_z"] <= -0.18:
            drivers.append((abs(feats["workrate_ewma_z"]) + 2.0, f"跑动覆盖代理(回收/触球/反抢)下滑(Z={feats['workrate_ewma_z']:+.2f})"))
        elif feats["workrate_ewma_z"] >= 0.30:
            drivers.append((abs(feats["workrate_ewma_z"]) + 0.7, f"跑动覆盖活跃度充沛(Z={feats['workrate_ewma_z']:+.2f})"))
        if feats["motor_decay_ewma_z"] >= 0.25:
            drivers.append((abs(feats["motor_decay_ewma_z"]) + 1.6, f"1v1被过/被断/犯规上升(Z={feats['motor_decay_ewma_z']:+.2f})"))
        if feats["cusum_neg"] >= 0.65:
            drivers.append((feats["cusum_neg"] + 1.9, f"连续多场运动机能负向累积警报(CUSUM={feats['cusum_neg']:.2f})"))
        if feats["kalman_trend"] <= -0.08:
            drivers.append((abs(feats["kalman_trend"]) * 5.0 + 1.5, f"Kalman运动状态呈下降斜率({feats['kalman_trend']:+.2f}/场)"))

    if not drivers:
        if trend_score < 60.0 or (trend_score < 63.0 and (feats["kalman_level"] <= -0.25 or feats["cusum_neg"] >= 0.45)):
            drivers.append((
                2.0,
                f"综合运动机能低于个人基线(趋势{trend_score:.0f}；Kalman={feats['kalman_level']:+.2f}σ, 对抗Z={feats['duel_ewma_z']:+.2f}, 跑动Z={feats['workrate_ewma_z']:+.2f})",
            ))
        else:
            drivers.append((1.0, f"生理负荷平稳(充沛度{freshness:.0f})且运动机能接近基线(趋势{trend_score:.0f})"))

    drivers.sort(key=lambda x: -x[0])
    return [d[1] for d in drivers[:3]]


def summarize_squad_readiness_for_match(
    ml_result: Dict[str, Any],
    ml_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Standard Engine 2.5 -> Application Layer Bridge Contract.
    Aggregates individual ML readiness into:
      1) Line-level readiness (GK / DEF / MID / FWD) weighted by recent playing relevance.
      2) Strictly orthogonal, bounded individual athletic readiness deltas (no double-counting V2.1 schedule rest/travel).
      3) Strict GK exemption: goalkeeper workload NEVER penalizes outfield attack or pressing (PPDA).
      4) Deterministic rotation & 60m protection action plan + 10th manual veto gate watchlist.
    """
    if not isinstance(ml_result, dict) or not ml_result.get("available") or not ml_result.get("players"):
        return {
            "available": False,
            "reason": "Engine 2.5 不可用或无球员就绪度数据",
        }

    all_players: List[Dict[str, Any]] = list(ml_result["players"])
    players: List[Dict[str, Any]] = [
        p for p in all_players
        if p.get("is_available_for_selection", True) and p.get("risk_tier") != "UNAVAILABLE_OUT"
    ]
    unavailable_out: List[Dict[str, Any]] = list(ml_result.get("unavailable_ledger") or [])
    if not unavailable_out:
        unavailable_out = [
            {
                "player_id": p.get("player_id"),
                "player_name": p["player_name"],
                "position_line": p.get("position_line", ""),
                "tactical_role": p.get("tactical_role", ""),
                "status": p.get("availability_status", "UNAVAILABLE_OUT"),
                "expected_return": p.get("expected_return", ""),
                "reason_detail": p.get("unavailable_reason", ""),
                "sources": p.get("availability_sources", []),
            }
            for p in all_players
            if not p.get("is_available_for_selection", True) or p.get("risk_tier") == "UNAVAILABLE_OUT"
        ]

    def _player_weight(p: Dict[str, Any]) -> float:
        eq28 = float(p.get("eq_mins_28d") or 0.0)
        raw14 = float(p.get("raw_mins_14d") or 0.0)
        n_m = float(p.get("sample_matches") or 0.0)
        if p.get("tactical_role") == "GK":
            w = max(raw14 * 1.2, eq28 * 2.5, n_m * 18.0)
        else:
            w = max(eq28, raw14 * 1.5, n_m * 16.0)
        if raw14 < 15.0 and eq28 < 45.0 and n_m <= 2.0:
            w *= 0.25
        return max(w, 1.0)

    def _pool_stats(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not pool:
            return {
                "count": 0,
                "weighted_readiness": 75.0,
                "weighted_freshness": 80.0,
                "weighted_trend": 72.0,
                "red_weight_share": 0.0,
                "q4_weight_share": 0.0,
                "overload_excess": 0.0,
                "flagged_players": [],
            }
        ws = [_player_weight(p) for p in pool]
        w_sum = max(sum(ws), 1e-6)
        w_rd = sum(w * float(p.get("readiness_score", 75.0)) for w, p in zip(ws, pool)) / w_sum
        w_fr = sum(w * float(p.get("physiological_freshness", 80.0)) for w, p in zip(ws, pool)) / w_sum
        w_tr = sum(w * float(p.get("athletic_trend_score", 72.0)) for w, p in zip(ws, pool)) / w_sum

        red_share = sum(
            w for w, p in zip(ws, pool)
            if p.get("risk_tier") == "RED_HIGH_RISK" or bool(p.get("last_match_injured_out"))
        ) / w_sum
        q4_share = sum(
            w for w, p in zip(ws, pool)
            if p.get("quadrant") == "Q4_NON_LOAD_DECLINE"
        ) / w_sum

        ov_sum = 0.0
        for w, p in zip(ws, pool):
            if p.get("tactical_role") == "GK":
                continue
            atl = float(p.get("atl_eq") or 0.0)
            eq28 = float(p.get("eq_mins_28d") or 0.0)
            age_ex = max(0.0, (float(p.get("age") or 26) - 26.0) / 10.0)
            ov_p = (
                max(0.0, (atl - 95.0) / 140.0) * (1.0 + 0.8 * age_ex)
                + max(0.0, (eq28 - 380.0) / 500.0) * 0.40
            )
            ov_sum += w * ov_p
        ov_avg = ov_sum / w_sum

        flagged = [
            f"{p['player_name']}({p['readiness_score']:.1f})"
            for p in pool
            if p.get("risk_tier") != "GREEN_READY" or p.get("quadrant") != "Q1_FRESH_STRONG"
        ][:4]
        return {
            "count": len(pool),
            "weighted_readiness": round(w_rd, 1),
            "weighted_freshness": round(w_fr, 1),
            "weighted_trend": round(w_tr, 1),
            "red_weight_share": round(red_share, 4),
            "q4_weight_share": round(q4_share, 4),
            "overload_excess": round(ov_avg, 4),
            "flagged_players": flagged,
        }

    line_pools: Dict[str, List[Dict[str, Any]]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in players:
        if p.get("tactical_role") == "GK" or str(p.get("position_line", "")).upper() == "GK":
            line_pools["GK"].append(p)
        else:
            ln = str(p.get("position_line", "MID")).upper()
            if ln not in ("DEF", "MID", "FWD"):
                ln = "MID"
            line_pools[ln].append(p)

    line_readiness = {ln: _pool_stats(line_pools[ln]) for ln in ("GK", "DEF", "MID", "FWD")}
    outfield_all = line_pools["DEF"] + line_pools["MID"] + line_pools["FWD"]
    outfield_stats = _pool_stats(outfield_all)

    attack_pool = line_pools["MID"] + line_pools["FWD"]
    defense_pool = line_pools["DEF"] + line_pools["MID"]
    press_pool = [
        p for p in outfield_all
        if p.get("position_line") in ("MID", "FWD") or p.get("tactical_role") in ("WB_FB", "CM_DM", "AM_W")
    ] or outfield_all

    att_st = _pool_stats(attack_pool or outfield_all)
    def_st = _pool_stats(defense_pool or outfield_all)
    prs_st = _pool_stats(press_pool)
    gk_st = line_readiness["GK"]

    mp = ml_params or {}
    trend_div = max(float(mp.get("bridge_trend_divisor", 300.0)), 50.0)
    red_coef = float(mp.get("bridge_red_coef", -0.18))
    ov_coef = float(mp.get("bridge_overload_coef", -0.025))

    def _orthogonal_delta(st: Dict[str, Any], lo: float, hi: float) -> float:
        trend_term = _clamp((st["weighted_trend"] - 72.0) / trend_div, -0.05, 0.025)
        red_term = _clamp(red_coef * st["red_weight_share"], -0.06, 0.0)
        overload_term = _clamp(ov_coef * st["overload_excess"], -0.03, 0.0)
        return round(_clamp(trend_term + red_term + overload_term, lo, hi), 4)

    ml_attack_delta = _orthogonal_delta(att_st, -0.08, 0.03)
    ml_defense_delta = _orthogonal_delta(def_st, -0.08, 0.03)
    ml_press_delta = _orthogonal_delta(prs_st, -0.10, 0.04)

    gk_players = line_pools["GK"]
    gk_injured = any(bool(p.get("last_match_injured_out")) for p in gk_players)
    if gk_injured:
        ml_gk_delta = -0.10
    elif gk_st["count"] > 0 and gk_st["weighted_trend"] < 65.0:
        ml_gk_delta = round(_clamp((gk_st["weighted_trend"] - 65.0) / 250.0, -0.06, 0.0), 4)
    else:
        ml_gk_delta = 0.0

    rest_red = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "quadrant": p["quadrant"],
            "reason": p["top_drivers"][0] if p.get("top_drivers") else p["recommended_minutes_cap"],
            "action": p["recommended_minutes_cap"],
        }
        for p in players
        if p.get("risk_tier") == "RED_HIGH_RISK" or p.get("quadrant") == "Q3_FATIGUE_COLLAPSE"
    ]
    cap_60m_q2 = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "expected_physical_score": p.get("expected_physical_score", p["readiness_score"]),
            "freshness": p["physiological_freshness"],
            "atl_eq": p["atl_eq"],
            "action": p["recommended_minutes_cap"],
            "rl_action": p.get("rl_recommended_action_base", ""),
        }
        for p in players
        if (
            p.get("quadrant") == "Q2_OVERLOAD_RISK"
            or (
                p.get("rl_recommended_action_base") == "A2_STARTER_TACTICAL_CAP"
                and p.get("tactical_role") != "GK"
                and p.get("risk_tier") not in ("UNAVAILABLE_OUT", "RED_HIGH_RISK")
                and p.get("quadrant") not in ("Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")
            )
        )
    ]
    gate10_q4 = [
        {
            "player_name": p["player_name"],
            "role": p["tactical_role"],
            "readiness": p["readiness_score"],
            "expected_physical_score": p.get("expected_physical_score", p["readiness_score"]),
            "trend_score": p["athletic_trend_score"],
            "reason": p["top_drivers"][0] if p.get("top_drivers") else "Q4_NON_LOAD_DECLINE",
        }
        for p in players
        if p.get("quadrant") == "Q4_NON_LOAD_DECLINE"
    ]
    gk_exempt = [
        {
            "player_name": p["player_name"],
            "raw_mins_14d": p["raw_mins_14d"],
            "eq_mins_14d": p["eq_mins_14d"],
            "freshness": p["physiological_freshness"],
            "readiness": p["readiness_score"],
        }
        for p in gk_players
        if p.get("risk_tier") == "GREEN_READY" and int(p.get("raw_mins_14d") or 0) >= 90
    ]

    ml_reasons: List[str] = []
    if unavailable_out:
        un_names = "/".join(x["player_name"] for x in unavailable_out[:4])
        un_suffix = "等" if len(unavailable_out) > 4 else ""
        ml_reasons.append(f"官方伤停/缺阵池({len(unavailable_out)}人已剥离健康均值: {un_names}{un_suffix})")
    if rest_red:
        names = "/".join(f"{x['player_name']}({x['readiness']:.1f})" for x in rest_red[:3])
        ml_reasons.append(f"引擎2.5健康池红危({names})")
    if cap_60m_q2:
        names = "/".join(f"{x['player_name']}(充沛{x['freshness']:.0f})" for x in cap_60m_q2[:3])
        ml_reasons.append(f"引擎2.5 60m保护预警({names})")
    if gate10_q4:
        names = "/".join(f"{x['player_name']}(趋势{x['trend_score']:.0f})" for x in gate10_q4[:3])
        ml_reasons.append(f"引擎2.5 Q4非赛程滑坡({names})")
    if not ml_reasons:
        if outfield_stats["weighted_trend"] >= 75.0:
            ml_reasons.append(f"引擎2.5外场可用核心机能充沛(趋势{outfield_stats['weighted_trend']:.1f})")
        else:
            ml_reasons.append(f"引擎2.5外场可用核心状态平稳(就绪{outfield_stats['weighted_readiness']:.1f})")
    if gk_exempt:
        g0 = gk_exempt[0]
        ml_reasons.append(f"门将低代谢豁免({g0['player_name']} 14d={g0['raw_mins_14d']}m→等效{g0['eq_mins_14d']:.0f}m，不拖累外场)")

    return {
        "available": True,
        "core_outfield_readiness": outfield_stats["weighted_readiness"],
        "core_outfield_freshness": outfield_stats["weighted_freshness"],
        "core_outfield_trend": outfield_stats["weighted_trend"],
        "gk_readiness": gk_st["weighted_readiness"],
        "available_outfield_count": len(outfield_all),
        "unavailable_count": len(unavailable_out),
        "line_readiness": line_readiness,
        "orthogonal_deltas": {
            "ml_attack_delta": ml_attack_delta,
            "ml_defense_delta": ml_defense_delta,
            "ml_press_delta": ml_press_delta,
            "ml_gk_delta": ml_gk_delta,
            "ml_net_delta": round(0.5 * (ml_attack_delta + ml_defense_delta), 4),
        },
        "ml_reasons": ml_reasons,
        "rotation_plan": {
            "unavailable_injured_or_suspended": unavailable_out,
            "rest_or_medical_red": rest_red,
            "sub_cap_60m_q2": cap_60m_q2,
            "manual_gate_10_q4": gate10_q4,
            "gk_low_drain_exempt": gk_exempt,
        },
        "manual_gate_10_triggers": [p["player_name"] for p in all_players if p.get("triggers_manual_gate_10")],
    }
