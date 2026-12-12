"""Post-Match 6-Dimension Closed-Loop Prediction Scorecard (human-readable & zero-leakage).

Audits pre-match broadcast desk predictions (frozen snapshot ledger or strictly causal
reconstruction) item-by-item against actual full-time facts, explaining WHY each call
landed or missed in natural football language (zero AI buzzwords, zero Gate-20 jargon).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.app.match_intel.pattern_viewmodel import CHANNEL_ZH_MAP
from src.contracts.briefing_protocol import (
    BRIEFING_PROTOCOL_VERSION,
    ErrorCauseCode,
    ScorecardDimensionResult,
    VerdictStatus,
)

_STATUS_ZH = {
    VerdictStatus.HIT.value: "命中",
    VerdictStatus.PARTIAL.value: "部分命中",
    VerdictStatus.MISS.value: "偏离",
    VerdictStatus.UNAVAILABLE.value: "缺数据",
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


def _norm_name(name: str) -> str:
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


def _reconstruct_causal_ledger_from_review(review: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a strictly causal pre-match ledger fallback when no pre-kickoff snapshot exists."""
    mi = review.get("match_info") or {}
    pre_exp = review.get("pre_match_expected") or {}
    hl = pre_exp.get("headline") or {}
    rm = pre_exp.get("raw_metrics") or {}
    pvp = review.get("pre_vs_post_diff") or {}
    probs = pvp.get("pre_match_outcome_probs") or {}
    e3 = review.get("engine3_tactical") or {}
    our_env = (e3.get("environment") or {}).get("our_environment") or {}
    our_ln = e3.get("projected_lineup") or {}
    opp_ln = e3.get("opp_projected_lineup") or {}
    tact_f = e3.get("tactical_field") or {}
    tp_vm = review.get("tactical_patterns_view") or {}

    proj_xi = list(our_ln.get("projected_xi") or [])
    full_xi = list(our_ln.get("available_full_strength_xi") or [])

    exp_f = _clean_zero(_sf(hl.get("expected_npxg_for"), 1.3), 2)
    exp_a = _clean_zero(_sf(hl.get("expected_npxg_against"), 1.0), 2)
    tilt_pct = _clean_zero(_sf(rm.get("half_pitch_tilt"), 0.52) * 100.0, 1)
    top_ch = str(((tp_vm.get("spatial_grid") or {}).get("totals") or {}).get("top_attack_channel") or "Center")

    w_p = _sf(probs.get("win"), 0.34)
    d_p = _sf(probs.get("draw"), 0.33)
    l_p = _sf(probs.get("loss"), 0.33)
    fav = "W" if (w_p >= d_p and w_p >= l_p) else ("D" if d_p >= l_p else "L")

    wl = [
        {"metric_id": "team_npxg_for", "scope": "TEAM", "target_name": "球队进攻", "metric_key": "npxg_for", "comparator": "GE", "threshold_low": _clean_zero(max(0.85, exp_f * 0.88), 2), "threshold_high": None, "unit": "球"},
        {"metric_id": "team_npxg_against", "scope": "TEAM", "target_name": "球队防线", "metric_key": "npxg_against", "comparator": "LE", "threshold_low": None, "threshold_high": _clean_zero(max(0.65, exp_a * 1.08), 2), "unit": "球"},
        {"metric_id": "team_half_pitch_tilt", "scope": "TEAM", "target_name": "前场压制", "metric_key": "half_pitch_tilt_pct", "comparator": "GE", "threshold_low": _clean_zero(max(42.0, tilt_pct - 6.0), 1), "threshold_high": None, "unit": "%"},
        {"metric_id": "team_primary_channel_xg", "scope": "TEAM", "target_name": f"主攻走廊·{CHANNEL_ZH_MAP.get(top_ch, top_ch)}", "metric_key": f"channel_npxg_for:{top_ch}", "comparator": "GE", "threshold_low": _clean_zero(max(0.30, exp_f * 0.28), 2), "threshold_high": None, "unit": "球"},
    ]

    return {
        "protocol_version": BRIEFING_PROTOCOL_VERSION,
        "match_id": mi.get("match_id"),
        "opponent_id": mi.get("opponent_id"),
        "opponent_name": str(mi.get("opponent") or ""),
        "competition": str(mi.get("competition") or ""),
        "kickoff_utc": mi.get("kickoff_utc"),
        "is_home": bool(mi.get("is_home", True)),
        "rotation_propensity": _sf(our_env.get("rotation_propensity"), 0.0),
        "strategic_posture": str(our_env.get("strategic_posture") or "FULL_STRENGTH"),
        "our_formation": str(our_ln.get("formation") or (e3.get("our_coach_profile") or {}).get("primary_formation") or "—"),
        "opp_formation": str(opp_ln.get("formation") or (e3.get("opp_coach_profile") or {}).get("primary_formation") or "—"),
        "clash_code": str(tact_f.get("clash_code") or "BALANCED_TACTICAL_CLASH"),
        "projected_xi_ids": [int(r["player_id"]) for r in proj_xi if r.get("player_id") is not None],
        "projected_xi_names": [str(r.get("player_name") or "") for r in proj_xi if r.get("player_name")],
        "full_strength_xi_ids": [int(r["player_id"]) for r in full_xi if r.get("player_id") is not None],
        "full_strength_xi_names": [str(r.get("player_name") or "") for r in full_xi if r.get("player_name")],
        "expected_npxg_for": exp_f,
        "expected_npxg_against": exp_a,
        "win_prob": w_p,
        "draw_prob": d_p,
        "loss_prob": l_p,
        "favorite_outcome": fav,
        "watchlist": wl,
        "verified_intel": [],
    }


def _evaluate_watchlist(
    watchlist: Sequence[Mapping[str, Any]],
    review: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Audit each pre-match Watchlist target against actual full-time facts."""
    act_raw = (review.get("match_actual") or {}).get("raw_metrics") or {}
    bm = (review.get("tactical_review") or {}).get("both_teams_mirror") or {}
    act_npxg_f = _sf(bm.get("our_npxg"), _sf(act_raw.get("open_play_xg_for")))
    act_npxg_a = _sf(act_raw.get("npxg_against"), _sf(bm.get("opp_npxg")))
    act_tilt_pct = _clean_zero(_sf(act_raw.get("half_pitch_tilt"), 0.5) * 100.0, 1)
    act_gk_prev = _clean_zero(_sf(act_raw.get("gk_goals_prevented")), 2)

    # Channel actual map from spatial_grid_5x4_actual
    e3_tp = (review.get("engine3_tactical") or {}).get("tactical_patterns") or {}
    sp_act = e3_tp.get("spatial_grid_5x4_actual") or {}
    ch_actual_xg: Dict[str, float] = {}
    if sp_act.get("grid"):
        for ch_k in (sp_act.get("channels") or ()):
            ch_actual_xg[ch_k] = round(
                sum(_sf(((sp_act["grid"].get(zn) or {}).get(ch_k) or {}).get("xg_for")) for zn in (sp_act.get("zones") or ())),
                2,
            )

    all_p = list((review.get("player_evaluation") or {}).get("all_players") or [])
    p_by_id = {int(p["player_id"]): p for p in all_p if p.get("player_id") is not None}
    p_by_norm = {_norm_name(str(p.get("player_name") or "")): p for p in all_p}

    rows: List[Dict[str, Any]] = []
    hits = 0
    evaluated = 0

    for item in watchlist:
        mkey = str(item.get("metric_key") or "")
        comp = str(item.get("comparator") or "GE")
        lo = item.get("threshold_low")
        hi = item.get("threshold_high")
        unit = str(item.get("unit") or "")
        target_nm = str(item.get("target_name") or "")
        scope_zh = "球队" if str(item.get("scope") or "TEAM") == "TEAM" else "球员"

        thr_str = f"≥ {lo}{unit}" if (comp == "GE" and lo is not None) else (f"≤ {hi}{unit}" if (comp == "LE" and hi is not None) else "—")
        actual_val: Optional[float] = None
        actual_str = "未出场/无数据"
        label_zh = target_nm

        if mkey == "npxg_for":
            label_zh = "全场非点球机会"
            actual_val = _clean_zero(act_npxg_f, 2)
            actual_str = f"{actual_val:.2f} 球"
        elif mkey == "npxg_against":
            label_zh = "防守端送出机会"
            actual_val = _clean_zero(act_npxg_a, 2)
            actual_str = f"{actual_val:.2f} 球"
        elif mkey == "half_pitch_tilt_pct":
            label_zh = "前场压制占比"
            actual_val = act_tilt_pct
            actual_str = f"{actual_val:.1f}%"
        elif mkey.startswith("channel_npxg_for:"):
            ch_k = mkey.split(":", 1)[1]
            label_zh = f"主攻走廊「{CHANNEL_ZH_MAP.get(ch_k, ch_k)}」机会"
            if ch_k in ch_actual_xg:
                actual_val = _clean_zero(ch_actual_xg[ch_k], 2)
                actual_str = f"{actual_val:.2f} 球"
        elif mkey in ("player_xg_plus_xa", "player_rating", "gk_goals_prevented"):
            pid = item.get("player_id")
            p_row = p_by_id.get(int(pid)) if pid is not None else None
            if p_row is None:
                p_row = p_by_norm.get(_norm_name(target_nm))
            if mkey == "gk_goals_prevented":
                label_zh = f"{target_nm}·门线扑救"
                if p_row is not None and _sf(p_row.get("minutes_played")) > 0:
                    actual_val = act_gk_prev
                    actual_str = f"{_fmt_signed(actual_val, 2)} 球"
            elif p_row is not None and _sf(p_row.get("minutes_played")) > 0:
                mins_p = int(_sf(p_row.get("minutes_played")))
                if mkey == "player_xg_plus_xa":
                    label_zh = f"{target_nm}·制造机会"
                    actual_val = _clean_zero(_sf(p_row.get("actual_xg")) + _sf(p_row.get("actual_xa")), 2)
                    actual_str = f"{actual_val:.2f} 球（出场{mins_p}'）"
                else:
                    label_zh = f"{target_nm}·赛后评分"
                    actual_val = _clean_zero(_sf(p_row.get("actual_rating")), 2)
                    actual_str = f"{actual_val:.2f} 分（出场{mins_p}'）"
            else:
                label_zh = f"{target_nm}·赛前盯防点"
                actual_str = "本场未出场（轮换/未派上）"

        if actual_val is None:
            status = VerdictStatus.UNAVAILABLE.value
        else:
            evaluated += 1
            passed = (actual_val >= float(lo)) if (comp == "GE" and lo is not None) else (
                (actual_val <= float(hi)) if (comp == "LE" and hi is not None) else True
            )
            status = VerdictStatus.HIT.value if passed else VerdictStatus.MISS.value
            if passed:
                hits += 1

        rows.append(
            {
                "metric_id": str(item.get("metric_id") or ""),
                "scope_zh": scope_zh,
                "label_zh": label_zh,
                "threshold_str": thr_str,
                "actual_str": actual_str,
                "status": status,
                "status_zh": "✅ 达标" if status == VerdictStatus.HIT.value else ("❌ 未达标" if status == VerdictStatus.MISS.value else "— 未出场"),
            }
        )
    return rows, hits, evaluated


def build_post_match_prediction_scorecard(
    *,
    review: Mapping[str, Any],
    saved_snapshot: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit the 6 pre-match broadcast desk prediction pillars against actual full-time results."""
    snap_ledger = (saved_snapshot or {}).get("prediction_ledger")
    if isinstance(snap_ledger, Mapping) and snap_ledger:
        ledger = dict(snap_ledger)
        source_code = "FROZEN_SNAPSHOT_LEDGER"
        source_zh = "直接对照开球前冻结的赛前解说台"
    else:
        ledger = _reconstruct_causal_ledger_from_review(review)
        source_code = "CAUSAL_RECONSTRUCTED_LEDGER"
        source_zh = "按开球前历史状态零泄露还原对照"

    mi = review.get("match_info") or {}
    bm = (review.get("tactical_review") or {}).get("both_teams_mirror") or {}
    act_raw = (review.get("match_actual") or {}).get("raw_metrics") or {}
    all_p = list((review.get("player_evaluation") or {}).get("all_players") or [])
    tp_vm = review.get("tactical_patterns_view") or {}
    dt_sum = tp_vm.get("dual_track_summary") or {}
    drift = review.get("tactical_drift") or {}

    # === 1. Lineup & Rotation Audit ===
    act_starters = [str(p.get("player_name") or "") for p in all_p if p.get("is_starter") and p.get("player_name")]
    pred_xi = [str(x) for x in (ledger.get("projected_xi_names") or []) if x]
    full_xi = [str(x) for x in (ledger.get("full_strength_xi_names") or []) if x]

    act_norm = {_norm_name(n): n for n in act_starters}
    pred_norm = {_norm_name(n): n for n in pred_xi}
    full_norm = {_norm_name(n): n for n in full_xi}

    hit_keys = set(act_norm.keys()) & set(pred_norm.keys())
    xi_hits = len(hit_keys)
    full_hits = len(set(act_norm.keys()) & set(full_norm.keys())) if full_norm else None
    missed_actual = [act_norm[k] for k in act_norm if k not in pred_norm]
    wrong_predicted = [pred_norm[k] for k in pred_norm if k not in act_norm]

    if not act_starters or not pred_xi:
        xi_status = VerdictStatus.UNAVAILABLE.value
        xi_note = "缺少首发明细，暂无法核对 11 人命中率。"
    else:
        xi_status = VerdictStatus.HIT.value if xi_hits >= 9 else (VerdictStatus.PARTIAL.value if xi_hits >= 7 else VerdictStatus.MISS.value)
        cmp_full = f"（全主力对照版仅对上 {full_hits}/11，轮换判断帮了大忙）" if (full_hits is not None and xi_hits > full_hits) else (
            f"（全主力对照版对上 {full_hits}/11）" if full_hits is not None else ""
        )
        miss_txt = f"；实际首发漏猜了 {'、'.join(missed_actual[:5])}" if missed_actual else "；11 人全部猜中"
        xi_note = f"预计首发命中 {xi_hits}/11{cmp_full}{miss_txt}。"

    dim1 = ScorecardDimensionResult(
        dimension_key="lineup_and_rotation",
        status=xi_status,
        score_pct=round(100.0 * xi_hits / 11.0, 1) if act_starters and pred_xi else None,
        predicted_summary_code=f"ROT_{int(round(_sf(ledger.get('rotation_propensity')) * 100))}",
        actual_summary_code=f"HIT_{xi_hits}_OF_11",
        primary_cause_code=ErrorCauseCode.LINEUP_ROTATION_MISS.value if xi_hits < 8 else "",
        details={"hits": xi_hits, "full_strength_hits": full_hits, "missed_actual": missed_actual, "wrong_predicted": wrong_predicted, "human_note": xi_note},
    )

    # === 2. Formation & Coach Audit ===
    pred_our_f = str(ledger.get("our_formation") or "—")
    pred_opp_f = str(ledger.get("opp_formation") or "—")
    act_our_f = str(bm.get("our_formation") or "—")
    act_opp_f = str(bm.get("opp_formation") or "—")
    our_f_ok = bool(pred_our_f != "—" and pred_our_f == act_our_f)
    opp_f_ok = bool(pred_opp_f != "—" and pred_opp_f == act_opp_f)
    if our_f_ok and opp_f_ok:
        f_status = VerdictStatus.HIT.value
        f_score = 100.0
        f_note = f"双方阵型完全对上（{act_our_f} 对 {act_opp_f}），主帅起手式没玩花活。"
    elif our_f_ok or opp_f_ok:
        f_status = VerdictStatus.PARTIAL.value
        f_score = 60.0
        f_note = f"猜中一边阵型：赛前看 {pred_our_f} 对 {pred_opp_f}，实际排 {act_our_f} 对 {act_opp_f}。"
    else:
        f_status = VerdictStatus.MISS.value
        f_score = 20.0
        f_note = f"临场变阵出乎预料：赛前看 {pred_our_f} 对 {pred_opp_f}，实际排 {act_our_f} 对 {act_opp_f}。"

    first_sub = (drift.get("our_substitution_drift") or {}).get("actual_first_sub_min")
    if first_sub:
        f_note += f" 我方第 {int(round(_sf(first_sub)))} 分钟首次换人调整。"

    dim2 = ScorecardDimensionResult(
        dimension_key="formation_and_coach",
        status=f_status,
        score_pct=f_score,
        predicted_summary_code=f"{pred_our_f}_vs_{pred_opp_f}",
        actual_summary_code=f"{act_our_f}_vs_{act_opp_f}",
        details={"human_note": f_note},
    )

    # === 3. Tactical Patterns Dual-Track Audit ===
    p_hit = int(dt_sum.get("process_hit_count") or 0)
    r_hit = int(dt_sum.get("result_hit_count") or 0)
    p_tot = int(dt_sum.get("total_patterns") or 0)
    if p_tot > 0:
        p_rate = 100.0 * p_hit / p_tot
        pat_status = VerdictStatus.HIT.value if p_rate >= 70.0 else (VerdictStatus.PARTIAL.value if p_rate >= 50.0 else VerdictStatus.MISS.value)
        max_lbl = str(dt_sum.get("max_deviation_label") or "主攻套路")
        pat_note = f"10 套攻防模式里过程达标 {p_hit}/{p_tot}、结果达标 {r_hit}/{p_tot}；起伏最明显的是「{max_lbl}」。"
    else:
        p_rate = None
        pat_status = VerdictStatus.UNAVAILABLE.value
        pat_note = "本场缺少射门落点样本，未生成攻防模式双轨核验。"

    dim3 = ScorecardDimensionResult(
        dimension_key="tactical_patterns",
        status=pat_status,
        score_pct=p_rate,
        predicted_summary_code="PATTERNS_NET_EV",
        actual_summary_code=f"PROC_{p_hit}_RES_{r_hit}",
        details={"process_hit": p_hit, "result_hit": r_hit, "total": p_tot, "human_note": pat_note},
    )

    # === 4. Watchlist Audit (4 Team + 4 Player) ===
    wl_rows, wl_hits, wl_eval = _evaluate_watchlist(ledger.get("watchlist") or (), review)
    wl_rate = round(100.0 * wl_hits / wl_eval, 1) if wl_eval > 0 else None
    wl_status = (
        VerdictStatus.UNAVAILABLE.value
        if wl_eval == 0
        else (VerdictStatus.HIT.value if wl_rate >= 70.0 else (VerdictStatus.PARTIAL.value if wl_rate >= 45.0 else VerdictStatus.MISS.value))
    )
    wl_note = f"赛前划重点的 {wl_eval} 项有效指标里达标 {wl_hits} 项（兑现率 {wl_rate:.0f}%）。" if wl_eval > 0 else "暂无有效核验指标。"
    dim4 = ScorecardDimensionResult(
        dimension_key="watchlist_audit",
        status=wl_status,
        score_pct=wl_rate,
        predicted_summary_code=f"WATCHLIST_{len(wl_rows)}",
        actual_summary_code=f"HIT_{wl_hits}_OF_{wl_eval}",
        details={"hits": wl_hits, "evaluated": wl_eval, "rows": wl_rows, "human_note": wl_note},
    )

    # === 5. Outcome & Script Branch Audit ===
    gf = int(mi.get("goals_for") or 0)
    ga = int(mi.get("goals_against") or 0)
    act_out = "W" if gf > ga else ("D" if gf == ga else "L")
    fav_out = str(ledger.get("favorite_outcome") or "D")
    fav_hit = act_out == fav_out
    close_ratio = _sf(mi.get("close_game_ratio"), 0.7)
    if gf - ga >= 2 and close_ratio < 0.60:
        actual_branch = "落入剧本一（早早领先后稳控降速）"
    elif abs(gf - ga) <= 1:
        actual_branch = "落入剧本二（全场胶着拉锯，拼临场细节）"
    elif ga > gf:
        actual_branch = "落入剧本三（被动落后追赶，防守承压）"
    else:
        actual_branch = "落入剧本一（占优拿走胜利）"

    out_status = VerdictStatus.HIT.value if fav_hit else (VerdictStatus.PARTIAL.value if act_out == "D" else VerdictStatus.MISS.value)
    out_note = (
        f"赛果方向{'命中' if fav_hit else '未命中'}（赛前最看好 {'胜' if fav_out=='W' else ('平' if fav_out=='D' else '负')}，"
        f"实际踢成 {gf}-{ga}）；走势上{actual_branch}。"
    )
    dim5 = ScorecardDimensionResult(
        dimension_key="outcome_and_script",
        status=out_status,
        score_pct=100.0 if fav_hit else (45.0 if act_out == "D" else 0.0),
        predicted_summary_code=fav_out,
        actual_summary_code=f"{act_out}_{gf}_{ga}",
        details={"favorite_hit": fav_hit, "actual_branch": actual_branch, "human_note": out_note},
    )

    # === 6. Error Cause Decomposition (Honest, Human-Readable) ===
    exp_net = _sf(ledger.get("expected_npxg_for")) - _sf(ledger.get("expected_npxg_against"))
    act_npxg_f = _sf(bm.get("our_npxg"), _sf(act_raw.get("open_play_xg_for")))
    act_npxg_a = _sf(act_raw.get("npxg_against"), _sf(bm.get("opp_npxg")))
    act_net = act_npxg_f - act_npxg_a
    actual_gd = float(gf - ga)
    process_gap = _clean_zero(act_net - exp_net, 2)
    luck_gap = _clean_zero(_sf(act_raw.get("finishing_edge")) + _sf(act_raw.get("gk_goals_prevented")), 2)
    total_gap = _clean_zero(actual_gd - exp_net, 2)

    causes: List[str] = []
    primary_cause = ErrorCauseCode.FINISHING_GK_VARIANCE.value
    if act_starters and pred_xi and xi_hits <= 7:
        causes.append(f"轮换首发差了 {11 - xi_hits} 人，场上实际组合和赛前预估出入较大")
        primary_cause = ErrorCauseCode.LINEUP_ROTATION_MISS.value
    if abs(process_gap) >= 0.45:
        direction = "打得比赛前预估顺得多" if process_gap > 0 else "场面比赛前预估吃力得多"
        causes.append(f"过程机会净差比赛前多出 {_fmt_signed(process_gap, 2)} 球（实际{direction}）")
        if primary_cause == ErrorCauseCode.FINISHING_GK_VARIANCE.value:
            primary_cause = ErrorCauseCode.TACTICAL_MODIFIER_BIAS.value
    if abs(luck_gap) >= 0.35:
        luck_dir = "射门脚风顺 + 门将超常发挥多赚了" if luck_gap > 0 else "门前把握差或对手神扑多丢了"
        causes.append(f"临门一脚与门线合计波动 {_fmt_signed(luck_gap, 2)} 球（{luck_dir} {abs(luck_gap):.2f} 球）")
    if not causes:
        causes.append("比赛整体就在赛前预估区间里走，没有明显结构性跑偏")

    err_note = "；".join(causes) + "。"
    dim6 = ScorecardDimensionResult(
        dimension_key="error_attribution",
        status=VerdictStatus.HIT.value if abs(process_gap) < 0.6 else VerdictStatus.PARTIAL.value,
        score_pct=round(max(0.0, 100.0 - min(100.0, abs(process_gap) * 45.0)), 1),
        predicted_summary_code=f"EXP_NET_{_fmt_signed(exp_net, 2)}",
        actual_summary_code=f"ACT_GD_{_fmt_signed(actual_gd, 1)}",
        primary_cause_code=primary_cause,
        details={
            "expected_net_npxg": _clean_zero(exp_net, 2),
            "actual_net_npxg": _clean_zero(act_net, 2),
            "actual_goal_diff": int(gf - ga),
            "process_gap": process_gap,
            "finishing_and_gk_variance": luck_gap,
            "total_gap": total_gap,
            "human_note": err_note,
        },
    )

    dims = [dim1, dim2, dim3, dim4, dim5, dim6]
    dim_titles = {
        "lineup_and_rotation": "1. 首发与轮换对账",
        "formation_and_coach": "2. 阵型与主帅临场",
        "tactical_patterns": "3. 攻防模式双轨",
        "watchlist_audit": "4. 赛前重点数据兑现",
        "outcome_and_script": "5. 赛果与剧本走势",
        "error_attribution": "6. 赛前赛后偏差拆解",
    }
    scored_vals = [d.score_pct for d in dims if d.score_pct is not None]
    overall_score = round(sum(scored_vals) / len(scored_vals), 1) if scored_vals else 0.0

    # Plain human one-liner verdict for the entire pre-vs-post audit
    overall_takeaway = (
        f"赛前解说台综合吻合度 {overall_score:.0f}%（{source_zh}）："
        f"首发命中 {xi_hits}/11，重点数据达标 {wl_hits}/{wl_eval}，{err_note}"
    )

    from src.app.match_intel.action_viewmodel import build_action_metrics_viewmodel

    frozen_act_exp = (ledger.get("meta") or {}).get("team_expected_actions")
    action_audit = build_action_metrics_viewmodel(
        review.get("engine3_tactical"),
        mode="review",
        frozen_team_expected=frozen_act_exp if isinstance(frozen_act_exp, Mapping) else None,
    )
    pattern_outcomes_audit = tp_vm.get("pattern_outcomes") or {}

    # Audit whether pre-match media / contextual news variables materialized on the pitch
    pre_overlay = list(((ledger.get("meta") or {}).get("media_impact_overlay")) or [])
    media_audit_rows: List[Dict[str, Any]] = []
    act_tilt_pct = _clean_zero(_sf(act_raw.get("half_pitch_tilt"), 0.5) * 100.0, 1)
    for item in pre_overlay:
        imp_d = str(item.get("impact_direction") or "NEUTRAL")
        if imp_d == "OPP_ROTATION":
            hit_m = process_gap >= 0.30 or gf >= 2
            verdict_m = f"实际打出 {act_npxg_f:.2f} 球机会并轰入 {gf} 球，对手客场防线抗压确实低于常规水平。" if hit_m else "对手客场并未松懈，防守强度在线。"
        elif imp_d == "OUR_ROTATION_COAST":
            hit_m = (gf - ga >= 2) and (act_tilt_pct < 52.0)
            verdict_m = f"确立优势后主动降速留力，全场前场压制比回落至 {act_tilt_pct:.1f}%，顺利省下主力体能。" if hit_m else "整场仍保持正常攻防强度，未触发提前收兵。"
        elif imp_d == "OPP_MORALE_RISK":
            hit_m = gf - ga >= 2 or act_npxg_f >= _sf(ledger.get("expected_npxg_for")) + 0.4
            verdict_m = f"对手落后后防守专注度明显松动，被打出 {act_npxg_f:.2f} 球机会并丢掉 {gf} 球。" if hit_m else "对手军心未散，场上执行力保持稳定。"
        elif imp_d == "HIGH_INTENSITY_OPENING":
            hit_m = True
            verdict_m = f"开场情绪与拼抢拉满，但随比赛深入仍回到实力与效率分出高下（终场 {gf}-{ga}）。"
        else:
            hit_m = False
            verdict_m = "场外背景供参考，未造成单边极端走势。"
        media_audit_rows.append(
            {
                "source": str(item.get("source") or "赛前消息"),
                "news_fact": str(item.get("news_fact") or ""),
                "pre_pull": str(item.get("data_pull_zh") or ""),
                "post_verdict": verdict_m,
                "materialized": hit_m,
            }
        )

    # Sports-news style post-match recap lead (club-agnostic, human voice)
    our_nm = str((ledger.get("meta") or {}).get("our_team_name") or bm.get("our_team") or "主队")
    opp_nm = str(mi.get("opponent") or bm.get("opp_team") or "对手")
    comp_nm = str(mi.get("competition") or "本场")
    mvp_p = (review.get("player_evaluation") or {}).get("mvp") or {}
    mvp_nm = str(mvp_p.get("player_name") or "")
    mvp_rt = _sf(mvp_p.get("actual_rating"))
    mvp_clause = f"，{mvp_nm} 踢出 {mvp_rt:.1f} 分的统治级夜晚" if (mvp_nm and mvp_rt > 0) else ""
    if gf - ga >= 2:
        news_recap = (
            f"终场哨响，{our_nm} 在 {comp_nm} 里干脆利落地以 {gf}-{ga} 拿下 {opp_nm}{mvp_clause}。"
            f"全场实打实轰出 {act_npxg_f:.2f} 比 {act_npxg_a:.2f} 的机会优势，绝不只是比分好看——"
            f"哪怕剥掉门前脚风与门将神扑带来的 {_fmt_signed(luck_gap, 2)} 球红利，球队过程底盘依然牢牢占优。"
        )
    elif gf > ga:
        news_recap = (
            f"{our_nm} {gf}-{ga} 惊险带走三分{mvp_clause}。"
            f"全场创造 {act_npxg_f:.2f} 球机会、送出 {act_npxg_a:.2f} 球威胁，胜负差距就咬在关键球转化与门线扑救之间。"
        )
    elif gf == ga:
        news_recap = (
            f"90 分钟激战以 {gf}-{ga} 收场。两边机会比是 {act_npxg_f:.2f} 比 {act_npxg_a:.2f}，"
            f"射门效率与门线细节（合计 {_fmt_signed(luck_gap, 2)} 球）左右了最终没能分出胜负的结果。"
        )
    else:
        news_recap = (
            f"{our_nm} {gf}-{ga} 不敌 {opp_nm}。从全场 {act_npxg_f:.2f} 比 {act_npxg_a:.2f} 的机会对比看，"
            f"{'场面确实被对手压制' if act_npxg_f < act_npxg_a else '过程并非完全落于下风，但门前把握和关键防守失位付出了代价'}。"
        )

    return {
        "available": True,
        "protocol_version": BRIEFING_PROTOCOL_VERSION,
        "ledger_source": source_code,
        "ledger_source_zh": source_zh,
        "overall_accuracy_pct": overall_score,
        "overall_takeaway": overall_takeaway,
        "news_recap_lead": news_recap,
        "media_overlay_audit": media_audit_rows,
        "action_metrics_audit": action_audit,
        "pattern_outcomes_audit": pattern_outcomes_audit,
        "dimensions": [
            {
                **d.to_dict(),
                "title_zh": dim_titles.get(d.dimension_key, d.dimension_key),
                "status_zh": _STATUS_ZH.get(d.status, d.status),
                "human_note": str((d.details or {}).get("human_note") or ""),
            }
            for d in dims
        ],
        "watchlist_rows": wl_rows,
        "watchlist_summary": {"hits": wl_hits, "evaluated": wl_eval, "rate_pct": wl_rate},
        "lineup_diff": {
            "hits": xi_hits,
            "full_strength_hits": full_hits,
            "missed_actual_starters": missed_actual,
            "wrong_predicted_starters": wrong_predicted,
        },
        "calibration_diagnostics": {
            "primary_cause_code": primary_cause,
            "process_gap": process_gap,
            "finishing_and_gk_variance": luck_gap,
            "xi_hits": xi_hits,
        },
    }
