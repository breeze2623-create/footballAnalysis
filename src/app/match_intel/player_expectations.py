from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.math_utils import clamp
from src.engine.facade import decompose_player_two_stage_delta
from src.storage.repositories import StorageFacade

POSITION_PRIORS: Dict[str, Dict[str, float]] = {
    "GK": {
        "rating": 6.85,
        "xg_p90": 0.0,
        "xa_p90": 0.01,
        "chances_p90": 0.05,
        "def_p90": 0.2,
        "duel_pct": 60.0,
        "pass_acc": 72.0,
        "gp_p90": 0.0,
    },
    "DEF": {
        "rating": 6.90,
        "xg_p90": 0.06,
        "xa_p90": 0.07,
        "chances_p90": 0.55,
        "def_p90": 3.8,
        "duel_pct": 56.0,
        "pass_acc": 84.0,
        "gp_p90": 0.0,
    },
    "MID": {
        "rating": 6.95,
        "xg_p90": 0.14,
        "xa_p90": 0.16,
        "chances_p90": 1.35,
        "def_p90": 3.2,
        "duel_pct": 52.0,
        "pass_acc": 83.0,
        "gp_p90": 0.0,
    },
    "FWD": {
        "rating": 6.95,
        "xg_p90": 0.38,
        "xa_p90": 0.16,
        "chances_p90": 1.25,
        "def_p90": 1.3,
        "duel_pct": 45.0,
        "pass_acc": 75.0,
        "gp_p90": 0.0,
    },
}


def _parse_formation_slots(formation: Optional[str]) -> Dict[str, int]:
    """Map FotMob formation string (e.g. '4-2-3-1', '3-5-2') into GK/DEF/MID/FWD starter quotas."""
    if not formation:
        return {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}
    parts = [int(x) for x in str(formation).replace(" ", "").split("-") if x.isdigit()]
    if len(parts) == 3 and sum(parts) == 10:
        return {"GK": 1, "DEF": parts[0], "MID": parts[1], "FWD": parts[2]}
    if len(parts) == 4 and sum(parts) == 10:
        # Map 4-tier formations (e.g. 4-2-3-1 -> 1/4/3/3, 4-4-1-1 -> 1/4/4/2, 3-4-2-1 -> 1/3/4/3) strictly summing to 11
        if parts[2] >= 3:
            mid_n = parts[1] + (parts[2] - 2)
            fwd_n = 2 + parts[3]
        elif parts[2] == 2:
            mid_n = parts[1]
            fwd_n = 2 + parts[3]
        else:
            mid_n = parts[1]
            fwd_n = parts[2] + parts[3]
        return {"GK": 1, "DEF": parts[0], "MID": mid_n, "FWD": fwd_n}
    return {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}


def _infer_team_primary_formation(conn, team_id: int, before_utc: Optional[datetime] = None) -> Optional[str]:
    try:
        df_rec = StorageFacade(conn).players.get_recent_team_players(team_id, limit_matches=5, before_utc=before_utc)
        if df_rec.empty or "formation" not in df_rec.columns:
            return None
        starters = df_rec[df_rec["is_starter"] == True]  # noqa: E712
        forms = [str(f).strip() for f in starters["formation"].dropna().tolist() if str(f).strip()]
        if not forms:
            return None
        return Counter(forms).most_common(1)[0][0]
    except Exception:
        return None


def build_pre_match_player_dossier(
    conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    preview_core: Dict[str, Any],
    engine2_ml: Optional[Dict[str, Any]] = None,
    tactical_field: Optional[Dict[str, Any]] = None,
    formation_override: Optional[str] = None,
    rest_players_override: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Build detailed Pre-Match Player Technical Dossier & Per-Player Match Expectations.
    Combines Engine 1 (9-dim talent), Engine 2 (14d load), Engine 2.5 (individual ML readiness/role/quadrant),
    Engine 3 Pass 1 tactical field (projected formation, zero-centered 5-channel leverage, PPDA pressure),
    latest unavailable list, and match-specific attack/defense expectation scaling.
    """
    tid = int(cfg["fotmob_team_id"])
    store = StorageFacade(conn)
    tf = tactical_field if isinstance(tactical_field, dict) else {}
    tf_form = str(tf.get("projected_our_formation") or "").strip()
    primary_formation = (
        str(formation_override).strip()
        if formation_override and str(formation_override).strip()
        else (tf_form or _infer_team_primary_formation(conn, tid) or "4-3-3")
    )
    slots = _parse_formation_slots(primary_formation)

    rest_tokens = [str(x).strip().lower() for x in (rest_players_override or []) if str(x).strip()]

    def _is_custom_rested(pname: str) -> bool:
        if not rest_tokens:
            return False
        low = pname.strip().lower()
        return any((tok == low or tok in low) for tok in rest_tokens)

    # Zero-centered 5-channel leverage & PPDA pressure transmission from Engine 3 (Anti-Double-Counting Invariant #3)
    ch_lev = ((tf.get("channel_coupling") or {}).get("channel_leverage") or {}) if tf.get("available") else {}

    def _ch_val(canonical: str, legacy: str) -> float:
        if canonical in ch_lev:
            return float(ch_lev[canonical])
        return float(ch_lev.get(legacy, 1.0))

    wide_lev = (
        0.5 * (_ch_val("Left_Wing", "left_wing") + _ch_val("Right_Wing", "right_wing"))
        + 0.5 * (_ch_val("Left_HalfSpace", "left_half_space") + _ch_val("Right_HalfSpace", "right_half_space"))
    ) * 0.5 if ch_lev else 1.0
    center_lev = _ch_val("Center", "center") if ch_lev else 1.0
    opp_ppda_pressure_scale = float(tf.get("opp_ppda_pressure_scale", 1.0)) if tf.get("available") else 1.0

    # Latest FotMob unavailable players & player_name -> player_id lookup
    unavail_ids: Dict[int, Dict[str, Any]] = {}
    unavail_names: Dict[str, Dict[str, Any]] = {}
    name_to_pid: Dict[str, int] = {}
    try:
        df_app = store.players.get_team_appearances(tid, only_played=False)
        for _, ap_r in df_app.iterrows():
            nm = str(ap_r["player_name"] or "").strip().lower()
            if nm and pd.notna(ap_r["player_id"]):
                name_to_pid[nm] = int(ap_r["player_id"])
    except Exception:
        pass
    try:
        df_un = store.players.get_latest_unavailable(tid)
        for _, u in df_un.iterrows():
            u_info = {
                "type": str(u["unavail_type"] or "injury"),
                "expected_return": str(u["expected_return"] or ""),
            }
            if pd.notna(u["player_id"]):
                unavail_ids[int(u["player_id"])] = u_info
            if u.get("player_name"):
                unavail_names[str(u["player_name"]).strip().lower()] = u_info
    except Exception:
        pass

    # Merge Engine 2 14d workload & Engine 2.5 ML readiness
    wl_by_name: Dict[str, Dict[str, Any]] = {}
    for w in (engine2.get("player_14d_workload_board") or []) if isinstance(engine2, dict) else []:
        wl_by_name[str(w.get("player_name", "")).strip().lower()] = w

    ml_by_pid: Dict[int, Dict[str, Any]] = {}
    ml_by_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
        for mp in engine2_ml.get("players", []):
            if mp.get("player_id") is not None:
                ml_by_pid[int(mp["player_id"])] = mp
            if mp.get("player_name"):
                k_nm = str(mp["player_name"]).strip().lower()
                ml_by_name[k_nm] = mp
                if mp.get("player_id") is not None and k_nm not in name_to_pid:
                    name_to_pid[k_nm] = int(mp["player_id"])

    # Match-level scaling factors relative to our own season baseline
    baseline = preview_core.get("season_baseline") or {}
    expected = preview_core.get("match_expected") or {}
    hl = expected.get("headline") or {}
    fat = expected.get("fatigue_adjustment") or {}
    ml_gk_delta = float((fat.get("ml_orthogonal_deltas") or {}).get("ml_gk_delta", 0.0))

    base_npxg_f = max(float(baseline.get("smoothed_npxg_for", cfg.get("league_prior_npxg", 1.32))), 0.35)
    base_npxg_a = max(float(baseline.get("smoothed_npxg_against", cfg.get("league_prior_npxga", 1.32))), 0.35)
    exp_npxg_f = float(hl.get("expected_npxg_for", base_npxg_f))
    exp_npxg_a = float(hl.get("expected_npxg_against", base_npxg_a))

    att_scale = clamp(exp_npxg_f / base_npxg_f, 0.65, 1.45)
    def_pressure_scale = clamp(exp_npxg_a / base_npxg_a, 0.65, 1.55)
    net_npxg_shift = (exp_npxg_f - exp_npxg_a) - (base_npxg_f - base_npxg_a)

    raw_core = list(engine1.get("core_players_by_9dims") or []) if isinstance(engine1, dict) else []
    raw_small = list(engine1.get("small_sample_watch") or []) if isinstance(engine1, dict) else []

    enriched: List[Dict[str, Any]] = []
    for tier_tag, plist in (("CORE", raw_core), ("SMALL_SAMPLE", raw_small)):
        for p in plist:
            pname = str(p.get("player_name", ""))
            key_n = pname.strip().lower()
            pid = int(p["player_id"]) if p.get("player_id") is not None else name_to_pid.get(key_n, 0)
            p_key = str(pid) if pid > 0 else key_n
            line = str(p.get("line", "MID"))
            mp = ml_by_pid.get(pid) or ml_by_name.get(key_n)
            wl = wl_by_name.get(key_n)

            tm_inj = str(p.get("current_tm_injury", "None"))
            fm_unavail = unavail_ids.get(pid) or unavail_names.get(key_n)
            is_injured = (tm_inj != "None") or (fm_unavail is not None)
            is_rested = _is_custom_rested(pname)
            inj_reason = tm_inj if tm_inj != "None" else (f"FotMob:{fm_unavail['type']}" if fm_unavail else "健康")

            ml_score = float(mp["readiness_score"]) if mp else None
            ml_tier = str(mp["risk_tier"]) if mp else "GREEN_READY"
            ml_quad = str(mp["quadrant"]) if mp else "Q1_FRESH_STRONG"
            ml_role = str(mp["tactical_role"]) if mp else line
            ml_cap = str(mp["recommended_minutes_cap"]) if mp else "正常90m"
            ml_fresh = float(mp["physiological_freshness"]) if mp else None
            ml_trend = float(mp["athletic_trend_score"]) if mp else None
            mins_14d = int(wl["mins_14d"]) if wl else (int(mp["raw_mins_14d"]) if mp else 0)
            load_light = str(wl["load_light"]) if wl else "GREEN_OK"

            # Selection priority score for Projected XI
            avail_pct = float(p.get("availability_squad_pct", 0.0))
            win_mins = int(p.get("window_mins", 0))
            rating_15 = float(p.get("rating_avg_15m", 6.5))
            sel_score = (
                (win_mins / 90.0) * 1.4
                + (rating_15 - 6.0) * 3.0
                + (avail_pct / 100.0) * 1.5
                + (0.8 if tier_tag == "CORE" else 0.0)
            )
            if is_injured:
                sel_score -= 100.0
            elif is_rested:
                sel_score -= 80.0
            elif ml_tier == "RED_HIGH_RISK" and line != "GK":
                sel_score -= 6.5  # strong rotation preference unless squad depth forces selection

            rec = dict(p)
            rec.update({
                "player_id": pid,
                "_p_key": p_key,
                "_is_custom_rested": is_rested,
                "sample_tier": tier_tag,
                "is_injured_or_unavail": is_injured,
                "injury_status_label": inj_reason,
                "mins_14d": mins_14d,
                "load_light": load_light,
                "ml_readiness_score": round(ml_score, 1) if ml_score is not None else None,
                "ml_risk_tier": ml_tier if mp else None,
                "ml_quadrant": ml_quad if mp else None,
                "ml_tactical_role": ml_role,
                "ml_freshness": round(ml_fresh, 1) if ml_fresh is not None else None,
                "ml_trend": round(ml_trend, 1) if ml_trend is not None else None,
                "recommended_minutes_cap": ml_cap,
                "_sel_score": sel_score,
            })
            enriched.append(rec)

    # Project Starting XI + Bench deterministically
    by_line_pool: Dict[str, List[Dict[str, Any]]] = {ln: [] for ln in ("GK", "DEF", "MID", "FWD")}
    for rec in enriched:
        ln = rec.get("line", "MID")
        if ln not in by_line_pool:
            ln = "MID"
        by_line_pool[ln].append(rec)

    projected_xi_keys = set()
    for ln in ("GK", "DEF", "MID", "FWD"):
        pool = sorted(by_line_pool[ln], key=lambda x: (-x["_sel_score"], -int(x.get("window_mins", 0))))
        quota = slots.get(ln, 1)
        picked = [x for x in pool if (not x["is_injured_or_unavail"]) and (not x["_is_custom_rested"])][:quota]
        for x in picked:
            projected_xi_keys.add(x["_p_key"])

    # If any line had fewer healthy players than quota, fill remaining XI slots with healthiest outfield
    if len(projected_xi_keys) < 11:
        rem = [
            x for x in sorted(enriched, key=lambda r: -r["_sel_score"])
            if (not x["is_injured_or_unavail"]) and (not x["_is_custom_rested"]) and x["line"] != "GK" and x["_p_key"] not in projected_xi_keys
        ]
        for x in rem[: 11 - len(projected_xi_keys)]:
            projected_xi_keys.add(x["_p_key"])

    # Compute zero-centered tactical channel leverage multiplier per role (preserving team XI xG budget!)
    def _raw_role_channel_factor(ml_role: str, line: str) -> float:
        if line == "GK" or not ch_lev:
            return 1.0
        if ml_role in ("WB_FB", "AM_W"):
            return clamp(wide_lev, 0.90, 1.12)
        return clamp(center_lev, 0.90, 1.12)

    xi_outfield_raw_factors = [
        _raw_role_channel_factor(r["ml_tactical_role"], r["line"])
        for r in enriched
        if r["_p_key"] in projected_xi_keys and r["line"] != "GK"
    ]
    xi_factor_mean = (sum(xi_outfield_raw_factors) / len(xi_outfield_raw_factors)) if xi_outfield_raw_factors else 1.0
    if xi_factor_mean <= 0.1:
        xi_factor_mean = 1.0

    # Compute individual match expectations for every player
    all_projected: List[Dict[str, Any]] = []
    for rec in enriched:
        line = rec["line"]
        is_xi = rec["_p_key"] in projected_xi_keys
        ml_score = rec["ml_readiness_score"]
        ml_quad = rec["ml_quadrant"]
        ml_tier = rec["ml_risk_tier"]
        is_rested = bool(rec.get("_is_custom_rested"))

        if rec["is_injured_or_unavail"]:
            role_status = "伤停/缺阵"
            exp_mins = 0
        elif is_rested:
            role_status = "指定轮休（推演）"
            exp_mins = 0
        elif is_xi:
            if line != "GK" and (ml_quad == "Q2_OVERLOAD_RISK" or ml_tier == "RED_HIGH_RISK"):
                role_status = "预计首发·60m保护"
                exp_mins = 62
            else:
                role_status = "预计首发"
                exp_mins = 85 if line != "GK" else 90
        else:
            if line != "GK" and ml_tier == "RED_HIGH_RISK":
                role_status = "高危建议轮休"
                exp_mins = 20
            else:
                role_status = "预计替补/轮换"
                exp_mins = 28 if line != "GK" else 0

        min_factor = exp_mins / 90.0
        rd_val = ml_score if ml_score is not None else 72.0
        rd_mod = 1.0 if line == "GK" else clamp(1.0 + (rd_val - 72.0) / 300.0, 0.88, 1.06)
        ch_share_mult = (
            clamp(_raw_role_channel_factor(rec["ml_tactical_role"], line) / xi_factor_mean, 0.90, 1.12)
            if line != "GK"
            else 1.0
        )

        base_r = float(rec.get("rating_avg_15m", 6.8))
        if line == "GK":
            exp_xg = 0.0
            exp_xa = 0.0
            exp_chances = 0.0
            exp_def = 0.0
            exp_xgot_faced = round(exp_npxg_a * 1.08 * min_factor, 2) if exp_mins > 0 else 0.0
            win_90 = max(float(rec.get("window_mins", 90)) / 90.0, 1.0)
            gp_p90 = float(rec.get("gk_goals_prevented", 0.0)) / win_90
            exp_gp = round((0.5 * gp_p90 + ml_gk_delta) * min_factor, 2) if exp_mins > 0 else 0.0
            exp_rating = round(clamp(base_r + 0.08 * (def_pressure_scale - 1.0), 6.0, 8.2), 2) if exp_mins > 0 else None
        else:
            exp_xg = round(float(rec.get("gs_weighted_xg_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor, 2)
            exp_xa = round(float(rec.get("gs_weighted_xa_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor, 2)
            exp_chances = round(float(rec.get("chances_created_p90", 0.0)) * att_scale * ch_share_mult * rd_mod * min_factor, 1)
            exp_def = round(float(rec.get("def_actions_p90", 0.0)) * def_pressure_scale * rd_mod * min_factor, 1)
            exp_xgot_faced = None
            exp_gp = None
            exp_rating = (
                round(clamp(base_r + 0.16 * net_npxg_shift + (rd_val - 72.0) * 0.006, 5.8, 8.3), 2)
                if exp_mins > 0
                else None
            )

        notes: List[str] = []
        if rec["is_injured_or_unavail"]:
            notes.append(f"伤停缺阵（{rec['injury_status_label']}）")
        elif is_rested:
            notes.append("按指定推演情景轮休，重点保留主力体能")
        elif ml_quad == "Q2_OVERLOAD_RISK":
            notes.append("近期负荷偏高，建议60分钟左右保护换下")
        elif ml_quad == "Q3_FATIGUE_COLLAPSE":
            notes.append("连续高负荷疲劳高危，慎防拉伤")
        elif ml_quad == "Q4_NON_LOAD_DECLINE":
            notes.append("负荷不高但状态走低，赛前需核实身体情况")
        elif line == "GK":
            notes.append(f"门将体能充沛，预计面对高危射正 {exp_xgot_faced:.2f}")
        else:
            if exp_xg + exp_xa >= 0.45:
                notes.append("核心进攻终结与创造点")
            elif line == "DEF" and (float(rec.get("def_actions_p90", 0.0)) >= 3.3 or float(rec.get("aerials_won_p90", 0.0)) >= 2.0):
                notes.append("防线拦截与制空支柱")
            elif float(rec.get("progression_passes_p90", 0.0)) >= 16.0 and line in ("MID", "DEF"):
                notes.append("后场推进与发牌节拍器")
            elif float(rec.get("def_actions_p90", 0.0)) >= 4.0:
                notes.append("中后场高强度防守闸门")
            if ch_share_mult >= 1.04:
                notes.append("本场战术对位通道利好，前插与接应权重上调")
            elif ch_share_mult <= 0.96:
                notes.append("对手该区域布防偏紧，需更多无球拉扯创造空间")
            if opp_ppda_pressure_scale >= 1.03 and line in ("DEF", "MID") and float(rec.get("progression_passes_p90", 0.0)) >= 12.0:
                notes.append("对手前场逼抢强度高，出球端承压与失误风险上升")

        out_row = {k: v for k, v in rec.items() if not k.startswith("_")}
        out_row.update({
            "projected_role_status": role_status,
            "is_projected_xi": is_xi,
            "expected_mins": exp_mins,
            "exp_rating": exp_rating,
            "exp_xg": exp_xg,
            "exp_xa": exp_xa,
            "exp_goal_involvement": round(exp_xg + exp_xa, 2),
            "exp_chances_created": exp_chances,
            "exp_def_actions": exp_def,
            "exp_xgot_faced": exp_xgot_faced,
            "exp_goals_prevented": exp_gp,
            "tactical_channel_leverage": round(ch_share_mult, 3),
            "exp_turnover_risk_scale": round(opp_ppda_pressure_scale, 3) if line != "GK" else 1.0,
            "projection_note": "；".join(notes) if notes else "状态平稳，按常规战术角色发挥",
        })
        all_projected.append(out_row)

    line_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    projected_xi = sorted(
        [p for p in all_projected if p["is_projected_xi"]],
        key=lambda x: (line_order.get(x["line"], 9), -int(x.get("window_mins", 0))),
    )
    projected_bench = sorted(
        [p for p in all_projected if (not p["is_projected_xi"]) and (not p["is_injured_or_unavail"])],
        key=lambda x: (-(x["exp_goal_involvement"] + 0.1 * (x["exp_rating"] or 6.0)), -int(x.get("window_mins", 0))),
    )[:7]
    unavailable_watch = [p for p in all_projected if p["is_injured_or_unavail"]]

    by_line: Dict[str, List[Dict[str, Any]]] = {ln: [] for ln in ("GK", "DEF", "MID", "FWD")}
    for p in sorted(all_projected, key=lambda x: (0 if x["sample_tier"] == "CORE" else 1, -int(x.get("window_mins", 0)))):
        ln = p["line"] if p["line"] in by_line else "MID"
        by_line[ln].append(p)

    # Broadcaster Spotlight Cards (Key Players to Watch)
    healthy_xi = [p for p in projected_xi if not p["is_injured_or_unavail"]]
    outfield_xi = [p for p in healthy_xi if p["line"] != "GK"]
    spotlights: List[Dict[str, Any]] = []
    if outfield_xi:
        top_att = max(outfield_xi, key=lambda x: (x["exp_goal_involvement"], x["exp_xg"]))
        spotlights.append({
            "role_tag": "头号进攻核心",
            "player_name": top_att["player_name"],
            "line": top_att["line"],
            "headline": f"本场预期进球 {top_att['exp_xg']:.2f} + 预期助攻 {top_att['exp_xa']:.2f}（预期评分 {top_att['exp_rating']}）",
            "detail": f"近期出勤 {top_att['window_mins']} 分钟，场均预期进球 {top_att['gs_weighted_xg_p90']:.2f}、射术转化 {top_att['finishing_xgot_minus_xg']:+.2f}，体能状态 {top_att['ml_readiness_score'] or '—'}",
        })
        prog_cands = [p for p in outfield_xi if p["player_id"] != top_att["player_id"]] or outfield_xi
        top_prog = max(prog_cands, key=lambda x: (float(x.get("progression_passes_p90", 0.0)) + 2.0 * float(x.get("gs_weighted_xa_p90", 0.0))))
        spotlights.append({
            "role_tag": "中场推进与组织核",
            "player_name": top_prog["player_name"],
            "line": top_prog["line"],
            "headline": f"场均推进传球 {top_prog['progression_passes_p90']:.1f} 次，传球成功率 {top_prog['pass_acc_pct']:.1f}%，预期创造 {top_prog['exp_chances_created']:.1f} 次机会",
            "detail": f"在场净胜贡献 {top_prog['on_off_npxg_diff_p90'] if top_prog['on_off_npxg_diff_p90'] is not None else '—'}，场均预期助攻 {top_prog['gs_weighted_xa_p90']:.2f}，体能状态 {top_prog['ml_readiness_score'] or '—'}",
        })
        def_cands = [p for p in outfield_xi if p["line"] == "DEF"] or outfield_xi
        top_def = max(def_cands, key=lambda x: (float(x.get("def_actions_p90", 0.0)) + 0.5 * float(x.get("aerials_won_p90", 0.0)) - float(x.get("dribbled_past_p90", 0.0))))
        spotlights.append({
            "role_tag": "防线铁闸与高空屏障",
            "player_name": top_def["player_name"],
            "line": top_def["line"],
            "headline": f"本场预期防守拦截 {top_def['exp_def_actions']:.1f} 次，场均争顶 {top_def['aerials_won_p90']:.1f} 次、仅被过 {top_def['dribbled_past_p90']:.2f} 次",
            "detail": f"近期均分 {top_def['rating_avg_15m']:.2f}，零致命失误" if int(top_def["errors_led_shot"]) == 0 else f"近期均分 {top_def['rating_avg_15m']:.2f}，近阶段失误 {top_def['errors_led_shot']} 次",
        })
    gks_xi = [p for p in healthy_xi if p["line"] == "GK"]
    if gks_xi:
        gk0 = gks_xi[0]
        spotlights.append({
            "role_tag": "门将防线兜底",
            "player_name": gk0["player_name"],
            "line": "GK",
            "headline": f"预计面对高危射正 {gk0['exp_xgot_faced']:.2f}，赛季累计超额扑救 {gk0['gk_goals_prevented']:+.2f} 球",
            "detail": f"出球成功率 {gk0['pass_acc_pct']:.1f}%，长传推进 {gk0['progression_passes_p90']:.1f} 次/场，体能储备充足",
        })
    risk_cands = [
        p for p in all_projected
        if not p["is_injured_or_unavail"]
        and p["line"] != "GK"
        and p["ml_readiness_score"] is not None
        and (p["ml_risk_tier"] in ("RED_HIGH_RISK", "AMBER_WATCH") or p["ml_quadrant"] in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE"))
    ]
    if risk_cands:
        risk_cands.sort(key=lambda x: (x["ml_readiness_score"], -x["mins_14d"]))
        rk = risk_cands[0]
        q_zh = {"Q2_OVERLOAD_RISK": "负荷偏高", "Q3_FATIGUE_COLLAPSE": "疲劳高危", "Q4_NON_LOAD_DECLINE": "状态异常下滑"}.get(str(rk["ml_quadrant"]), "需观察")
        spotlights.append({
            "role_tag": "体能与状态重点盯防点",
            "player_name": rk["player_name"],
            "line": rk["line"],
            "headline": f"体能状态 {rk['ml_readiness_score']:.1f}（{q_zh}），近14天出场 {rk['mins_14d']} 分钟",
            "detail": rk["projection_note"],
        })
    if projected_bench:
        imp = max(projected_bench, key=lambda x: (x["exp_goal_involvement"], float(x.get("dribbles_succ_p90", 0.0))))
        spotlights.append({
            "role_tag": "替补席关键后手牌",
            "player_name": imp["player_name"],
            "line": imp["line"],
            "headline": f"预计替补登场 {imp['expected_mins']} 分钟，预期参与进球 {imp['exp_goal_involvement']:.2f}，场均过人 {imp['dribbles_succ_p90']:.1f} 次",
            "detail": f"近14天出勤仅 {imp['mins_14d']} 分钟、体能充沛（{imp['ml_readiness_score'] or '—'}），适合第60至70分钟登场提速",
        })

    return {
        "available": len(all_projected) > 0,
        "projected_formation": primary_formation,
        "projection_disclaimer": "注：以下首发与个人数据预期结合近期表现、体能储备、伤停及本场对手特点推演，非赛前1小时官方大名单。",
        "match_scaling": {
            "attack_scale_vs_season": round(att_scale, 3),
            "defense_pressure_scale_vs_season": round(def_pressure_scale, 3),
            "expected_net_npxg_shift": round(net_npxg_shift, 3),
        },
        "projected_xi": projected_xi,
        "projected_bench": projected_bench,
        "unavailable_watch": unavailable_watch,
        "by_line": by_line,
        "all_players": all_projected,
        "spotlights": spotlights,
    }


def _compute_player_causal_baseline(
    hist_df: pd.DataFrame,
    player_id: int,
    line: str,
) -> Tuple[Dict[str, float], str, int]:
    """Compute strictly zero-leakage personal per-90 baseline from prior appearances (kickoff_utc < m_ko)."""
    prior = POSITION_PRIORS.get(line, POSITION_PRIORS["MID"])
    if hist_df.empty:
        return dict(prior), "position_prior_first_sample", 0

    sub = hist_df[hist_df["player_id"] == int(player_id)]
    if sub.empty:
        return dict(prior), "position_prior_first_sample", 0

    mins = int(sub["minutes_played"].sum())
    if mins <= 0:
        return dict(prior), "position_prior_first_sample", 0

    # Empirical Bayes shrinkage toward position prior (prior weight = 180 mins) so 1-match samples don't explode
    w_prior = 180.0
    p90 = mins / 90.0
    w_obs = mins / (mins + w_prior)

    r_valid = sub[(sub["minutes_played"] >= 15) & (sub["rating"] > 0)]["rating"]
    obs_rating = float(r_valid.mean()) if not r_valid.empty else prior["rating"]
    base_rating = w_obs * obs_rating + (1.0 - w_obs) * prior["rating"]

    obs_xg90 = float(sub["xg"].sum()) / p90
    obs_xa90 = float(sub["xa"].sum()) / p90
    obs_ch90 = float(sub["chances_created"].sum()) / p90
    obs_def90 = float((sub["tackles_won"] + sub["interceptions"] + sub["blocks"]).sum()) / p90
    obs_gp90 = float(sub["goals_prevented"].sum()) / p90

    du_t = int(sub["duels_total"].sum())
    obs_duel_pct = (100.0 * int(sub["duels_won"].sum()) / du_t) if du_t >= 5 else prior["duel_pct"]
    pa_t = int(sub["passes_total"].sum())
    obs_pass_acc = (100.0 * int(sub["passes_accurate"].sum()) / pa_t) if pa_t >= 15 else prior["pass_acc"]

    baseline = {
        "rating": round(base_rating, 2),
        "xg_p90": round(w_obs * obs_xg90 + (1.0 - w_obs) * prior["xg_p90"], 3),
        "xa_p90": round(w_obs * obs_xa90 + (1.0 - w_obs) * prior["xa_p90"], 3),
        "chances_p90": round(w_obs * obs_ch90 + (1.0 - w_obs) * prior["chances_p90"], 2),
        "def_p90": round(w_obs * obs_def90 + (1.0 - w_obs) * prior["def_p90"], 2),
        "duel_pct": round(w_obs * obs_duel_pct + (1.0 - w_obs) * prior["duel_pct"], 1),
        "pass_acc": round(w_obs * obs_pass_acc + (1.0 - w_obs) * prior["pass_acc"], 1),
        "gp_p90": round(w_obs * obs_gp90 + (1.0 - w_obs) * prior["gp_p90"], 3),
    }
    src = f"causal_prior_history ({mins}m, {len(sub)}场)"
    return baseline, src, mins


def build_post_match_player_evaluation(
    conn,
    cfg: Dict[str, Any],
    match_id: int,
    kickoff_utc: datetime,
    review_core: Dict[str, Any],
    physical_audit: Optional[Dict[str, Any]] = None,
    corpus_conn=None,
    opponent_conn=None,
) -> Dict[str, Any]:
    """
    Strictly zero-leakage Post-Match Player Actual vs Expected Performance Evaluation.
    - Personal expectations are derived ONLY from matches with `kickoff_utc < m_ko` + pre-match match context,
      scaled to each player's actual minutes played in the reviewed match.
    - Ranks Overperformers (↑) and Underperformers (↓) with deterministic quantitative root causes.
    - Also summarizes opponent's standout & weak-link players when available in local/fetched DBs.
    """
    tid = int(cfg["fotmob_team_id"])
    mid = int(match_id)
    store = StorageFacade(conn)

    df_m_players = store.players.get_match_players(mid, team_id=tid, only_played=True)
    if df_m_players.empty:
        return {"available": False, "reason": "暂无本场球员技术统计明细。"}

    # Strictly causal pre-match history (kickoff_utc < m_ko)
    hist_df = store.players.get_team_player_history_before(tid, kickoff_utc, only_played=True)

    # Pre-match match-level scaling (strictly from pre_match_expected vs prior season baseline)
    pre_exp = review_core.get("pre_match_expected") or {}
    pre_hl = pre_exp.get("headline") or {}
    bp = review_core.get("bayesian_posterior_update") or {}
    prior_npxg_f = max(float(bp.get("prior_smoothed_npxg_for", cfg.get("league_prior_npxg", 1.32))), 0.35)
    prior_npxg_a = max(float(bp.get("prior_smoothed_npxg_against", cfg.get("league_prior_npxga", 1.32))), 0.35)
    exp_npxg_f = float(pre_hl.get("expected_npxg_for", prior_npxg_f))
    exp_npxg_a = float(pre_hl.get("expected_npxg_against", prior_npxg_a))

    att_scale = clamp(exp_npxg_f / prior_npxg_f, 0.65, 1.45)
    def_scale = clamp(exp_npxg_a / prior_npxg_a, 0.65, 1.55)
    net_shift = (exp_npxg_f - exp_npxg_a) - (prior_npxg_f - prior_npxg_a)

    # Index Engine 2.5 causal physical audit rows by player_id
    audit_by_pid: Dict[int, Dict[str, Any]] = {}
    if isinstance(physical_audit, dict) and physical_audit.get("available"):
        for ar in physical_audit.get("player_audit_rows", []):
            if ar.get("player_id") is not None:
                audit_by_pid[int(ar["player_id"])] = ar

    all_rows: List[Dict[str, Any]] = []
    for _, r in df_m_players.iterrows():
        pid = int(r["player_id"])
        pname = str(r["player_name"])
        line = str(r["position_line"] or "MID")
        role = str(r["tactical_role"] or line)
        mins = int(r["minutes_played"])
        is_starter = bool(r["is_starter"])
        sub_on = int(r["sub_on_min"])
        sub_off = int(r["sub_off_min"])

        base, base_src, prior_mins = _compute_player_causal_baseline(hist_df, pid, line)
        ar = audit_by_pid.get(pid)
        pre_rd = float(ar["pre_readiness"]) if (ar and ar.get("pre_readiness") is not None) else None
        post_rd = float(ar["post_readiness"]) if (ar and ar.get("post_readiness") is not None) else None
        delta_rd = float(ar["delta_readiness"]) if (ar and ar.get("delta_readiness") is not None) else None
        obs_y_ath = float(ar["observed_y_ath"]) if (ar and ar.get("observed_y_ath") is not None) else 0.0
        pre_quad = str(ar.get("pre_quadrant", "")) if ar else ""
        post_quad = str(ar.get("post_quadrant", "")) if ar else ""
        quad_shift = str(ar.get("quadrant_shift", "")) if ar else ""
        inj_out = bool(r["injured_sub_out"]) or (bool(ar.get("injured_sub_out")) if ar else False)

        min_factor = mins / 90.0
        rd_mod = 1.0 if (line == "GK" or pre_rd is None) else clamp(1.0 + (pre_rd - 72.0) / 300.0, 0.88, 1.06)

        exp_rating = round(clamp(base["rating"] + 0.14 * net_shift + ((pre_rd - 72.0) * 0.005 if pre_rd is not None and line != "GK" else 0.0), 5.8, 8.2), 2)
        exp_xg = round(base["xg_p90"] * att_scale * rd_mod * min_factor, 2) if line != "GK" else 0.0
        exp_xa = round(base["xa_p90"] * att_scale * rd_mod * min_factor, 2) if line != "GK" else 0.0
        exp_chances = round(base["chances_p90"] * att_scale * rd_mod * min_factor, 1) if line != "GK" else 0.0
        exp_def = round(base["def_p90"] * def_scale * rd_mod * min_factor, 1) if line != "GK" else 0.0
        exp_gp = round(0.5 * base["gp_p90"] * min_factor, 2) if line == "GK" else 0.0

        act_rating = round(float(r["rating"]), 2)
        goals = int(r["goals"])
        assists = int(r["assists"])
        act_xg = round(float(r["xg"]), 2)
        act_xgot = round(float(r["xgot"]), 2)
        act_xa = round(float(r["xa"]), 2)
        act_chances = int(r["chances_created"])
        act_def = int(r["tackles_won"]) + int(r["interceptions"]) + int(r["blocks"])
        du_w = int(r["duels_won"])
        du_t = int(r["duels_total"])
        act_duel_pct = round(100.0 * du_w / du_t, 1) if du_t > 0 else None
        p_acc = int(r["passes_accurate"])
        p_tot = int(r["passes_total"])
        act_pass_acc = round(100.0 * p_acc / p_tot, 1) if p_tot > 0 else None
        bcm = int(r["big_chances_missed"])
        err_shot = int(r["errors_led_shot"])
        drb_past = int(r["dribbled_past"])
        poss_lost = int(r["possession_lost"])
        recoveries = int(r["recoveries"])
        saves = int(r["saves"])
        act_gp = round(float(r["goals_prevented"]), 2)
        yc = int(r["yellow_cards"])
        rc = int(r["red_cards"])

        delta_rating = round(act_rating - exp_rating, 2) if act_rating > 0 else 0.0
        delta_xg = round(act_xg - exp_xg, 2)
        season_base_xg = round(base["xg_p90"] * min_factor, 3) if line != "GK" else 0.0
        two_stage_xg = (
            decompose_player_two_stage_delta(
                season_baseline_metric=season_base_xg,
                tactical_env_conditional_expected=exp_xg,
                actual_metric=act_xg,
            )
            if line != "GK"
            else None
        )
        delta_xa = round(act_xa - exp_xa, 2)
        act_gi = goals + assists
        exp_gi = round(exp_xg + exp_xa, 2)
        delta_gi = round(act_gi - exp_gi, 2)
        fin_delta = round(act_xgot - act_xg, 2)
        delta_def = round(act_def - exp_def, 1)
        delta_duel_pct = round(act_duel_pct - base["duel_pct"], 1) if (act_duel_pct is not None and du_t >= 4) else None
        delta_gp = round(act_gp - exp_gp, 2) if line == "GK" else 0.0

        # Composite standardized score: positive = overperformed, negative = underperformed
        min_damp = min(1.0, (max(mins, 1) / 45.0) ** 0.5)
        if line == "GK":
            raw_score = delta_rating * 1.35 + delta_gp * 0.90 + 0.25 * obs_y_ath - 0.85 * err_shot - 0.85 * rc
        else:
            delta_chances = clamp(act_chances - exp_chances, -3.0, 5.0)
            raw_score = (
                delta_rating * 1.35
                + delta_gi * 0.40
                + 0.25 * (delta_xg + delta_xa)
                + 0.10 * delta_chances
                + 0.40 * fin_delta
                + 0.25 * obs_y_ath
                + (0.015 * delta_duel_pct if delta_duel_pct is not None else 0.0)
                - 0.65 * err_shot
                - 0.55 * bcm
                - 0.90 * rc
            )
        perf_score = round(clamp(raw_score * min_damp, -3.5, 3.5), 2)

        # Deterministic human-readable causal attribution (zero engineering jargon)
        pos_reasons: List[str] = []
        neg_reasons: List[str] = []

        fatigue_signal = (
            obs_y_ath <= -0.35
            or pre_quad in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE")
            or post_quad in ("Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")
            or (delta_rd is not None and delta_rd <= -3.5)
        )
        fresh_burst = obs_y_ath >= 0.60
        tact_suppressed = bool(
            two_stage_xg is not None
            and two_stage_xg["environment_tactical_delta"] <= -0.06
            and two_stage_xg["individual_execution_delta"] >= -0.10
        )

        if line == "GK":
            if act_gp >= 0.45:
                pos_reasons.append(f"门线扑救远超预期（完成{saves}次扑救，超额化解{act_gp:+.2f}球）")
            elif act_gp <= -0.45:
                neg_reasons.append(f"门线扑救状态偏紧，未能化解对手高危射正（拯救{act_gp:+.2f}球）")
            elif delta_rating >= 0.20:
                pos_reasons.append("全场门线处理沉稳、防守指挥到位，力保防线稳固")
        else:
            # 1) Finishing & scoring
            if goals > 0 and (goals - act_xg >= 0.35 or fin_delta >= 0.30):
                pos_reasons.append(f"门前终结能力远超预期（仅凭{act_xg:.2f}预期进球便斩获{goals}球）")
            elif goals > 0:
                pos_reasons.append(f"门前把握机会果断，成功将机会兑现为{goals}粒进球")

            # 2) Creativity
            if assists > 0 or (delta_xa >= 0.14 or act_chances >= max(3, exp_chances + 1.5)):
                if assists > 0:
                    pos_reasons.append(f"前场组织串联亮眼（送出{assists}次助攻、创造{act_chances}次机会）")
                elif line == "DEF":
                    pos_reasons.append(f"后场出球与前插助攻超出预期（贡献{act_xa:.2f}预期助攻）")
                else:
                    pos_reasons.append(f"前场创造力活跃（送出{act_chances}次关键传球，预期助攻{act_xa:.2f}）")

            # 3) Cold finishing / starved attack (explicitly separating tactical compression vs fatigue/personal dip)
            if bcm >= 1:
                fat_tail = "，且场上跑动掉速显示体能消耗影响了临门一脚稳定性" if fatigue_signal else ""
                neg_reasons.append(f"门前终结效率远低于预期（错失{bcm}次绝佳机会，{act_xg:.2f}预期进球颗粒无收{fat_tail}）")
            elif act_xg >= 0.50 and goals == 0:
                fat_tail = "，大概率受到连续出战体能下滑影响" if fatigue_signal else ""
                neg_reasons.append(f"门前终结哑火（拿到{act_xg:.2f}预期进球却未能破门{fat_tail}）")
            elif delta_xg <= -0.25 and exp_xg >= 0.30:
                if fatigue_signal:
                    neg_reasons.append(
                        f"锋线存在感与终结威胁远低于预期（预期进球仅{act_xg:.2f}，大幅低于本场预期{exp_xg:.2f}），"
                        f"且场上跑动与对抗明显掉速，大概率受到体能疲劳或状态下滑拖累"
                    )
                elif tact_suppressed:
                    neg_reasons.append(
                        f"进攻端拿球空间受整体战术对位压缩明显（预期进球仅{act_xg:.2f} vs 预期{exp_xg:.2f}），并非单纯个人状态失常"
                    )
                else:
                    neg_reasons.append(
                        f"进攻端跑位与门前威胁明显低于常态（预期进球仅{act_xg:.2f} vs 预期{exp_xg:.2f}），在密集防守中缺乏有效破局手段"
                    )
            elif (exp_xg + exp_xa) >= 0.28 and (act_xg + act_xa) <= (exp_xg + exp_xa) * 0.25 and goals == 0 and assists == 0:
                fat_tail = "，且赛前即存在体能/状态低谷" if (pre_quad == "Q4_NON_LOAD_DECLINE" or fatigue_signal) else ""
                neg_reasons.append(f"攻防两端的推进与前插贡献明显不足（全场仅制造{act_xg + act_xa:.2f}预期进球+助攻{fat_tail}）")

            # 4) Duels & defense & passing composure
            if delta_duel_pct is not None and delta_duel_pct >= 12.0 and du_t >= 5:
                pos_reasons.append(f"身体对抗占据压倒性上风（对抗胜率{act_duel_pct:.0f}%，远高于常态{base['duel_pct']:.0f}%）")
            elif delta_duel_pct is not None and delta_duel_pct <= -12.0 and du_t >= 5:
                neg_reasons.append(f"身体对抗明显吃亏（胜率仅{act_duel_pct:.0f}%，远低于常态{base['duel_pct']:.0f}%），难以在贴身逼抢下拿稳球权")

            if act_def >= exp_def + 1.2 and act_def >= 4:
                pos_reasons.append(f"防线拦截与覆盖强悍（完成{act_def}次有效防守、{recoveries}次夺回球权）")
            elif line == "DEF" and delta_rating >= 0.35 and err_shot == 0 and drb_past <= 1:
                pass_txt = f"且后场出球极其稳健（传球成功率{act_pass_acc:.0f}%）" if (act_pass_acc is not None and act_pass_acc >= 86.0) else "且防守选位与协防扎实"
                pos_reasons.append(f"防守端稳如磐石、零致命失误，{pass_txt}")

            if drb_past >= 3:
                neg_reasons.append(f"一对一防守屡屡失位（全场被对手过掉{drb_past}次）")
            if poss_lost >= 16 and (act_pass_acc is not None and act_pass_acc < base["pass_acc"] - 6.0):
                neg_reasons.append(f"持球出球稳定性下滑（丢球权{poss_lost}次，传球成功率跌至{act_pass_acc:.0f}%）")

        if err_shot >= 1:
            neg_reasons.append(f"出现{err_shot}次致命失误直接送给对手射门机会")
        if rc >= 1:
            neg_reasons.append("染红离场造成球队减员代价")
        if inj_out:
            neg_reasons.append(f"第{sub_off}分钟伤退离场中断场上节奏")
        if (not is_starter) and mins <= 35 and (goals + assists >= 1 or perf_score >= 0.65):
            if fresh_burst:
                pos_reasons.append(f"第{sub_on}分钟替补奇兵登场，充沛体能与高强度冲击直接改写战局")
            else:
                pos_reasons.append(f"第{sub_on}分钟替补登场即刻见效，高效改变前场节奏")
        elif fresh_burst and line != "GK":
            pos_reasons.append("场上体能充沛、跑动与对抗活力拉满")

        # Add fatigue note only if not already embedded in a negative reason above
        has_fat_already = any(("疲劳" in x or "体能" in x or "低谷" in x or "伤退" in x) for x in neg_reasons)
        if (not has_fat_already) and obs_y_ath <= -0.35 and line != "GK":
            if pre_quad in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE"):
                neg_reasons.append("赛前累积的体能负荷隐患在本场兑现，跑动与对抗明显掉速")
            elif pre_quad == "Q4_NON_LOAD_DECLINE" or post_quad == "Q4_NON_LOAD_DECLINE":
                neg_reasons.append("近期状态走低且本场跑动覆盖偏软，可能受隐性疲劳或状态起伏影响")
            else:
                neg_reasons.append("比赛中段后跑动覆盖与对抗强度明显下滑，疑似体能消耗过大")

        has_major_event = (goals + assists >= 1) or err_shot >= 1 or rc >= 1 or bcm >= 1 or inj_out
        evaluated = (mins >= 15) or has_major_event

        if evaluated and perf_score >= 0.45 and not (bcm >= 1 and goals == 0 and fin_delta <= -0.35):
            status = "OVERPERFORMED"
            causes = pos_reasons or [f"整体攻防发挥超出常态水准（评分{act_rating:.1f}高于赛前预期{exp_rating:.1f}）"]
        elif evaluated and perf_score <= -0.45 and not (delta_rating >= 0.0 and err_shot == 0 and bcm == 0 and rc == 0):
            status = "UNDERPERFORMED"
            causes = neg_reasons or [f"本场投入度与进攻参与不及个人常态（评分{act_rating:.1f}低于预期{exp_rating:.1f}）"]
        else:
            status = "ON_EXPECTATION"
            causes = pos_reasons[:1] + neg_reasons[:1] or ["整体发挥平稳，基本符合赛前预期"]

        # Concise tip tag for diverging bar chart
        if line == "GK":
            short_note = f"评{act_rating:.1f}(期{exp_rating:.1f}), 救{act_gp:+.2f}"
        elif goals > 0 or assists > 0:
            short_note = f"评{act_rating:.1f}(期{exp_rating:.1f}), {goals}G{assists}A"
        elif err_shot > 0:
            short_note = f"评{act_rating:.1f}, 失误{err_shot}次"
        elif bcm > 0:
            short_note = f"评{act_rating:.1f}, 错失{bcm}大机会"
        elif inj_out:
            short_note = f"评{act_rating:.1f}, {sub_off}m伤退"
        else:
            short_note = f"评{act_rating:.1f} vs 期{exp_rating:.1f}"

        all_rows.append({
            "player_id": pid,
            "player_name": pname,
            "line": line,
            "tactical_role": role,
            "is_starter": is_starter,
            "minutes_played": mins,
            "sub_on_min": sub_on,
            "sub_off_min": sub_off,
            "evaluated": evaluated,
            "baseline_source": base_src,
            "prior_mins": prior_mins,
            "exp_rating": exp_rating,
            "actual_rating": act_rating,
            "delta_rating": delta_rating,
            "goals": goals,
            "assists": assists,
            "exp_xg": exp_xg,
            "actual_xg": act_xg,
            "delta_xg": delta_xg,
            "two_stage_xg_delta": two_stage_xg,
            "actual_xgot": act_xgot,
            "finishing_delta": fin_delta,
            "exp_xa": exp_xa,
            "actual_xa": act_xa,
            "delta_xa": delta_xa,
            "exp_chances": exp_chances,
            "actual_chances": act_chances,
            "exp_def_actions": exp_def,
            "actual_def_actions": act_def,
            "delta_def_actions": delta_def,
            "base_duel_pct": base["duel_pct"],
            "actual_duel_pct": act_duel_pct,
            "delta_duel_pct": delta_duel_pct,
            "duels_total": du_t,
            "actual_pass_acc": act_pass_acc,
            "big_chances_missed": bcm,
            "errors_led_shot": err_shot,
            "dribbled_past": drb_past,
            "possession_lost": poss_lost,
            "recoveries": recoveries,
            "saves": saves,
            "exp_goals_prevented": exp_gp,
            "actual_goals_prevented": act_gp,
            "yellow_cards": yc,
            "red_cards": rc,
            "injured_sub_out": inj_out,
            "pre_readiness": pre_rd,
            "post_readiness": post_rd,
            "observed_y_ath": round(obs_y_ath, 2),
            "quadrant_shift": quad_shift,
            "perf_vs_exp_score": perf_score,
            "status": status,
            "causes": causes,
            "short_note": short_note,
        })

    overperformers = sorted(
        [x for x in all_rows if x["status"] == "OVERPERFORMED"],
        key=lambda x: (-x["perf_vs_exp_score"], -x["actual_rating"]),
    )
    underperformers = sorted(
        [x for x in all_rows if x["status"] == "UNDERPERFORMED"],
        key=lambda x: (x["perf_vs_exp_score"], x["actual_rating"]),
    )
    on_expectation = [x for x in all_rows if x["status"] == "ON_EXPECTATION"]

    # MVP selection (highest combined match rating + perf_vs_exp_score among >= 20m or decisive G+A players)
    mvp_pool = [x for x in all_rows if x["minutes_played"] >= 20 or (x["goals"] + x["assists"] >= 1)] or all_rows
    mvp = max(mvp_pool, key=lambda x: (x["actual_rating"] + 0.35 * x["perf_vs_exp_score"], x["goals"] + x["assists"]))

    # Opponent match players (if available in opponent_conn / corpus_conn / team_conn)
    opp_id = int((review_core.get("match_info") or {}).get("opponent_id", 0))
    opp_players_summary = _extract_opponent_match_players(mid, opp_id, team_conn=conn, corpus_conn=corpus_conn, opponent_conn=opponent_conn)

    # Diverging chart dataset (evaluated players sorted high -> low)
    chart_rows = sorted(
        [x for x in all_rows if x["evaluated"]],
        key=lambda x: (-x["perf_vs_exp_score"], -x["actual_rating"]),
    )

    return {
        "available": True,
        "match_scaling_used": {
            "attack_scale": round(att_scale, 3),
            "defense_scale": round(def_scale, 3),
            "prior_smoothed_npxg_for": round(prior_npxg_f, 3),
            "prior_smoothed_npxg_against": round(prior_npxg_a, 3),
        },
        "mvp": mvp,
        "overperformers": overperformers,
        "underperformers": underperformers,
        "on_expectation": on_expectation,
        "all_players": sorted(all_rows, key=lambda x: (-int(x["is_starter"]), -x["minutes_played"], -x["actual_rating"])),
        "chart_rows": chart_rows,
        "opponent_match_players": opp_players_summary,
    }


def _extract_opponent_match_players(
    match_id: int,
    opp_id: int,
    team_conn,
    corpus_conn=None,
    opponent_conn=None,
) -> Dict[str, Any]:
    if opp_id <= 0:
        return {"available": False, "top_performers": [], "weak_links": [], "formation": None}
    for conn in (opponent_conn, corpus_conn, team_conn):
        if conn is None:
            continue
        try:
            df = StorageFacade(conn).players.get_match_players(match_id, team_id=opp_id, only_played=True)
            if df.empty:
                continue
            forms = [str(f).strip() for f in df[df["is_starter"] == True]["formation"].dropna().tolist() if str(f).strip()]  # noqa: E712
            form = Counter(forms).most_common(1)[0][0] if forms else None
            rows = []
            for _, r in df.iterrows():
                rows.append({
                    "player_name": str(r["player_name"]),
                    "line": str(r["position_line"] or "MID"),
                    "tactical_role": str(r["tactical_role"] or ""),
                    "minutes_played": int(r["minutes_played"]),
                    "rating": round(float(r["rating"]), 2),
                    "goals": int(r["goals"]),
                    "assists": int(r["assists"]),
                    "xg": round(float(r["xg"]), 2),
                    "xa": round(float(r["xa"]), 2),
                    "chances_created": int(r["chances_created"]),
                    "saves": int(r["saves"]),
                    "goals_prevented": round(float(r["goals_prevented"]), 2),
                    "errors_led_shot": int(r["errors_led_shot"]),
                    "big_chances_missed": int(r["big_chances_missed"]),
                })
            elig = [x for x in rows if x["minutes_played"] >= 20 and x["rating"] > 0] or rows
            top_p = sorted(elig, key=lambda x: (-x["rating"], -(x["goals"] + x["assists"])))[:3]
            weak_p = sorted(elig, key=lambda x: (x["rating"] - 0.6 * x["errors_led_shot"] - 0.3 * x["big_chances_missed"]))[:2]
            return {
                "available": True,
                "formation": form,
                "top_performers": top_p,
                "weak_links": weak_p,
            }
        except Exception:
            continue
    return {"available": False, "top_performers": [], "weak_links": [], "formation": None}
