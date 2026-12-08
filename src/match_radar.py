from datetime import datetime, timedelta
import math
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

# MECE 7-Axis Tactical & Match Radar Definition
# Every V2.1 team metric has an exclusive axis with fixed, transparent physical anchors.
MATCH_RADAR_AXES: List[Dict[str, Any]] = [
    {
        "key": "open_play_xg_for",
        "label_zh": "运动战进攻",
        "label_en": "Open-Play xG",
        "unit": "xG/场",
        "low": 0.0,
        "high": 2.4,
        "higher_is_better": True,
        "fmt": "{:.2f}",
    },
    {
        "key": "set_play_xg_diff",
        "label_zh": "定位球净威",
        "label_en": "Set-Play Diff",
        "unit": "xG差",
        "low": -0.6,
        "high": 0.6,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
    {
        "key": "finishing_edge",
        "label_zh": "纯射术质量",
        "label_en": "xGOT - xG",
        "unit": "xGOT-xG",
        "low": -0.8,
        "high": 0.8,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
    {
        "key": "half_pitch_tilt",
        "label_zh": "阵地控制",
        "label_en": "Half-Pitch Tilt",
        "unit": "占比",
        "low": 0.25,
        "high": 0.75,
        "higher_is_better": True,
        "fmt": "{:.1%}",
    },
    {
        "key": "proxy_ppda",
        "label_zh": "高位压迫",
        "label_en": "Press (inv PPDA)",
        "unit": "PPDA(低优)",
        "low": 4.0,
        "high": 18.0,
        "higher_is_better": False,
        "fmt": "{:.2f}",
    },
    {
        "key": "npxg_against",
        "label_zh": "防线抑制",
        "label_en": "Def (inv NPxGA)",
        "unit": "NPxGA(低优)",
        "low": 0.0,
        "high": 2.4,
        "higher_is_better": False,
        "fmt": "{:.2f}",
    },
    {
        "key": "gk_goals_prevented",
        "label_zh": "门将兜底",
        "label_en": "GK Prevented",
        "unit": "球",
        "low": -1.0,
        "high": 1.0,
        "higher_is_better": True,
        "fmt": "{:+.2f}",
    },
]

FIVE_CHANNEL_AXES: List[Dict[str, str]] = [
    {"key": "Left_Wing", "label_zh": "左路边线", "label_en": "Left Wing"},
    {"key": "Left_HalfSpace", "label_zh": "左肋部", "label_en": "Left Half-Space"},
    {"key": "Center", "label_zh": "中路腹地", "label_en": "Center"},
    {"key": "Right_HalfSpace", "label_zh": "右肋部", "label_en": "Right Half-Space"},
    {"key": "Right_Wing", "label_zh": "右路边线", "label_en": "Right Wing"},
]

OUTFIELD_PLAYER_AXES: List[Dict[str, Any]] = [
    {"key": "finishing", "label_zh": "终结效率", "label_en": "Finishing"},
    {"key": "creation", "label_zh": "机会创造", "label_en": "Creation"},
    {"key": "progression", "label_zh": "传导推进", "label_en": "Progression"},
    {"key": "off_duel", "label_zh": "进攻对抗", "label_en": "Off. Duels"},
    {"key": "def_duel", "label_zh": "防守对抗", "label_en": "Def. Duels"},
    {"key": "aerial_pivot", "label_zh": "空中支点", "label_en": "Aerial/Pivot"},
    {"key": "physical", "label_zh": "体能强度", "label_en": "Physical"},
    {"key": "health", "label_zh": "健康出勤", "label_en": "Availability"},
    {"key": "stability_impact", "label_zh": "稳定影响", "label_en": "Stability"},
]

GK_PLAYER_AXES: List[Dict[str, Any]] = [
    {"key": "gk_shot_stopping", "label_zh": "扑救兜底", "label_en": "Goals Prevented"},
    {"key": "pass_accuracy", "label_zh": "出球精度", "label_en": "Pass Acc"},
    {"key": "progression", "label_zh": "推进长传", "label_en": "Progression"},
    {"key": "health", "label_zh": "健康出勤", "label_en": "Availability"},
    {"key": "rating", "label_zh": "综合评分", "label_en": "Rating"},
    {"key": "stability", "label_zh": "发挥稳定", "label_en": "Consistency"},
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def normalize_axis(val: float, low: float, high: float, higher_is_better: bool = True) -> float:
    if math.isclose(high, low):
        return 50.0
    ratio = (float(val) - low) / (high - low)
    if not higher_is_better:
        ratio = 1.0 - ratio
    return round(_clamp(ratio * 100.0, 0.0, 100.0), 1)


def normalize_match_vector(raw: Dict[str, float]) -> List[float]:
    return [
        normalize_axis(raw.get(ax["key"], 0.0), ax["low"], ax["high"], ax["higher_is_better"])
        for ax in MATCH_RADAR_AXES
    ]


def _gs_weight(goal_diff: int) -> float:
    ad = abs(int(goal_diff))
    return 1.0 if ad <= 1 else (0.7 if ad == 2 else 0.3)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _load_opponent_map(conn) -> Dict[int, Dict[str, Any]]:
    df_opp = conn.execute("SELECT * FROM dim_opponent_baselines").df()
    if df_opp.empty:
        return {}
    return {
        int(r["team_id"]): {
            "team_name": str(r["team_name"]),
            "matches_played": int(r["matches_played"]),
            "xg_for": float(r["smoothed_xg_for_pm"]),
            "xg_against": float(r["smoothed_xg_against_pm"]),
        }
        for _, r in df_opp.iterrows()
    }


def _compute_baseline_from_matches(valid_m: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Bayesian-smoothed team baseline on the 7 MECE match radar axes."""
    k = float(cfg["bayesian_k"])
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])
    n = len(valid_m)

    if n == 0:
        raw = {
            "open_play_xg_for": round(p_for * 0.78, 3),
            "set_play_xg_diff": 0.0,
            "finishing_edge": 0.0,
            "half_pitch_tilt": 0.50,
            "proxy_ppda": 11.0,
            "npxg_against": round(p_ag, 3),
            "gk_goals_prevented": 0.0,
        }
        return {
            "sample_matches": 0,
            "smoothed_npxg_for": round(p_for, 3),
            "smoothed_npxg_against": round(p_ag, 3),
            "open_play_share": 0.78,
            "set_play_xg_for_pm": round(p_for * 0.22, 3),
            "set_play_xg_against_pm": round(p_ag * 0.22, 3),
            "raw_metrics": raw,
            "scores": normalize_match_vector(raw),
        }

    mean_npxg = float(valid_m["npxg_for"].mean())
    mean_npxga = float(valid_m["npxg_against"].mean())
    sm_npxg = (n * mean_npxg + k * p_for) / (n + k)
    sm_npxga = (n * mean_npxga + k * p_ag) / (n + k)

    total_npxg = max(float(valid_m["npxg_for"].sum()), 1e-6)
    op_share = _clamp(float(valid_m["open_play_xg_for"].sum()) / total_npxg, 0.45, 0.95)

    sm_open_play_for = (n * float(valid_m["open_play_xg_for"].mean()) + k * (p_for * op_share)) / (n + k)
    mean_sp_for = float(valid_m["set_play_xg_for"].mean())
    mean_sp_ag = float(valid_m["set_play_xg_against"].mean())
    sm_sp_diff = (n * (mean_sp_for - mean_sp_ag)) / (n + k)

    mean_fin = float((valid_m["xgot_for"] - valid_m["xg_for"]).mean())
    mean_gk = float((valid_m["xgot_against"] - valid_m["goals_against"]).mean())

    tilts = valid_m["opp_half_passes_for"] / (valid_m["opp_half_passes_for"] + valid_m["opp_half_passes_against"]).clip(lower=1)
    ppdas = valid_m["own_half_passes_against"] / valid_m["def_actions_for"].clip(lower=1)
    mean_tilt = float(tilts.mean())
    mean_ppda = float(ppdas.mean())

    raw = {
        "open_play_xg_for": round(sm_open_play_for, 3),
        "set_play_xg_diff": round(sm_sp_diff, 3),
        "finishing_edge": round(mean_fin, 3),
        "half_pitch_tilt": round(mean_tilt, 3),
        "proxy_ppda": round(mean_ppda, 2),
        "npxg_against": round(sm_npxga, 3),
        "gk_goals_prevented": round(mean_gk, 3),
    }
    return {
        "sample_matches": int(n),
        "smoothed_npxg_for": round(sm_npxg, 3),
        "smoothed_npxg_against": round(sm_npxga, 3),
        "open_play_share": round(op_share, 3),
        "set_play_xg_for_pm": round(mean_sp_for, 3),
        "set_play_xg_against_pm": round(mean_sp_ag, 3),
        "raw_metrics": raw,
        "scores": normalize_match_vector(raw),
    }


def _compute_fatigue_multipliers(
    rest_hours: Optional[float],
    rest_diff_hours: Optional[float],
    travel_km_7d: float,
    prev_et: bool,
    prev_red_mins: int,
    prev_low_poss: bool,
    ml_bridge: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Deterministic Engine-2 macro schedule fatigue factors + optional Engine-2.5 orthogonal individual
    athletic readiness bridge (zero double-counting with V2.1 schedule; GK exempted from outfield drag).
    When ml_bridge is None/unavailable, outputs match V2.2 bit-for-bit.
    """
    delta = 0.0
    v21_reasons: List[str] = []

    if rest_hours is not None and rest_hours < 72.0:
        delta -= 0.06
        v21_reasons.append(f"休整<72h红区({rest_hours:.1f}h: -6%)")
    elif rest_hours is not None and rest_hours >= 144.0:
        delta += 0.02
        v21_reasons.append(f"充沛休整({rest_hours:.1f}h: +2%)")

    if rest_diff_hours is not None:
        rd_adj = _clamp(rest_diff_hours / 120.0, -0.05, 0.05)
        if abs(rd_adj) >= 0.005:
            delta += rd_adj
            v21_reasons.append(f"相对休息差({rest_diff_hours:+.1f}h: {rd_adj:+.1%})")

    if travel_km_7d >= 1000.0:
        delta -= 0.03
        v21_reasons.append(f"7日远征({travel_km_7d:.0f}km: -3%)")
    elif travel_km_7d >= 500.0:
        delta -= 0.015
        v21_reasons.append(f"7日客场航程({travel_km_7d:.0f}km: -1.5%)")

    if prev_et:
        delta -= 0.06
        v21_reasons.append("上场120分钟加时(-6%)")
    if prev_red_mins >= 20:
        delta -= 0.04
        v21_reasons.append(f"上场少打一人{prev_red_mins}分钟(-4%)")
    if prev_low_poss:
        delta -= 0.04
        v21_reasons.append("上场低控球(<38%)折返消耗(-4%)")

    v21_att = round(_clamp(1.0 + delta, 0.80, 1.08), 3)
    v21_def = round(_clamp(1.0 - delta, 0.92, 1.20), 3)
    v21_ppda = round(_clamp(1.0 - delta * 1.5, 0.88, 1.25), 3)

    if isinstance(ml_bridge, dict) and ml_bridge.get("available"):
        od = ml_bridge.get("orthogonal_deltas", {})
        ml_att = float(od.get("ml_attack_delta", 0.0))
        ml_def = float(od.get("ml_defense_delta", 0.0))
        ml_prs = float(od.get("ml_press_delta", 0.0))
        ml_gk = float(od.get("ml_gk_delta", 0.0))
        ml_reasons = list(ml_bridge.get("ml_reasons", []))

        att_mult = round(_clamp(1.0 + delta + ml_att, 0.78, 1.08), 3)
        def_concede_mult = round(_clamp(1.0 - delta - ml_def, 0.92, 1.24), 3)
        ppda_mult = round(_clamp(1.0 - delta * 1.5 - ml_prs * 1.5, 0.86, 1.28), 3)
        combined_delta = round(delta + 0.5 * (ml_att + ml_def), 4)
        all_reasons = (v21_reasons if v21_reasons else ["V2.1赛程负荷平稳"]) + ml_reasons
        return {
            "net_delta": combined_delta,
            "v21_schedule_delta": round(delta, 4),
            "v21_multipliers": {
                "attack_multiplier": v21_att,
                "defense_concede_multiplier": v21_def,
                "ppda_multiplier": v21_ppda,
            },
            "ml_bridge_applied": True,
            "ml_orthogonal_deltas": {
                "ml_attack_delta": round(ml_att, 4),
                "ml_defense_delta": round(ml_def, 4),
                "ml_press_delta": round(ml_prs, 4),
                "ml_gk_delta": round(ml_gk, 4),
            },
            "attack_multiplier": att_mult,
            "defense_concede_multiplier": def_concede_mult,
            "ppda_multiplier": ppda_mult,
            "v21_reasons": v21_reasons if v21_reasons else ["V2.1赛程负荷平稳"],
            "ml_reasons": ml_reasons,
            "reasons": all_reasons,
        }

    return {
        "net_delta": round(delta, 4),
        "v21_schedule_delta": round(delta, 4),
        "v21_multipliers": {
            "attack_multiplier": v21_att,
            "defense_concede_multiplier": v21_def,
            "ppda_multiplier": v21_ppda,
        },
        "ml_bridge_applied": False,
        "ml_orthogonal_deltas": {
            "ml_attack_delta": 0.0,
            "ml_defense_delta": 0.0,
            "ml_press_delta": 0.0,
            "ml_gk_delta": 0.0,
        },
        "attack_multiplier": v21_att,
        "defense_concede_multiplier": v21_def,
        "ppda_multiplier": v21_ppda,
        "v21_reasons": v21_reasons if v21_reasons else ["体能状态平稳(无额外折损)"],
        "ml_reasons": [],
        "reasons": v21_reasons if v21_reasons else ["体能状态平稳(无额外折损)"],
    }


def _compute_match_expectation(
    baseline: Dict[str, Any],
    opp_info: Optional[Dict[str, Any]],
    is_home: bool,
    fatigue: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute deterministic Pre-Match Expected Values on all 7 MECE radar axes."""
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])

    if opp_info:
        opp_xg_f = float(opp_info["xg_for"])
        opp_xg_a = float(opp_info["xg_against"])
        opp_source = f"dim_opponent_baselines (n={opp_info['matches_played']})"
    else:
        opp_xg_f, opp_xg_a = p_for, p_ag
        opp_source = "league_prior_fallback"

    venue_att = 0.08 if is_home else -0.08
    venue_def = 0.08 if is_home else -0.08
    venue_tilt = 0.03 if is_home else -0.03

    f_att = fatigue["attack_multiplier"]
    f_def = fatigue["defense_concede_multiplier"]
    f_ppda = fatigue["ppda_multiplier"]
    net_delta = fatigue["net_delta"]
    ml_gk_delta = float(fatigue.get("ml_orthogonal_deltas", {}).get("ml_gk_delta", 0.0))

    b_raw = baseline["raw_metrics"]
    op_share = float(baseline["open_play_share"])

    # Expected total NPxG For & Against
    exp_npxg_for = max(0.15, (baseline["smoothed_npxg_for"] + (opp_xg_a - p_ag) + venue_att) * f_att)
    exp_npxg_against = max(0.15, (baseline["smoothed_npxg_against"] + (opp_xg_f - p_for) - venue_def) * f_def)

    exp_open_play_for = max(0.10, exp_npxg_for * op_share)
    exp_set_play_diff = _clamp(b_raw["set_play_xg_diff"] + 0.25 * (opp_xg_a - opp_xg_f), -0.6, 0.6)
    # Single-match finishing & GK skill regressed 50% toward 0 for realistic expectation
    exp_finishing = round(0.5 * b_raw["finishing_edge"], 3)
    exp_gk_prev = round(_clamp(0.5 * b_raw["gk_goals_prevented"] + ml_gk_delta, -1.0, 1.0), 3)
    exp_tilt = _clamp(b_raw["half_pitch_tilt"] + 0.08 * (opp_xg_a - opp_xg_f) + venue_tilt + 0.03 * net_delta, 0.25, 0.78)
    exp_ppda = _clamp(b_raw["proxy_ppda"] * f_ppda, 4.0, 20.0)

    exp_raw = {
        "open_play_xg_for": round(exp_open_play_for, 3),
        "set_play_xg_diff": round(exp_set_play_diff, 3),
        "finishing_edge": exp_finishing,
        "half_pitch_tilt": round(exp_tilt, 3),
        "proxy_ppda": round(exp_ppda, 2),
        "npxg_against": round(exp_npxg_against, 3),
        "gk_goals_prevented": exp_gk_prev,
    }

    return {
        "opponent_baseline": {
            "opp_smoothed_xg_for": round(opp_xg_f, 3),
            "opp_smoothed_xg_against": round(opp_xg_a, 3),
            "source": opp_source,
        },
        "venue_effect": {"is_home": is_home, "att_shift": venue_att, "def_shift": venue_def, "tilt_shift": venue_tilt},
        "fatigue_adjustment": fatigue,
        "headline": {
            "expected_npxg_for": round(exp_npxg_for, 2),
            "expected_npxg_against": round(exp_npxg_against, 2),
            "expected_net_npxg": round(exp_npxg_for - exp_npxg_against, 2),
        },
        "raw_metrics": exp_raw,
        "scores": normalize_match_vector(exp_raw),
    }


def build_pre_match_preview(
    conn,
    cfg: Dict[str, Any],
    engine2: Dict[str, Any],
    opponent_name_override: Optional[str] = None,
    is_home_override: Optional[bool] = None,
    engine2_ml: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build Pre-Match Preview radar & MECE detail table showing Season Baseline vs Match Expected Value."""
    tid = cfg["fotmob_team_id"]
    df_m = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc ASC", [tid]).df()
    df_up = conn.execute("SELECT * FROM meta_upcoming_fixture WHERE team_id = ?", [tid]).df()
    opp_map = _load_opponent_map(conn)

    valid_m = df_m[df_m["imputed_flag"] == 0].copy() if not df_m.empty else pd.DataFrame()
    baseline = _compute_baseline_from_matches(valid_m, cfg)

    opp_id: Optional[int] = None
    opp_name = opponent_name_override
    competition = "Unknown"
    kickoff_utc_str = None
    is_home = True if is_home_override is None else bool(is_home_override)

    if opponent_name_override is None and not df_up.empty:
        u = df_up.iloc[0]
        opp_id = int(u["next_opponent_id"]) if pd.notna(u["next_opponent_id"]) else None
        opp_name = str(u["next_opponent_name"])
        competition = str(u["next_competition"])
        kickoff_utc_str = u["next_kickoff_utc"].to_pydatetime().isoformat() if pd.notna(u["next_kickoff_utc"]) else None
        is_home = bool(u["next_is_home"]) if is_home_override is None else bool(is_home_override)

    if not opp_name:
        return {
            "available": False,
            "reason": "未找到下轮赛程记录（meta_upcoming_fixture为空），可使用 --opponent 参数指定对手生成赛前期望雷达图。",
            "axes": MATCH_RADAR_AXES,
            "season_baseline": baseline,
        }

    # Resolve opponent baseline by ID first, then case-insensitive name match
    opp_info = opp_map.get(opp_id) if opp_id else None
    if opp_info is None:
        low_target = opp_name.strip().lower()
        for info in opp_map.values():
            if info["team_name"].strip().lower() == low_target or low_target in info["team_name"].strip().lower():
                opp_info = info
                break

    up_sched = engine2.get("upcoming_schedule", {}) if isinstance(engine2, dict) else {}
    drain = engine2.get("prev_match_drain", {}) if isinstance(engine2, dict) else {}
    rest_hours = up_sched.get("rest_hours_before_next_match", up_sched.get("rest_hours_since_last_match"))
    rest_diff = up_sched.get("rest_diff_vs_opponent_hours")
    travel_km = float(engine2.get("travel_km_last_7d", 0.0)) if isinstance(engine2, dict) else 0.0

    ml_bridge: Optional[Dict[str, Any]] = None
    if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
        ml_bridge = engine2_ml.get("squad_readiness_bridge")
        if not isinstance(ml_bridge, dict) or not ml_bridge.get("available"):
            from src.engine2_ml_readiness import summarize_squad_readiness_for_match
            ml_bridge = summarize_squad_readiness_for_match(engine2_ml)

    fatigue = _compute_fatigue_multipliers(
        rest_hours=rest_hours,
        rest_diff_hours=rest_diff,
        travel_km_7d=travel_km,
        prev_et=bool(drain.get("extra_time_120m", False)),
        prev_red_mins=int(drain.get("played_down_a_man_mins", 0)),
        prev_low_poss=bool(drain.get("low_possession_exhaustion", False)),
        ml_bridge=ml_bridge,
    )
    expected = _compute_match_expectation(baseline, opp_info, is_home, fatigue, cfg)

    table_rows = []
    for i, ax in enumerate(MATCH_RADAR_AXES):
        k_ax = ax["key"]
        b_val = baseline["raw_metrics"][k_ax]
        e_val = expected["raw_metrics"][k_ax]
        delta_val = round(e_val - b_val, 3)
        table_rows.append({
            "axis_key": k_ax,
            "axis_zh": ax["label_zh"],
            "axis_en": ax["label_en"],
            "unit": ax["unit"],
            "higher_is_better": ax["higher_is_better"],
            "baseline_raw": b_val,
            "baseline_score": baseline["scores"][i],
            "expected_raw": e_val,
            "expected_score": expected["scores"][i],
            "delta_raw": delta_val,
            "delta_score": round(expected["scores"][i] - baseline["scores"][i], 1),
        })

    return {
        "available": True,
        "mode": "pre_match_preview",
        "fixture": {
            "opponent": opp_name,
            "opponent_id": opp_id,
            "competition": competition,
            "kickoff_utc": kickoff_utc_str,
            "is_home": is_home,
            "venue_label": "主场" if is_home else "客场",
        },
        "axes": MATCH_RADAR_AXES,
        "season_baseline": baseline,
        "match_expected": expected,
        "pre_match_readiness_context": ml_bridge if (isinstance(ml_bridge, dict) and ml_bridge.get("available")) else None,
        "comparison_table": table_rows,
        "radar_series": [
            {"name": "球队赛季基准 (Season Baseline)", "values": baseline["scores"], "style": "baseline"},
            {"name": "本场期望值 (Match Expected)", "values": expected["scores"], "style": "expected"},
        ],
    }


def build_post_match_review(
    conn,
    cfg: Dict[str, Any],
    match_id: Optional[int] = None,
    physical_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build Post-Match Review radar & MECE detail table displaying:
      1) Pre-Match Expected (reconstructed strictly from prior matches, zero leakage)
      2) Match Actual (Raw observed performance of this match)
      3) Post-Match Adjusted (Denoised true performance after Opponent Strength, 11v11/Red Card,
         Game-State weighting, Engine-2 + Engine-2.5 Fatigue context, and single-game variance filtering)
      + Post-Match Updated Season Bayesian Baseline delta & optional Player Physical Audit.
    """
    tid = cfg["fotmob_team_id"]
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])

    df_m = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc ASC", [tid]).df()
    if df_m.empty:
        return {"available": False, "reason": "暂无完赛数据，请先执行 sync。", "axes": MATCH_RADAR_AXES}

    if match_id is not None:
        sel = df_m[df_m["match_id"] == int(match_id)]
        if sel.empty:
            return {"available": False, "reason": f"未在数据库中找到 match_id={match_id}", "axes": MATCH_RADAR_AXES}
        m_idx = sel.index[0]
    else:
        m_idx = df_m.index[-1]

    row = df_m.loc[m_idx]
    mid = int(row["match_id"])
    m_ko = row["kickoff_utc"].to_pydatetime()
    opp_id = int(row["opponent_id"])
    opp_name = str(row["opponent_name"])
    is_home = bool(row["is_home"])
    total_mins = max(int(row["total_mins"]), 1)
    close_ratio = _clamp(float(row["close_game_mins"]) / total_mins, 0.0, 1.0)
    red_for = int(row["red_card_mins_for"])
    red_ag = int(row["red_card_mins_against"])
    imputed_flag = int(row["imputed_flag"])

    # Strictly prior matches (no leakage)
    prior_all = df_m[df_m["kickoff_utc"] < row["kickoff_utc"]].copy()
    prior_valid = prior_all[prior_all["imputed_flag"] == 0].copy()
    post_valid = df_m[(df_m["kickoff_utc"] <= row["kickoff_utc"]) & (df_m["imputed_flag"] == 0)].copy()

    prior_baseline = _compute_baseline_from_matches(prior_valid, cfg)
    post_baseline = _compute_baseline_from_matches(post_valid, cfg)

    opp_map = _load_opponent_map(conn)
    opp_info = opp_map.get(opp_id)
    opp_xg_f = float(opp_info["xg_for"]) if opp_info else p_for
    opp_xg_a = float(opp_info["xg_against"]) if opp_info else p_ag

    # Reconstruct Engine-2 pre-match fatigue state as of m_ko (strictly prior matches)
    rest_hours = None
    prev_et = False
    prev_red = 0
    prev_low_poss = False
    travel_km_7d = 0.0
    if not prior_all.empty:
        prev_row = prior_all.iloc[-1]
        prev_ko = prev_row["kickoff_utc"].to_pydatetime()
        rest_hours = round((m_ko - prev_ko).total_seconds() / 3600.0, 1)
        prev_et = bool(prev_row["is_extra_time"])
        prev_red = int(prev_row["red_card_mins_for"])
        prev_low_poss = bool(float(prev_row["possession_pct"]) < 38.0)

        home_lat, home_lon = cfg["home_stadium"]["lat"], cfg["home_stadium"]["lon"]
        coords = cfg.get("stadium_coords", {})
        m7 = prior_all[prior_all["kickoff_utc"] >= (m_ko - timedelta(days=7))]
        for _, r7 in m7.iterrows():
            if not r7["is_home"]:
                olat, olon = coords.get(r7["opponent_name"], [home_lat, home_lon])
                travel_km_7d += 2.0 * _haversine_km(home_lat, home_lon, olat, olon)

    pre_ml_bridge = None
    if isinstance(physical_audit, dict) and physical_audit.get("available"):
        pb = physical_audit.get("pre_match_squad_bridge")
        if isinstance(pb, dict) and pb.get("available"):
            pre_ml_bridge = pb

    pre_fatigue = _compute_fatigue_multipliers(
        rest_hours=rest_hours,
        rest_diff_hours=None,
        travel_km_7d=travel_km_7d,
        prev_et=prev_et,
        prev_red_mins=prev_red,
        prev_low_poss=prev_low_poss,
        ml_bridge=pre_ml_bridge,
    )
    pre_expected = _compute_match_expectation(prior_baseline, opp_info, is_home, pre_fatigue, cfg)

    # 1) Match Actual (Raw)
    if imputed_flag == 0:
        act_op_for = float(row["open_play_xg_for"])
        act_sp_diff = float(row["set_play_xg_for"]) - float(row["set_play_xg_against"])
        act_fin = float(row["xgot_for"]) - float(row["xg_for"])
        act_tilt = float(row["opp_half_passes_for"]) / max(int(row["opp_half_passes_for"]) + int(row["opp_half_passes_against"]), 1)
        act_ppda = float(row["own_half_passes_against"]) / max(int(row["def_actions_for"]), 1)
        act_npxg_for = float(row["npxg_for"])
        act_npxga = float(row["npxg_against"])
        act_gk_prev = float(row["xgot_against"]) - float(row["goals_against"])
    else:
        # Imputed low-tier cup fallback from prior 10 valid matches median
        hist10 = prior_valid.tail(10)
        act_op_for = float(hist10["open_play_xg_for"].median()) if not hist10.empty else prior_baseline["raw_metrics"]["open_play_xg_for"]
        act_sp_diff = float((hist10["set_play_xg_for"] - hist10["set_play_xg_against"]).median()) if not hist10.empty else 0.0
        act_fin = 0.0
        act_tilt = float((hist10["opp_half_passes_for"] / (hist10["opp_half_passes_for"] + hist10["opp_half_passes_against"]).clip(lower=1)).median()) if not hist10.empty else 0.5
        act_ppda = float((hist10["own_half_passes_against"] / hist10["def_actions_for"].clip(lower=1)).median()) if not hist10.empty else 10.0
        act_npxg_for = float(hist10["npxg_for"].median()) if not hist10.empty else prior_baseline["smoothed_npxg_for"]
        act_npxga = float(hist10["npxg_against"].median()) if not hist10.empty else prior_baseline["smoothed_npxg_against"]
        act_gk_prev = 0.0

    actual_raw = {
        "open_play_xg_for": round(act_op_for, 3),
        "set_play_xg_diff": round(act_sp_diff, 3),
        "finishing_edge": round(act_fin, 3),
        "half_pitch_tilt": round(act_tilt, 3),
        "proxy_ppda": round(act_ppda, 2),
        "npxg_against": round(act_npxga, 3),
        "gk_goals_prevented": round(act_gk_prev, 3),
    }

    # 2) Post-Match Adjusted (Denoised True Performance)
    # Use shot-level 11v11 + game-state weights when shots are available
    df_s_m = conn.execute("SELECT * FROM fact_shot_events WHERE match_id = ?", [mid]).df()
    gs_scale_for = 1.0
    gs_scale_ag = 1.0
    gs_fin_raw = act_fin
    gs_gk_raw = act_gk_prev
    s11_shot_count = 0

    if not df_s_m.empty and imputed_flag == 0:
        s11 = df_s_m[(df_s_m["is_11v11"]) & (~df_s_m["is_penalty"])].copy()
        s11_shot_count = int(len(s11))
        if not s11.empty:
            s11["w"] = s11["goal_diff_at_shot"].apply(_gs_weight)
            # Effective 11v11 duration before first red card (if any)
            mins_11v11 = max(total_mins - max(red_for, red_ag), 15)
            time_norm = 90.0 / float(mins_11v11)

            fs = s11[s11["team_id"] == tid]
            ags = s11[s11["team_id"] != tid]

            raw_s_for = float(df_s_m[(df_s_m["team_id"] == tid) & (~df_s_m["is_penalty"])]["xg"].sum())
            raw_s_ag = float(df_s_m[(df_s_m["team_id"] != tid) & (~df_s_m["is_penalty"])]["xg"].sum())
            w_s_for = float((fs["xg"] * fs["w"]).sum()) * time_norm
            w_s_ag = float((ags["xg"] * ags["w"]).sum()) * time_norm

            if raw_s_for > 0.05:
                gs_scale_for = _clamp(w_s_for / raw_s_for, 0.55, 1.45)
            if raw_s_ag > 0.05:
                gs_scale_ag = _clamp(w_s_ag / raw_s_ag, 0.55, 1.45)

            gs_fin_raw = float(((fs["xgot"] - fs["xg"]) * fs["w"]).sum()) * min(time_norm, 1.35)
            gs_gk_raw = float(((ags["xgot"] - ags["is_goal"].astype(float)) * ags["w"]).sum()) * min(time_norm, 1.35)

    # Opponent-strength, 11v11/game-state, red-card, venue, and fatigue denoising adjustments
    venue_att = 0.08 if is_home else -0.08
    venue_def = 0.08 if is_home else -0.08
    venue_tilt = 0.03 if is_home else -0.03
    opp_def_diff = opp_xg_a - p_ag   # >0 means opponent defense is weaker than league avg
    opp_att_diff = opp_xg_f - p_for  # >0 means opponent attack is stronger than league avg
    opp_net_diff = opp_xg_a - opp_xg_f

    adj_op_for = max(0.05, (act_op_for * gs_scale_for) - opp_def_diff * prior_baseline["open_play_share"] - venue_att * prior_baseline["open_play_share"])
    adj_npxg_for = max(0.05, (act_npxg_for * gs_scale_for) - opp_def_diff - venue_att)
    adj_npxga = max(0.05, (act_npxga * gs_scale_ag) - opp_att_diff + venue_def)
    adj_sp_diff = _clamp(act_sp_diff * (0.5 * (gs_scale_for + gs_scale_ag)) - 0.25 * opp_net_diff, -0.8, 0.8)
    # Finishing & GK denoised via 11v11/GS weighting + empirical shrinkage (0.75 / 0.85) to strip luck spikes
    adj_fin = _clamp(0.75 * gs_fin_raw, -1.0, 1.0)
    adj_gk_prev = _clamp(0.85 * gs_gk_raw, -1.2, 1.2)

    red_for_ratio = red_for / total_mins
    red_ag_ratio = red_ag / total_mins
    goal_diff_final = int(row["goals_for"]) - int(row["goals_against"])
    park_bus_shift = _clamp(goal_diff_final, -2, 2) * (1.0 - close_ratio) * 0.03
    adj_tilt = _clamp(
        act_tilt - 0.08 * opp_net_diff - venue_tilt + 0.12 * red_for_ratio - 0.12 * red_ag_ratio + park_bus_shift,
        0.20,
        0.80,
    )
    adj_ppda = _clamp(
        (act_ppda / max(pre_fatigue["ppda_multiplier"], 0.85))
        / (1.0 + 0.35 * red_for_ratio)
        * (1.0 + 0.25 * red_ag_ratio),
        3.5,
        20.0,
    )

    adjusted_raw = {
        "open_play_xg_for": round(adj_op_for, 3),
        "set_play_xg_diff": round(adj_sp_diff, 3),
        "finishing_edge": round(adj_fin, 3),
        "half_pitch_tilt": round(adj_tilt, 3),
        "proxy_ppda": round(adj_ppda, 2),
        "npxg_against": round(adj_npxga, 3),
        "gk_goals_prevented": round(adj_gk_prev, 3),
    }

    actual_scores = normalize_match_vector(actual_raw)
    adjusted_scores = normalize_match_vector(adjusted_raw)

    ppda_tag = "V2.1+引擎2.5" if pre_fatigue.get("ml_bridge_applied") else "V2.1"
    attributions = {
        "open_play_xg_for": f"11v11/比分缩放×{gs_scale_for:.2f}, 对手防线修正({-opp_def_diff:+.2f}), 主客场({-venue_att:+.2f})",
        "set_play_xg_diff": f"比分权重缩放, 对手攻防差修正({-0.25*opp_net_diff:+.2f})",
        "finishing_edge": "11v11比分加权xGOT-xG + 单场运气0.75回归平滑",
        "half_pitch_tilt": f"对手实力({-0.08*opp_net_diff:+.3f}), 主客({-venue_tilt:+.3f}), 红牌/控盘修正",
        "proxy_ppda": f"{ppda_tag}体能折损还原(÷{pre_fatigue['ppda_multiplier']:.2f}), 红牌人数修正",
        "npxg_against": f"11v11/比分缩放×{gs_scale_ag:.2f}, 对手进攻修正({-opp_att_diff:+.2f}), 主客场({+venue_def:+.2f})",
        "gk_goals_prevented": "11v11比分加权Goals Prevented + 0.85方差平滑",
    }

    table_rows = []
    for i, ax in enumerate(MATCH_RADAR_AXES):
        k_ax = ax["key"]
        e_val = pre_expected["raw_metrics"][k_ax]
        a_val = actual_raw[k_ax]
        adj_val = adjusted_raw[k_ax]
        table_rows.append({
            "axis_key": k_ax,
            "axis_zh": ax["label_zh"],
            "axis_en": ax["label_en"],
            "unit": ax["unit"],
            "higher_is_better": ax["higher_is_better"],
            "expected_raw": e_val,
            "expected_score": pre_expected["scores"][i],
            "actual_raw": a_val,
            "actual_score": actual_scores[i],
            "adjusted_raw": adj_val,
            "adjusted_score": adjusted_scores[i],
            "actual_vs_expected_raw": round(a_val - e_val, 3),
            "adjusted_minus_actual_raw": round(adj_val - a_val, 3),
            "attribution": attributions[k_ax],
        })

    return {
        "available": True,
        "mode": "post_match_review",
        "match_info": {
            "match_id": mid,
            "opponent": opp_name,
            "opponent_id": opp_id,
            "competition": str(row["competition"]),
            "kickoff_utc": m_ko.isoformat(),
            "is_home": is_home,
            "venue_label": "主场" if is_home else "客场",
            "score": f"{int(row['goals_for'])}-{int(row['goals_against'])}",
            "goals_for": int(row["goals_for"]),
            "goals_against": int(row["goals_against"]),
            "total_mins": total_mins,
            "close_game_mins": int(row["close_game_mins"]),
            "close_game_ratio": round(close_ratio, 3),
            "red_card_mins_for": red_for,
            "red_card_mins_against": red_ag,
            "s11_shots_analyzed": s11_shot_count,
            "imputed_flag": imputed_flag,
            "prior_matches_count": prior_baseline["sample_matches"],
            "pre_match_rest_hours": rest_hours,
        },
        "headline": {
            "expected_npxg_for": pre_expected["headline"]["expected_npxg_for"],
            "expected_npxg_against": pre_expected["headline"]["expected_npxg_against"],
            "actual_npxg_for": round(act_npxg_for, 2),
            "actual_npxg_against": round(act_npxga, 2),
            "adjusted_npxg_for": round(adj_npxg_for, 2),
            "adjusted_npxg_against": round(adj_npxga, 2),
            "actual_net_npxg": round(act_npxg_for - act_npxga, 2),
            "adjusted_net_npxg": round(adj_npxg_for - adj_npxga, 2),
        },
        "bayesian_posterior_update": {
            "prior_smoothed_npxg_for": prior_baseline["smoothed_npxg_for"],
            "posterior_smoothed_npxg_for": post_baseline["smoothed_npxg_for"],
            "delta_npxg_for": round(post_baseline["smoothed_npxg_for"] - prior_baseline["smoothed_npxg_for"], 3),
            "prior_smoothed_npxg_against": prior_baseline["smoothed_npxg_against"],
            "posterior_smoothed_npxg_against": post_baseline["smoothed_npxg_against"],
            "delta_npxg_against": round(post_baseline["smoothed_npxg_against"] - prior_baseline["smoothed_npxg_against"], 3),
        },
        "axes": MATCH_RADAR_AXES,
        "pre_match_expected": pre_expected,
        "match_actual": {"raw_metrics": actual_raw, "scores": actual_scores},
        "post_match_adjusted": {"raw_metrics": adjusted_raw, "scores": adjusted_scores},
        "post_match_physical_audit": physical_audit if (isinstance(physical_audit, dict) and physical_audit.get("available")) else None,
        "comparison_table": table_rows,
        "radar_series": [
            {"name": "赛前期望值 (Pre-Match Expected)", "values": pre_expected["scores"], "style": "expected_ref"},
            {"name": "本场实际值 (Match Actual)", "values": actual_scores, "style": "actual"},
            {"name": "赛后修正值 (Post-Match Adjusted)", "values": adjusted_scores, "style": "adjusted"},
        ],
    }


def build_team_and_channel_radars(conn, cfg: Dict[str, Any], engine1: Dict[str, Any]) -> Dict[str, Any]:
    """Build Team Season Tactical 7-Axis Radar and Five-Channel Attack vs Defense Radar."""
    tid = cfg["fotmob_team_id"]
    df_m = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc ASC", [tid]).df()
    valid_m = df_m[df_m["imputed_flag"] == 0].copy() if not df_m.empty else pd.DataFrame()
    baseline = _compute_baseline_from_matches(valid_m, cfg)

    # League average reference polygon (fixed prior anchors)
    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])
    league_ref_raw = {
        "open_play_xg_for": round(p_for * 0.78, 3),
        "set_play_xg_diff": 0.0,
        "finishing_edge": 0.0,
        "half_pitch_tilt": 0.50,
        "proxy_ppda": 11.0,
        "npxg_against": round(p_ag, 3),
        "gk_goals_prevented": 0.0,
    }
    league_ref_scores = normalize_match_vector(league_ref_raw)

    team_radar = {
        "axes": MATCH_RADAR_AXES,
        "team_raw": baseline["raw_metrics"],
        "team_scores": baseline["scores"],
        "league_prior_raw": league_ref_raw,
        "league_prior_scores": league_ref_scores,
        "radar_series": [
            {"name": "联赛先验基准 (League Prior)", "values": league_ref_scores, "style": "baseline"},
            {"name": f"{cfg['team_name']} 赛季净效", "values": baseline["scores"], "style": "actual"},
        ],
    }

    # Five-channel attack vs defense radar
    ch_map = engine1.get("team_engine1", {}).get("five_channels", {}) if isinstance(engine1, dict) else {}
    ch_for_raw = [float(ch_map.get(c["key"], {}).get("npxg_for", 0.0)) for c in FIVE_CHANNEL_AXES]
    ch_ag_raw = [float(ch_map.get(c["key"], {}).get("npxg_against", 0.0)) for c in FIVE_CHANNEL_AXES]
    max_ch = max(max(ch_for_raw + ch_ag_raw, default=1.0), 0.5)
    scale_top = round(max_ch * 1.15, 2)

    ch_for_scores = [normalize_axis(v, 0.0, scale_top, True) for v in ch_for_raw]
    ch_ag_scores = [normalize_axis(v, 0.0, scale_top, True) for v in ch_ag_raw]

    channel_rows = []
    for i, c in enumerate(FIVE_CHANNEL_AXES):
        cdata = ch_map.get(c["key"], {"npxg_for": 0.0, "npxg_against": 0.0, "shots_for": 0, "shots_against": 0})
        nf = float(cdata.get("npxg_for", 0.0))
        na = float(cdata.get("npxg_against", 0.0))
        sf = int(cdata.get("shots_for", 0))
        sa = int(cdata.get("shots_against", 0))
        channel_rows.append({
            "channel_key": c["key"],
            "channel_zh": c["label_zh"],
            "channel_en": c["label_en"],
            "npxg_for": round(nf, 2),
            "shots_for": sf,
            "npxg_per_shot_for": round(nf / sf, 3) if sf > 0 else 0.0,
            "npxg_against": round(na, 2),
            "shots_against": sa,
            "npxg_per_shot_against": round(na / sa, 3) if sa > 0 else 0.0,
            "net_npxg": round(nf - na, 2),
        })

    channels_radar = {
        "axes": FIVE_CHANNEL_AXES,
        "scale_max_npxg": scale_top,
        "table_rows": channel_rows,
        "radar_series": [
            {"name": "进攻产出 (NPxG For)", "values": ch_for_scores, "style": "actual"},
            {"name": "防守受压 (NPxG Against)", "values": ch_ag_scores, "style": "conceded"},
        ],
    }

    return {"team_radar": team_radar, "five_channels_radar": channels_radar}


def _score_outfield_player(p: Dict[str, Any]) -> List[float]:
    fin = normalize_axis(p.get("gs_weighted_xg_p90", 0.0) * 1.4 + 0.12 * p.get("finishing_xgot_minus_xg", 0.0), 0.0, 0.9, True)
    cre = normalize_axis(p.get("gs_weighted_xa_p90", 0.0) * 2.0 + p.get("chances_created_p90", 0.0) * 0.25, 0.0, 1.3, True)
    prog = normalize_axis(p.get("progression_passes_p90", 0.0) * 0.7 + (p.get("pass_acc_pct", 70.0) - 65.0) * 0.15, 0.0, 10.5, True)
    off_d = normalize_axis(
        p.get("dribbles_succ_p90", 0.0) * 1.3 + p.get("fouls_drawn_p90", 0.0) * 0.7 - p.get("possession_lost_p90", 0.0) * 0.12,
        -1.0,
        4.5,
        True,
    )
    def_d = normalize_axis(
        p.get("def_actions_p90", 0.0) - p.get("dribbled_past_p90", 0.0) * 1.0 - p.get("errors_led_shot", 0) * 0.8,
        -1.0,
        5.5,
        True,
    )
    aerial = normalize_axis(p.get("aerials_won_p90", 0.0), 0.0, 3.5, True)
    if p.get("physical_mode") == "tracking" and p.get("distance_km_p90") is not None:
        phys = normalize_axis(float(p["distance_km_p90"]), 8.5, 12.2, True)
    else:
        phys = normalize_axis(p.get("high_intensity_events_p90", 0.0), 1.0, 9.0, True)
    health_raw = float(p.get("availability_squad_pct", 0.0)) - (15.0 if p.get("is_muscle_injury") else 0.0)
    health = normalize_axis(health_raw, 0.0, 100.0, True)

    cv = p.get("consistency_cv")
    cv_bonus = (0.14 - float(cv)) * 8.0 if cv is not None else 0.0
    on_off = p.get("on_off_npxg_diff_p90")
    oo_bonus = _clamp(float(on_off), -1.0, 1.0) * 0.4 if on_off is not None else 0.0
    stab = normalize_axis(float(p.get("rating_avg_15m", 6.5)) + cv_bonus + oo_bonus, 5.8, 8.2, True)

    return [fin, cre, prog, off_d, def_d, aerial, phys, health, stab]


def _score_gk_player(p: Dict[str, Any]) -> List[float]:
    shot_stop = normalize_axis(float(p.get("gk_goals_prevented", 0.0)), -3.0, 4.0, True)
    pass_acc = normalize_axis(float(p.get("pass_acc_pct", 65.0)), 45.0, 92.0, True)
    prog = normalize_axis(float(p.get("progression_passes_p90", 0.0)), 0.0, 5.0, True)
    health_raw = float(p.get("availability_squad_pct", 0.0)) - (15.0 if p.get("is_muscle_injury") else 0.0)
    health = normalize_axis(health_raw, 0.0, 100.0, True)
    rating = normalize_axis(float(p.get("rating_avg_15m", 6.5)), 5.8, 8.2, True)
    cv = p.get("consistency_cv")
    stab = normalize_axis(float(cv), 0.02, 0.16, False) if cv is not None else 50.0
    return [shot_stop, pass_acc, prog, health, rating, stab]


def build_player_line_radars(
    engine1: Dict[str, Any],
    top_n_per_line: int = 5,
    engine2_ml: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build MECE Four-Line (GK / DEF / MID / FWD) Player 9-Dim Radar profiles (Engine 1 scores untouched; optional read-only Engine 2.5 badge attached)."""
    core = engine1.get("core_players_by_9dims", []) if isinstance(engine1, dict) else []
    small = engine1.get("small_sample_watch", []) if isinstance(engine1, dict) else []

    ml_by_pid: Dict[int, Dict[str, Any]] = {}
    ml_by_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
        for mp in engine2_ml.get("players", []):
            if mp.get("player_id") is not None:
                ml_by_pid[int(mp["player_id"])] = mp
            if mp.get("player_name"):
                ml_by_name[str(mp["player_name"]).strip().lower()] = mp

    def _annotate_ml(plist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not ml_by_pid and not ml_by_name:
            return plist
        annotated = []
        for p in plist:
            row = dict(p)
            mp = ml_by_pid.get(int(p["player_id"])) if p.get("player_id") is not None else None
            if mp is None and p.get("player_name"):
                mp = ml_by_name.get(str(p["player_name"]).strip().lower())
            if mp is not None:
                row["ml_readiness_score"] = mp["readiness_score"]
                row["ml_risk_tier"] = mp["risk_tier"]
                row["ml_quadrant"] = mp["quadrant"]
                row["ml_tactical_role"] = mp["tactical_role"]
            annotated.append(row)
        return annotated

    line_names = {
        "GK": "门将线 (GK)",
        "DEF": "后卫线 (DEF)",
        "MID": "中场线 (MID)",
        "FWD": "前锋线 (FWD)",
    }
    out: Dict[str, Any] = {}
    for line in ("GK", "DEF", "MID", "FWD"):
        axes = GK_PLAYER_AXES if line == "GK" else OUTFIELD_PLAYER_AXES
        score_fn = _score_gk_player if line == "GK" else _score_outfield_player
        core_line = _annotate_ml([p for p in core if p.get("line") == line])
        small_line = _annotate_ml(sorted([p for p in small if p.get("line") == line], key=lambda x: -int(x.get("window_mins", 0))))

        # Plot top core players on the shared line radar; if none meet >=270m yet, fallback cleanly with clear tag
        using_small_fallback = False
        plot_candidates = core_line[:top_n_per_line]
        if not plot_candidates and small_line:
            plot_candidates = small_line[:min(3, len(small_line))]
            using_small_fallback = True

        series = []
        for idx, p in enumerate(plot_candidates):
            tag = " [小样本]" if using_small_fallback else ""
            series.append({
                "name": f"{p['player_name']} ({p['window_mins']}m){tag}",
                "player_name": p["player_name"],
                "values": score_fn(p),
                "style": f"player_{idx}",
            })

        out[line] = {
            "line": line,
            "title": line_names[line],
            "axes": axes,
            "core_count": len(core_line),
            "small_sample_count": len(small_line),
            "using_small_sample_fallback": using_small_fallback,
            "radar_series": series,
            "core_players": core_line,
            "small_sample_players": small_line,
        }
    return out


def build_all_radar_outputs(
    conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    engine2_ml: Optional[Dict[str, Any]] = None,
    physical_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble complete MECE radar profiles + pre-match preview + post-match review."""
    tc = build_team_and_channel_radars(conn, cfg, engine1)
    player_lines = build_player_line_radars(engine1, engine2_ml=engine2_ml)
    preview = build_pre_match_preview(
        conn,
        cfg,
        engine2,
        opponent_name_override=preview_opponent,
        is_home_override=preview_is_home,
        engine2_ml=engine2_ml,
    )
    review = build_post_match_review(
        conn,
        cfg,
        match_id=review_match_id,
        physical_audit=physical_audit,
    )

    return {
        "radar_profiles": {
            "team_radar": tc["team_radar"],
            "five_channels_radar": tc["five_channels_radar"],
            "player_line_radars": player_lines,
        },
        "match_preview": preview,
        "match_review": review,
    }
