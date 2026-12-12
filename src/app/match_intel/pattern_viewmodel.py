"""Application-layer ViewModel shaper for universal tactical patterns.

Strict separation:
  - Consumes engine3_tactical["tactical_patterns"] produced via facade.
  - Performs ZERO math recomputation (no Net EV re-derivation, no EB shrinkage).
  - Resolves player_id -> canonical name and guards against injured/unavailable leakage.
  - Enforces minimal-text presentation (80% chart + 20% crisp labels, <=3 short sentences per block).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from src.contracts.tactical_pattern_protocol import (
    CHANNELS_5,
    ZONES_4,
)

CHANNEL_ZH_MAP: Dict[str, str] = {
    "Left_Wing": "左外",
    "Left_HalfSpace": "左肋",
    "Center": "中路",
    "Right_HalfSpace": "右肋",
    "Right_Wing": "右外",
}
ZONE_ZH_MAP: Dict[str, str] = {
    "Build": "后场",
    "Mid": "中场",
    "Final3rd": "前场",
    "Box": "禁区",
}
_PATTERN_LABEL_ZH: Dict[str, str] = {
    "ATT_SHORT_BUILD": "阵地短传渗透",
    "ATT_DIRECT_LONG": "直接长传二点",
    "ATT_HIGH_TRANSITION": "前场反抢转换",
    "ATT_LOW_COUNTER": "中低位快反",
    "ATT_SET_PIECE": "定位球（非点球）",
    "DEF_HIGH_PRESS": "高位压迫",
    "DEF_MID_BLOCK": "中位拦截陷阱",
    "DEF_LOW_BLOCK": "低位密集防空",
    "DEF_TRANSITION": "转换反抢与延缓",
    "DEF_SET_PIECE": "定位球防守",
}
_SUB_PHASE_ZH: Dict[str, str] = {
    "BUILD_TO_MID_TO_FINAL3RD": "后场出球→中场推进→前场渗透",
    "DIRECT_TO_PIVOT_SECOND_BALL": "跨区长传找支点→二点围抢",
    "HIGH_WIN_DIRECT_BOX": "前场断球就地直插肋部/禁区",
    "DEEP_WIN_VERTICAL_WEAKSIDE": "中后场断球→纵深通道→弱侧终结",
    "CORNER_FK_NEAR_FAR_EDGE": "角球/任意球→前点/后点/弧顶二点",
    "BLOCK_CENTER_WIDE_TRAP": "封锁中路→诱导边线陷阱",
    "COMPACT_HALFSPACE_TRAP": "纵横紧凑→肋部/边路夹击",
    "LOCK_BOX_ARC_LIMIT_CROSS": "锁死禁区中路与弧顶→限传中远射",
    "COUNTERPRESS_THEN_DELAY": "3-6秒围抢→失败则延缓回追",
    "ZONAL_MAN_MIX_NEAR_POST": "区域+人盯人混合→封小禁区前点",
}
_ROLE_LABEL_ZH: Dict[str, str] = {
    "ORGANIZER": "组织者", "DECOY_RUNNER": "无球牵制者", "CONNECTOR": "策应者",
    "FINISHER": "终结者", "REST_DEFENSE_ANCHOR": "剩余防守站位",
    "LAUNCHER": "长传发起者", "TARGET_PIVOT": "第一落点支点", "SECOND_BALL_HUNTER": "二点围抢者",
    "RUNNER_BEHIND": "反插终结者", "BACKLINE_GUARD": "防线保护者",
    "PRESSER": "抢断发起者", "FORWARD_DECOY": "无球前插牵制者", "SUPPORT_CONNECTOR": "跟进策应者",
    "MID_BACK_COVER": "中后场补位保护者", "FIRST_OUTLET": "第一出球点", "COUNTER_PIVOT": "反击支点",
    "SPRINT_FINISHER": "高速冲刺终结者", "WEAKSIDE_RUNNER": "弱侧跟进者", "REST_DEFENSE_SWEEP": "留后防反保护者",
    "SET_PIECE_TAKER": "主罚者", "SCREENER": "挡拆掩护者", "AERIAL_TARGET": "抢点终结者",
    "EDGE_GUARD": "弧顶二点保护者", "COUNTER_GUARD": "防反击留后人",
    "FIRST_PRESSER": "第一压迫者", "COVER_PRESSER": "夹击协防者", "OFFSIDE_CB": "造越位中卫",
    "SWEEPER_GK": "清道夫门将", "REST_ATTACK_FINISH": "反抢后终结埋伏",
    "SCREEN_FORWARD": "锋线封锁中路者", "MID_INTERCEPTOR": "中场协防截断者", "WIDE_TRAPPER": "边肋夹击者",
    "LINE_LEADER": "防线统一指挥者", "REST_ATTACK_OUTLET": "反击埋伏点",
    "AERIAL_CORE": "禁区核心防空者", "WIDE_DUEL_STOPPER": "边路1v1封堵者", "WEAKSIDE_TUCK": "弱侧内收保护者",
    "GK_ANCHOR": "门线门将", "REST_ATTACK_PIVOT": "前场反击支点",
    "COUNTERPRESSER": "就地反抢者", "DELAYER": "延缓持球人者", "RECOVERY_RUNNER": "高速回追补位者",
    "TACTICAL_FOULER": "战术犯规执行者", "REST_ATTACK_HOLD": "前场反击留点",
    "ZONAL_CORE": "区域防空核心", "MAN_MARKER": "盯人执行者", "POST_EDGE_GUARD": "门柱与弧顶保护者",
    "GK_CLAIM": "门线/出击门将", "REST_ATTACK_AMBUSH": "前场反击埋伏点",
}

_REC_ZH = {
    "PRIMARY": "主攻",
    "CAUTIOUS": "慎用",
    "AVOID": "弃用",
}
_MODE_BADGE_ZH = {
    "direct": "实测",
    "proxy": "代理",
    "unavailable": "缺失",
}
_CONF_ZH = {
    "HIGH": "高置信",
    "MEDIUM": "中置信",
    "LOW": "低置信",
    "NONE": "无样本",
}
_ATTR_ZH = {
    "OPPONENT_COUNTERED": "对手针对破解",
    "EXECUTION_OR_FATIGUE_DROP": "执行/体能下滑",
    "RANDOM_VARIANCE": "正常随机波动",
}
_PHASE_ZH = {
    "OPENING": "开局",
    "CONTESTED": "相持",
    "SUB_SHIFT": "换人切换",
    "FATIGUE_CRITICAL": "体能临界",
    "CLOSING": "尾声",
}


def _build_player_name_index(engine3_tactical: Mapping[str, Any]) -> tuple[Dict[int, str], Set[int]]:
    """Map healthy XI player_id -> display name, and collect hard-unavailable player IDs."""
    id_to_name: Dict[int, str] = {}
    blocked_ids: Set[int] = set()
    lineup = engine3_tactical.get("projected_lineup") or {}

    for u in (lineup.get("unavailable_ledger") or []):
        pid = u.get("player_id")
        status = str(u.get("availability_status") or "").upper()
        if pid is not None and status in ("OUT", "INJURED", "SUSPENDED", "UNAVAILABLE_OUT", "DOUBTFUL_OUT"):
            try:
                blocked_ids.add(int(pid))
            except (TypeError, ValueError):
                pass

    for r in (lineup.get("projected_xi") or []):
        pid = r.get("player_id")
        nm = str(r.get("player_name") or "").strip()
        if pid is not None and nm:
            try:
                pid_i = int(pid)
                if pid_i not in blocked_ids:
                    id_to_name[pid_i] = nm
            except (TypeError, ValueError):
                pass
    return id_to_name, blocked_ids


def _format_spatial_chain_zh(chain: Sequence[str]) -> str:
    parts: List[str] = []
    for tok in chain:
        if ":" in tok:
            zn, ch = tok.split(":", 1)
            lbl = f"{ZONE_ZH_MAP.get(zn, zn)}·{CHANNEL_ZH_MAP.get(ch, ch)}"
        else:
            lbl = str(tok)
        if not parts or parts[-1] != lbl:
            parts.append(lbl)
    return " → ".join(parts) if parts else "—"


def _shape_pattern_card(
    pat: Mapping[str, Any],
    id_to_name: Mapping[int, str],
    blocked_ids: Set[int],
) -> Dict[str, Any]:
    nev = pat.get("net_ev") or {}
    mode_tag = str(pat.get("measurement_mode") or "proxy")
    rec = str(nev.get("recommendation") or "CAUTIOUS")
    sample_n = int(pat.get("sample_n") or 0)
    conf = str(pat.get("confidence_tier") or "NONE")

    roles_vm: List[Dict[str, Any]] = []
    for r in (pat.get("roles") or []):
        pid = r.get("player_id")
        pid_i: Optional[int] = None
        if pid is not None:
            try:
                pid_i = int(pid)
            except (TypeError, ValueError):
                pid_i = None
        if pid_i is not None and pid_i in blocked_ids:
            p_name = "待补位(原人选伤停)"
        elif pid_i is not None:
            p_name = id_to_name.get(pid_i, f"#{pid_i}")
        else:
            p_name = "—"
        roles_vm.append(
            {
                "role_key": str(r.get("role_key") or ""),
                "role_label": _ROLE_LABEL_ZH.get(str(r.get("role_label") or ""), str(r.get("role_label") or "")),
                "is_rest_role": bool(r.get("is_rest_role", False)),
                "player_id": pid_i if (pid_i is not None and pid_i not in blocked_ids) else None,
                "player_name": p_name,
                "slot_code": str(r.get("slot_code") or ""),
                "pos_x": float(r.get("pos_x") or 0.5),
                "pos_y": float(r.get("pos_y") or 0.5),
            }
        )

    pid_str = str(pat.get("pattern_id") or "")
    sub_code = str(pat.get("sub_phase") or "")
    label_zh = _PATTERN_LABEL_ZH.get(pid_str, str(pat.get("label_zh") or pid_str))
    sub_zh = _SUB_PHASE_ZH.get(sub_code, sub_code)

    # Concise <=2-line summary label (never long prose)
    short_line = (
        f"{_REC_ZH.get(rec, rec)}｜Net EV {float(nev.get('net_ev') or 0.0):+.2f} "
        f"(n={sample_n}, {_MODE_BADGE_ZH.get(mode_tag, mode_tag)})"
    )
    return {
        "pattern_id": pid_str,
        "side": str(pat.get("side") or ""),
        "label_zh": label_zh,
        "sub_phase": sub_zh,
        "spatial_chain_zh": _format_spatial_chain_zh(pat.get("spatial_chain") or ()),
        "frequency_share_pct": round(100.0 * float(pat.get("frequency_share") or 0.0), 1),
        "sample_n": sample_n,
        "confidence_zh": _CONF_ZH.get(conf, conf),
        "measurement_mode": mode_tag,
        "mode_badge_zh": _MODE_BADGE_ZH.get(mode_tag, mode_tag),
        "expected_gain": float(nev.get("expected_gain") or 0.0),
        "expected_risk": float(nev.get("expected_risk") or 0.0),
        "net_ev": float(nev.get("net_ev") or 0.0),
        "recommendation": rec,
        "recommendation_zh": _REC_ZH.get(rec, rec),
        "rest_coupling_code": str(nev.get("rest_coupling_code") or ""),
        "roles": roles_vm,
        "metrics": dict(pat.get("metrics") or {}),
        "metric_modes": dict(pat.get("metric_modes") or {}),
        "short_summary": short_line,
    }


def build_tactical_patterns_viewmodel(
    engine3_tactical: Optional[Mapping[str, Any]],
    *,
    mode: str = "preview",
) -> Dict[str, Any]:
    """Transform Engine 3.5 tactical_patterns into a crisp 5-module presentation ViewModel."""
    e3 = engine3_tactical or {}
    raw = e3.get("tactical_patterns") or {}
    if not raw.get("available"):
        return {"available": False, "mode": mode}

    id_to_name, blocked_ids = _build_player_name_index(e3)
    att_cards = [_shape_pattern_card(p, id_to_name, blocked_ids) for p in (raw.get("attack_patterns") or [])]
    def_cards = [_shape_pattern_card(p, id_to_name, blocked_ids) for p in (raw.get("defense_patterns") or [])]

    nev_sum = raw.get("net_ev_summary") or {}
    key_levers_vm = [
        {
            "pattern_id": str(lv.get("pattern_id") or ""),
            "side": str(lv.get("side") or ""),
            "label_zh": _PATTERN_LABEL_ZH.get(str(lv.get("pattern_id") or ""), str(lv.get("label_zh") or "")),
            "net_ev": float(lv.get("net_ev") or 0.0),
            "recommendation_zh": _REC_ZH.get(str(lv.get("recommendation") or ""), "慎用"),
            "sample_n": int(lv.get("sample_n") or 0),
        }
        for lv in (nev_sum.get("key_levers") or [])
    ]

    # Pick primary attack & primary defense pattern for the 2D tactical board & 5-role quick table
    primary_att = max(att_cards, key=lambda c: c["net_ev"], default=None) if att_cards else None
    primary_def = max(def_cards, key=lambda c: c["net_ev"], default=None) if def_cards else None

    # Timeline phases localized
    tl_raw = raw.get("timeline_series") or {}
    tl_phases_vm = [
        {
            "start_min": float(ph.get("start_min") or 0.0),
            "end_min": float(ph.get("end_min") or 90.0),
            "phase_label": str(ph.get("phase_label") or "CONTESTED"),
            "phase_zh": _PHASE_ZH.get(str(ph.get("phase_label") or ""), "相持"),
        }
        for ph in (tl_raw.get("phases") or [])
    ]

    # Dual-track review rows
    dt_rows_vm: List[Dict[str, Any]] = []
    for a in (raw.get("dual_track_audits") or []):
        attr_code = str(a.get("attribution_code") or "RANDOM_VARIANCE")
        pid_a = str(a.get("pattern_id") or "")
        dt_rows_vm.append(
            {
                "pattern_id": pid_a,
                "side": str(a.get("side") or ""),
                "label_zh": _PATTERN_LABEL_ZH.get(pid_a, str(a.get("label_zh") or pid_a)),
                "expected_net_ev": float(a.get("expected_net_ev") or 0.0),
                "actual_process_value": float(a.get("actual_process_value") or 0.0),
                "actual_result_value": float(a.get("actual_result_value") or 0.0),
                "process_delta": float(a.get("process_delta") or 0.0),
                "result_delta": float(a.get("result_delta") or 0.0),
                "process_hit": bool(a.get("process_hit", False)),
                "result_hit": bool(a.get("result_hit", False)),
                "sample_n": int(a.get("sample_n") or 0),
                "attribution_code": attr_code,
                "attribution_zh": _ATTR_ZH.get(attr_code, attr_code),
                "mode_badge_zh": _MODE_BADGE_ZH.get(str(a.get("measurement_mode") or "proxy"), "代理"),
            }
        )

    dt_sum = dict(raw.get("dual_track_summary") or {})
    if dt_sum.get("max_deviation_pattern"):
        dt_sum["max_deviation_label"] = _PATTERN_LABEL_ZH.get(
            str(dt_sum["max_deviation_pattern"]),
            str(dt_sum.get("max_deviation_label") or dt_sum["max_deviation_pattern"]),
        )
    ctx = raw.get("context_slice") or {}
    spatial = raw.get("spatial_grid_5x4_actual") if (mode == "review" and raw.get("spatial_grid_5x4_actual")) else (raw.get("spatial_grid_5x4") or {})

    def _s2(val: Any) -> str:
        f = float(val or 0.0)
        if abs(f) < 0.005:
            f = 0.0
        return f"{f:+.2f}"

    # Concise <=3-sentence human-readable headline summary (zero AI jargon)
    top_lever = key_levers_vm[0] if key_levers_vm else None
    summary_lines: List[str] = [
        f"整场攻防净值 {_s2(nev_sum.get('overall_net_ev'))}（进攻 {_s2(nev_sum.get('attack_net_ev'))} / 防守 {_s2(nev_sum.get('defense_net_ev'))}，近 {int(raw.get('sample_n') or 0)} 场样本）",
    ]
    if top_lever:
        summary_lines.append(f"头号胜负手在「{top_lever['label_zh']}」（建议{top_lever['recommendation_zh']}，净值 {_s2(top_lever['net_ev'])}）。")
    if mode == "review" and dt_sum.get("available"):
        summary_lines.append(
            f"10 套主干攻防里过程达标 {dt_sum.get('process_hit_count', 0)} 套、结果达标 {dt_sum.get('result_hit_count', 0)} 套；"
            f"偏差最明显在「{dt_sum.get('max_deviation_label') or '—'}」（{_ATTR_ZH.get(str(dt_sum.get('max_deviation_attribution') or ''), '—')}）。"
        )

    # Shape concrete pattern outcomes (attack: shots/sot/goals; defense: attacks_stopped/shots_blocked/shots_contested)
    po_raw = raw.get("pattern_outcomes") or {}
    att_out_vm: List[Dict[str, Any]] = []
    for r in (po_raw.get("attack") or []):
        pid_r = str(r.get("pattern_id") or "")
        att_out_vm.append(
            {
                **dict(r),
                "label_zh": _PATTERN_LABEL_ZH.get(pid_r, pid_r),
                "mode_badge_zh": _MODE_BADGE_ZH.get(str(r.get("measurement_mode") or "proxy"), "代理"),
            }
        )
    def_out_vm: List[Dict[str, Any]] = []
    for r in (po_raw.get("defense") or []):
        pid_r = str(r.get("pattern_id") or "")
        def_out_vm.append(
            {
                **dict(r),
                "label_zh": _PATTERN_LABEL_ZH.get(pid_r, pid_r),
                "mode_badge_zh": _MODE_BADGE_ZH.get(str(r.get("measurement_mode") or "proxy"), "代理"),
            }
        )
    po_vm = {
        "available": bool(att_out_vm or def_out_vm),
        "is_review": mode == "review" and bool(att_out_vm and "act_shots" in att_out_vm[0]),
        "attack": att_out_vm,
        "defense": def_out_vm,
        "totals": dict(po_raw.get("totals") or {}),
    }

    return {
        "available": True,
        "mode": mode,
        "sample_n": int(raw.get("sample_n") or 0),
        "confidence_zh": _CONF_ZH.get(str(raw.get("confidence_tier") or "NONE"), "无样本"),
        "context_slice": ctx,
        "net_ev_summary": {
            "attack_net_ev": float(nev_sum.get("attack_net_ev") or 0.0),
            "defense_net_ev": float(nev_sum.get("defense_net_ev") or 0.0),
            "overall_net_ev": float(nev_sum.get("overall_net_ev") or 0.0),
            "key_levers": key_levers_vm,
            "mode_badge_zh": _MODE_BADGE_ZH.get(str(nev_sum.get("measurement_mode") or "proxy"), "代理"),
        },
        "summary_lines": summary_lines[:3],
        "attack_patterns": att_cards,
        "defense_patterns": def_cards,
        "pattern_outcomes": po_vm,
        "primary_attack_pattern": primary_att,
        "primary_defense_pattern": primary_def,
        "spatial_grid": spatial,
        "channel_labels_zh": [CHANNEL_ZH_MAP.get(c, c) for c in CHANNELS_5],
        "zone_labels_zh": [ZONE_ZH_MAP.get(z, z) for z in ZONES_4],
        "timeline": {
            "bins_start_min": list(tl_raw.get("bins_start_min") or []),
            "momentum_proxy": list(tl_raw.get("momentum_proxy") or []),
            "markers": list(tl_raw.get("markers") or []),
            "phases": tl_phases_vm,
            "mode_badge_zh": _MODE_BADGE_ZH.get(str(tl_raw.get("measurement_mode") or "proxy"), "代理"),
        },
        "dual_track_rows": dt_rows_vm,
        "dual_track_summary": dt_sum,
        "data_transparency": raw.get("data_transparency") or {},
    }
