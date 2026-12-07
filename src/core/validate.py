"""Validation gate for briefs and scout payloads."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _issue(level: str, code: str, message: str, path: str = "") -> Dict[str, Any]:
    return {"level": level, "code": code, "message": message, "path": path}


def validate_metric_card_payload(
    card: Dict[str, Any],
    require_expected: bool = False,
    require_actual: bool = False,
    require_updated: bool = False,
    phase: str = "",
) -> List[Dict[str, Any]]:
    issues = []
    if not card.get("player_name") and not card.get("team_name"):
        issues.append(_issue("FAIL", "missing_identity", "卡片缺少 player_name/team_name"))
    metrics = card.get("metrics") or {}
    if not metrics:
        issues.append(_issue("FAIL", "empty_metrics", "卡片 metrics 为空", card.get("player_name") or card.get("team_key", "")))
    for mk, mv in metrics.items():
        if not isinstance(mv, dict):
            issues.append(_issue("FAIL", "metric_not_object", f"{mk} 不是对象", mk))
            continue
        if mv.get("long") is None and require_expected:
            issues.append(_issue("NEEDS_REVIEW", "missing_long", f"{mk} 缺 long", mk))
        if require_expected and mv.get("expected") is None and mv.get("long") is not None:
            issues.append(_issue("FAIL", "missing_expected", f"{mk} 有 long 但缺 expected", mk))
        if require_actual and mv.get("actual") is None and mv.get("long") is not None:
            issues.append(_issue("FAIL", "missing_actual", f"{mk} 要求 Actual 但缺失", mk))
        # Fake zero rating is always FAIL (missing must stay null) — Long and Actual.
        if mk == "rating_avg_15m" and mv.get("actual") == 0.0:
            issues.append(_issue("FAIL", "fake_zero_rating_actual", "rating Actual=0.0 视为数据腐蚀（缺评分不得填0）", mk))
        if mk == "rating_avg_15m" and mv.get("long") == 0.0:
            issues.append(_issue("FAIL", "fake_zero_rating_long", "rating Long=0.0 视为数据腐蚀（缺评分不得填0）", mk))
        if require_updated and mv.get("actual") is not None and mv.get("updated_long") is None and mv.get("long") is not None:
            issues.append(_issue("FAIL", "missing_updated_after_actual", f"{mk} 有 actual 却缺 updated_long", mk))
        if phase == "post" and mv.get("updated_long") is not None and mv.get("actual") is None:
            # Identity/fake updates without observation
            src = str(mv.get("source_updated_long") or "")
            if "identity" in src or mv.get("quality") == "not_observed":
                issues.append(_issue("FAIL", "updated_without_observation", f"{mk} UpdatedLong 无 Actual 观测", mk))
        for st in ("long", "expected", "actual", "updated_long"):
            v = mv.get(st)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                issues.append(_issue("FAIL", "non_numeric_metric", f"{mk}.{st} 非数值: {v}", mk))
    return issues


def validate_insights(insights: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues = []
    for i, it in enumerate(insights or []):
        ev = it.get("evidence")
        if not ev or not isinstance(ev, dict):
            issues.append(_issue("FAIL", "insight_without_evidence", f"洞察缺少 evidence: {it.get('text', '')[:60]}", f"insights[{i}]"))
        else:
            has_numeric = any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ev.values())
            has_source = any(k in ev for k in ("source", "source_path", "source_long", "phase"))
            if not has_numeric:
                issues.append(_issue("FAIL", "insight_evidence_no_numeric", "evidence 缺少数值锚点", f"insights[{i}]"))
            if not has_source:
                issues.append(_issue("FAIL", "insight_evidence_no_source", "evidence 缺少 source/source_path", f"insights[{i}]"))
        if not it.get("kind") or not it.get("subject"):
            issues.append(_issue("FAIL", "insight_incomplete", "洞察缺少 kind/subject", f"insights[{i}]"))
    return issues


def validate_crosscheck(cross: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    if not cross or not cross.get("rows"):
        issues.append(_issue("FAIL", "crosscheck_empty", "交叉验证矩阵为空"))
        return issues
    for i, row in enumerate(cross["rows"]):
        he, ae = row.get("home_evidence"), row.get("away_evidence")
        if he is None or ae is None:
            issues.append(_issue("FAIL", "crosscheck_missing_side", "交叉验证缺双边证据", f"crosscheck.rows[{i}]"))
        # Placeholder string-only opponent evidence is not acceptable as sole away proof
        if isinstance(ae, dict) and set(ae.keys()) <= {"required"} and "required" in ae:
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_placeholder_away", "客队证据仅为占位说明", f"crosscheck.rows[{i}]"))
        if row.get("status") == "conflict":
            issues.append(_issue("FAIL", "crosscheck_conflict", f"冲突项未消解: {row.get('claim')}", f"crosscheck.rows[{i}]"))
        if row.get("status") == "weak":
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_weak", f"弱证据项: {row.get('claim')}", f"crosscheck.rows[{i}]"))
    return issues


def validate_radar(radar: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    axes = radar.get("axes") or []
    if len(axes) < 4:
        issues.append(_issue("FAIL", "radar_axes_too_few", f"雷达轴不足: {len(axes)}"))
    numeric = 0
    for i, ax in enumerate(axes):
        sc = ax.get("score_0_100")
        raw = ax.get("raw")
        if sc is None:
            if raw is not None:
                issues.append(_issue("FAIL", "radar_null_score_with_raw", f"雷达轴 {ax.get('label')} 有 raw 无分数", f"axes[{i}]"))
            else:
                issues.append(_issue("NEEDS_REVIEW", "radar_null_score", f"雷达轴 {ax.get('label')} 无分数", f"axes[{i}]"))
        elif not isinstance(sc, (int, float)) or sc < 0 or sc > 100:
            issues.append(_issue("FAIL", "radar_score_oob", f"雷达分越界: {sc}", f"axes[{i}]"))
        else:
            numeric += 1
    if numeric < 4:
        issues.append(_issue("FAIL", "radar_numeric_axes_too_few", f"可用雷达轴不足: {numeric}"))
    return issues


def validate_manual_veto(brief: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    veto = brief.get("manual_veto") or brief.get("sections", {}).get("8_manual_veto") or {}
    checklist = veto.get("checklist") if isinstance(veto, dict) else brief.get("manual_veto_checklist")
    if not checklist or len(checklist) < 10:
        issues.append(_issue("FAIL", "manual_veto_incomplete", "人工否决清单不足10项"))
        return issues
    # Structured workflow required for delivery approval
    for i, item in enumerate(checklist):
        if not isinstance(item, dict) or "status" not in item:
            issues.append(_issue("NEEDS_REVIEW", "manual_veto_unstructured", "否决项缺少 status 工作流字段", f"veto[{i}]"))
            break
        if item.get("status") not in ("unchecked", "cleared", "vetoed"):
            issues.append(_issue("FAIL", "manual_veto_bad_status", f"非法 status={item.get('status')}", f"veto[{i}]"))
    if any(isinstance(x, dict) and x.get("status") == "unchecked" for x in checklist):
        issues.append(_issue("NEEDS_REVIEW", "manual_veto_pending", "存在未核查人工否决项，禁止 APPROVED 交付"))
    if any(isinstance(x, dict) and x.get("status") == "vetoed" for x in checklist):
        issues.append(_issue("FAIL", "manual_veto_blocked", "人工否决已触发，禁止交付"))
    return issues


def summarize(issues: List[Dict[str, Any]]) -> Dict[str, Any]:
    fail = [x for x in issues if x["level"] == "FAIL"]
    review = [x for x in issues if x["level"] == "NEEDS_REVIEW"]
    if fail:
        status = "FAIL"
    elif review:
        status = "NEEDS_REVIEW"
    else:
        status = "PASS"
    return {
        "STATUS": status,
        "fail_count": len(fail),
        "review_count": len(review),
        "issues": issues,
        "APPROVED": status == "PASS",
    }


def validate_brief(brief: Dict[str, Any], phase: str) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    if brief.get("phase") != phase:
        issues.append(_issue("FAIL", "phase_mismatch", f"brief.phase={brief.get('phase')} != {phase}"))

    home_players = (brief.get("players") or {}).get("home") or []
    away_players = (brief.get("players") or {}).get("away") or []
    if len(home_players) < 5 or len(away_players) < 5:
        issues.append(_issue("FAIL", "roster_too_thin", f"球员卡过少 home={len(home_players)} away={len(away_players)}"))

    for side in ("home", "away"):
        team = (brief.get("teams") or {}).get(side) or {}
        issues.extend(validate_metric_card_payload(team, require_expected=(phase in ("pre", "live", "post")), phase=phase))
        for p in brief.get("players", {}).get(side, []) or []:
            issues.extend(validate_metric_card_payload(p, require_expected=True, phase=phase))

    insights = brief.get("insights") or []
    if len(insights) < 3:
        issues.append(_issue("FAIL", "insights_too_few", f"洞察过少: {len(insights)}"))
    issues.extend(validate_insights(insights))
    issues.extend(validate_crosscheck(brief.get("crosscheck") or {}))
    issues.extend(validate_manual_veto(brief))

    radars = brief.get("radars") or {}
    team_radars = radars.get("teams") or {}
    player_radars = radars.get("players") or {}
    if len(team_radars) < 2:
        issues.append(_issue("FAIL", "team_radars_missing", f"球队雷达不足: {len(team_radars)}"))
    if len(player_radars) < 8:
        issues.append(_issue("FAIL", "player_radars_missing", f"球员雷达不足: {len(player_radars)}"))

    base_states = ["long", "expected"]
    actual_overlay_n = 0
    updated_overlay_n = 0

    for key, radar in player_radars.items():
        if "overlays" in radar:
            for st in base_states:
                if st not in radar["overlays"]:
                    issues.append(_issue("FAIL", "radar_overlay_missing", f"{key} 缺 overlay {st}", key))
                    continue
                issues.extend(validate_radar(radar["overlays"][st]))
            for st in ("actual", "updated_long"):
                if st not in radar["overlays"]:
                    continue
                axes = radar["overlays"][st].get("axes") or []
                numeric = sum(1 for a in axes if isinstance(a.get("score_0_100"), (int, float)))
                if numeric < 3:
                    issues.append(_issue("FAIL", "radar_state_too_empty", f"{key}.{st} 可用轴过少:{numeric}", key))
                if st == "actual":
                    actual_overlay_n += 1
                if st == "updated_long":
                    updated_overlay_n += 1
        else:
            issues.extend(validate_radar(radar))
    for key, radar in team_radars.items():
        issues.extend(validate_radar(radar))

    # Phase-specific Actual coverage
    actual_rating_n = 0
    four_state_n = 0
    for p in home_players + away_players:
        r = (p.get("metrics") or {}).get("rating_avg_15m") or {}
        if r.get("actual") is not None:
            actual_rating_n += 1
            if all(r.get(k) is not None for k in ("long", "expected", "actual", "updated_long")):
                four_state_n += 1
    if phase == "live" and actual_rating_n < 6:
        issues.append(_issue("FAIL", "live_actual_coverage", f"赛中评分 Actual 覆盖不足: {actual_rating_n}"))
    if phase == "live" and actual_overlay_n < 6:
        issues.append(_issue("FAIL", "live_actual_radar_coverage", f"赛中 Actual 雷达覆盖不足: {actual_overlay_n}"))
    if phase == "post" and four_state_n < 6:
        issues.append(_issue("FAIL", "post_four_state_coverage", f"赛后四态评分人数不足: {four_state_n}"))
    if phase == "post" and (actual_overlay_n < 6 or updated_overlay_n < 6):
        issues.append(
            _issue(
                "FAIL",
                "post_radar_four_state_coverage",
                f"赛后 Actual/UpdatedLong 雷达不足: actual={actual_overlay_n} updated={updated_overlay_n}",
            )
        )
    if phase == "live":
        prov = (brief.get("appendix") or {}).get("provisional")
        if prov is not True:
            issues.append(_issue("FAIL", "live_not_provisional", "赛中 brief 未标记 provisional=True"))

    traced = 0
    for p in home_players + away_players:
        for mv in (p.get("metrics") or {}).values():
            if mv.get("source_long"):
                traced += 1
    if traced < 5:
        issues.append(_issue("FAIL", "insufficient_trace", f"可追溯 source_long 过少: {traced}"))

    # Ability-first sections required
    sections = brief.get("sections") or {}
    for key in ("1_provenance", "2_ability_gap", "4_radar_wall", "5_insights", "6_crosscheck", "8_manual_veto"):
        if key not in sections:
            issues.append(_issue("FAIL", "section_missing", f"缺定稿章节 {key}"))

    result = summarize(issues)
    result["phase"] = phase
    result["fixture"] = brief.get("fixture")
    return result


def validate_scout_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    mode = payload.get("mode")
    if mode not in ("player", "compare", "rank", "matchup_gaps"):
        issues.append(_issue("FAIL", "bad_mode", f"未知 scout mode: {mode}"))
    if mode == "player":
        issues.extend(validate_metric_card_payload(payload.get("player") or {}))
        if payload.get("radar"):
            issues.extend(validate_radar(payload["radar"]))
    if mode == "compare":
        for i, p in enumerate(payload.get("players") or []):
            issues.extend(validate_metric_card_payload(p))
        if len(payload.get("players") or []) < 2:
            issues.append(_issue("FAIL", "compare_need_two", "compare 至少需要两名球员"))
    if mode == "rank":
        rows = payload.get("rows") or []
        if len(rows) < 1:
            issues.append(_issue("FAIL", "rank_empty", "排名结果为空"))
        for i, r in enumerate(rows):
            if r.get("value") is None:
                issues.append(_issue("FAIL", "rank_null_value", "排名值空", f"rows[{i}]"))
            if r.get("window_mins") is None:
                issues.append(_issue("NEEDS_REVIEW", "rank_missing_minutes", "排名未标注窗口分钟", f"rows[{i}]"))
    if mode == "matchup_gaps":
        issues.extend(validate_crosscheck(payload.get("crosscheck") or {}))
    return summarize(issues)
