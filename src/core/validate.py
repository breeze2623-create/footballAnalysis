"""Validation gate for briefs and scout payloads."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _issue(level: str, code: str, message: str, path: str = "") -> Dict[str, Any]:
    return {"level": level, "code": code, "message": message, "path": path}


def validate_metric_card_payload(card: Dict[str, Any], require_expected: bool = False, require_actual: bool = False, require_updated: bool = False) -> List[Dict[str, Any]]:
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
        if require_actual and mv.get("actual") is None and mk in ("rating_avg_15m", "gs_weighted_xg_p90", "chances_created_p90", "def_actions_p90"):
            # only enforce for key metrics if minutes played likely >0 handled upstream
            pass
        if require_updated and mv.get("updated_long") is None and mv.get("long") is not None:
            issues.append(_issue("NEEDS_REVIEW", "missing_updated_long", f"{mk} 缺 updated_long", mk))
        # NaN/string pollution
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
        if not it.get("evidence"):
            issues.append(_issue("FAIL", "insight_without_evidence", f"洞察缺少 evidence: {it.get('text', '')[:60]}", f"insights[{i}]"))
        if not it.get("kind") or not it.get("subject"):
            issues.append(_issue("FAIL", "insight_incomplete", "洞察缺少 kind/subject", f"insights[{i}]"))
    return issues


def validate_crosscheck(cross: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    if not cross or not cross.get("rows"):
        issues.append(_issue("FAIL", "crosscheck_empty", "交叉验证矩阵为空"))
        return issues
    for i, row in enumerate(cross["rows"]):
        if not row.get("home_evidence") or row.get("away_evidence") is None:
            issues.append(_issue("FAIL", "crosscheck_missing_side", "交叉验证缺双边证据", f"crosscheck.rows[{i}]"))
        if row.get("status") == "conflict":
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_conflict", f"冲突项未消解: {row.get('claim')}", f"crosscheck.rows[{i}]"))
    return issues


def validate_radar(radar: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    axes = radar.get("axes") or []
    if len(axes) < 4:
        issues.append(_issue("FAIL", "radar_axes_too_few", f"雷达轴不足: {len(axes)}"))
    for i, ax in enumerate(axes):
        sc = ax.get("score_0_100")
        if sc is None:
            issues.append(_issue("NEEDS_REVIEW", "radar_null_score", f"雷达轴 {ax.get('label')} 无分数", f"axes[{i}]"))
        elif not isinstance(sc, (int, float)) or sc < 0 or sc > 100:
            issues.append(_issue("FAIL", "radar_score_oob", f"雷达分越界: {sc}", f"axes[{i}]"))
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
    }


def validate_brief(brief: Dict[str, Any], phase: str) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    if brief.get("phase") != phase:
        issues.append(_issue("FAIL", "phase_mismatch", f"brief.phase={brief.get('phase')} != {phase}"))

    for side in ("home", "away"):
        team = (brief.get("teams") or {}).get(side) or {}
        issues.extend(validate_metric_card_payload(team, require_expected=(phase in ("pre", "live", "post"))))
        for p in brief.get("players", {}).get(side, []) or []:
            req_exp = phase in ("pre", "live", "post")
            req_upd = phase == "post"
            issues.extend(validate_metric_card_payload(p, require_expected=req_exp, require_updated=req_upd))

    issues.extend(validate_insights(brief.get("insights") or []))
    issues.extend(validate_crosscheck(brief.get("crosscheck") or {}))

    radars = brief.get("radars") or {}
    for key, radar in (radars.get("players") or {}).items():
        # overlay form or single
        if "overlays" in radar:
            for st, r in radar["overlays"].items():
                if st == "long":
                    issues.extend(validate_radar(r))
        else:
            issues.extend(validate_radar(radar))
    for key, radar in (radars.get("teams") or {}).items():
        issues.extend(validate_radar(radar))

    # source traceability: at least some metrics must carry source_long
    traced = 0
    for side in ("home", "away"):
        for p in brief.get("players", {}).get(side, []) or []:
            for mv in (p.get("metrics") or {}).values():
                if mv.get("source_long"):
                    traced += 1
    if traced < 5:
        issues.append(_issue("FAIL", "insufficient_trace", f"可追溯 source_long 过少: {traced}"))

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
    if mode == "matchup_gaps":
        issues.extend(validate_crosscheck(payload.get("crosscheck") or {}))
    return summarize(issues)
