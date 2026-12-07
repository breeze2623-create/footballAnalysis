"""Validation gate for briefs and scout payloads."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def _issue(level: str, code: str, message: str, path: str = "") -> Dict[str, Any]:
    return {"level": level, "code": code, "message": message, "path": path}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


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

        # Phase legality
        if phase == "pre":
            if mv.get("actual") is not None:
                issues.append(_issue("FAIL", "phase_illegal_actual", f"pre 阶段不得有 Actual: {mk}", mk))
            if mv.get("updated_long") is not None:
                issues.append(_issue("FAIL", "phase_illegal_updated", f"pre 阶段不得有 UpdatedLong: {mk}", mk))
        if phase == "live" and mv.get("updated_long") is not None:
            issues.append(_issue("FAIL", "phase_illegal_updated", f"live 阶段不得有 UpdatedLong: {mk}", mk))

        # Fake zero rating is always FAIL (missing must stay null).
        if mk == "rating_avg_15m" and mv.get("actual") == 0.0:
            issues.append(_issue("FAIL", "fake_zero_rating_actual", "rating Actual=0.0 视为数据腐蚀（缺评分不得填0）", mk))
        if mk == "rating_avg_15m" and mv.get("long") == 0.0:
            issues.append(_issue("FAIL", "fake_zero_rating_long", "rating Long=0.0 视为数据腐蚀（缺评分不得填0）", mk))

        # Unconditional: no UpdatedLong without Actual observation
        if mv.get("updated_long") is not None and mv.get("actual") is None:
            issues.append(_issue("FAIL", "updated_without_observation", f"{mk} UpdatedLong 无 Actual 观测", mk))
        if require_updated and mv.get("actual") is not None and mv.get("updated_long") is None and mv.get("long") is not None:
            issues.append(_issue("FAIL", "missing_updated_after_actual", f"{mk} 有 actual 却缺 updated_long", mk))

        for st in ("long", "expected", "actual", "updated_long"):
            v = mv.get(st)
            if v is None:
                continue
            if not _is_number(v):
                issues.append(_issue("FAIL", "non_finite_metric", f"{mk}.{st} 非有限数值: {v}", mk))
                continue
            if mk == "rating_avg_15m" and st in ("long", "expected", "actual", "updated_long"):
                if float(v) <= 0.0 or float(v) > 10.0:
                    issues.append(_issue("FAIL", "rating_oob", f"{mk}.{st}={v} 超出评分域", mk))
        if mv.get("actual") is not None and not str(mv.get("source_actual") or "").strip():
            issues.append(_issue("FAIL", "actual_missing_source", f"{mk} 有 Actual 但缺 source_actual", mk))
        if mv.get("updated_long") is not None and not str(mv.get("source_updated_long") or "").strip():
            issues.append(_issue("FAIL", "updated_missing_source", f"{mk} 有 UpdatedLong 但缺 source_updated_long", mk))
    return issues


def validate_insights(insights: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues = []
    for i, it in enumerate(insights or []):
        ev = it.get("evidence")
        if not ev or not isinstance(ev, dict):
            issues.append(_issue("FAIL", "insight_without_evidence", f"洞察缺少 evidence: {it.get('text', '')[:60]}", f"insights[{i}]"))
        else:
            has_numeric = any(_is_number(v) for v in ev.values())
            src = ev.get("source") or ev.get("source_path") or ev.get("source_long")
            if not has_numeric:
                issues.append(_issue("FAIL", "insight_evidence_no_numeric", "evidence 缺少数值锚点", f"insights[{i}]"))
            if src is None or (isinstance(src, str) and not src.strip()):
                issues.append(_issue("FAIL", "insight_evidence_no_source", "evidence 缺少有效 source/source_path", f"insights[{i}]"))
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
            continue
        if not isinstance(he, dict) or not he or not any(_is_number(v) or (isinstance(v, str) and v.strip()) for v in he.values()):
            issues.append(_issue("FAIL", "crosscheck_empty_home_evidence", "主队证据为空/无效", f"crosscheck.rows[{i}]"))
        if not isinstance(ae, dict) or not ae or not any(_is_number(v) or (isinstance(v, str) and v.strip()) for v in ae.values()):
            issues.append(_issue("FAIL", "crosscheck_empty_away_evidence", "客队证据为空/无效", f"crosscheck.rows[{i}]"))
        # Placeholder string-only opponent evidence is not acceptable as sole away proof
        if isinstance(ae, dict) and set(ae.keys()) <= {"required"} and "required" in ae:
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_placeholder_away", "客队证据仅为占位说明", f"crosscheck.rows[{i}]"))
        if row.get("status") == "conflict":
            # A collision between the two teams' long-term pictures is a football question for a person,
            # not a data fault: it blocks release (NEEDS_REVIEW) and stays visible, but the report is still readable.
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_conflict", f"冲突项未消解: {row.get('claim')}", f"crosscheck.rows[{i}]"))
        if row.get("status") == "weak":
            issues.append(_issue("NEEDS_REVIEW", "crosscheck_weak", f"弱证据项: {row.get('claim')}", f"crosscheck.rows[{i}]"))
    return issues


def validate_radar(
    radar: Dict[str, Any],
    *,
    min_numeric: int = 4,
    null_score_level: str = "NEEDS_REVIEW",
) -> List[Dict[str, Any]]:
    issues = []
    axes = radar.get("axes") or []
    if len(axes) < 4:
        issues.append(_issue("FAIL", "radar_axes_too_few", f"雷达轴不足: {len(axes)}"))
    numeric = 0
    for i, ax in enumerate(axes):
        sc = ax.get("score_0_100")
        raw = ax.get("raw")
        if raw is not None and not _is_number(raw):
            issues.append(_issue("FAIL", "radar_non_finite_raw", f"雷达轴 {ax.get('label')} raw 非有限值: {raw}", f"axes[{i}]"))
        if sc is None:
            if raw is not None and _is_number(raw):
                issues.append(_issue("FAIL", "radar_null_score_with_raw", f"雷达轴 {ax.get('label')} 有 raw 无分数", f"axes[{i}]"))
            elif null_score_level:
                issues.append(_issue(null_score_level, "radar_null_score", f"雷达轴 {ax.get('label')} 无分数", f"axes[{i}]"))
        elif not _is_number(sc):
            issues.append(_issue("FAIL", "radar_non_finite_score", f"雷达分非有限值: {sc}", f"axes[{i}]"))
        elif float(sc) < 0 or float(sc) > 100:
            issues.append(_issue("FAIL", "radar_score_oob", f"雷达分越界: {sc}", f"axes[{i}]"))
        else:
            numeric += 1
    if numeric < min_numeric:
        issues.append(_issue("FAIL", "radar_numeric_axes_too_few", f"可用雷达轴不足: {numeric}"))
    return issues


def validate_manual_veto(brief: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues = []
    veto = brief.get("manual_veto") or brief.get("sections", {}).get("8_manual_veto") or {}
    checklist = veto.get("checklist") if isinstance(veto, dict) else brief.get("manual_veto_checklist")
    if not checklist or len(checklist) < 10:
        issues.append(_issue("FAIL", "manual_veto_incomplete", "人工否决清单不足10项"))
        return issues
    offline_bot = False
    for i, item in enumerate(checklist):
        if not isinstance(item, dict) or "status" not in item:
            issues.append(_issue("NEEDS_REVIEW", "manual_veto_unstructured", "否决项缺少 status 工作流字段", f"veto[{i}]"))
            break
        if item.get("status") not in ("unchecked", "cleared", "vetoed"):
            issues.append(_issue("FAIL", "manual_veto_bad_status", f"非法 status={item.get('status')}", f"veto[{i}]"))
        if item.get("status") == "cleared":
            if not str(item.get("reviewer") or "").strip():
                issues.append(_issue("FAIL", "manual_veto_cleared_no_reviewer", "cleared 项缺少 reviewer", f"veto[{i}]"))
            if item.get("notes") is None:
                issues.append(_issue("FAIL", "manual_veto_cleared_no_notes", "cleared 项缺少 notes 字段", f"veto[{i}]"))
            if not item.get("timestamp_utc"):
                issues.append(_issue("NEEDS_REVIEW", "manual_veto_cleared_no_timestamp", "cleared 项缺 timestamp", f"veto[{i}]"))
            if str(item.get("reviewer") or "") == "offline_acceptance_bot":
                offline_bot = True
    if any(isinstance(x, dict) and x.get("status") == "unchecked" for x in checklist):
        issues.append(_issue("NEEDS_REVIEW", "manual_veto_pending", "存在未核查人工否决项，禁止 APPROVED 交付"))
    if any(isinstance(x, dict) and x.get("status") == "vetoed" for x in checklist):
        issues.append(_issue("FAIL", "manual_veto_blocked", "人工否决已触发，禁止交付"))
    # Offline bot clearance cannot mint production APPROVED unless explicitly opted in.
    if offline_bot and not (brief.get("appendix") or {}).get("offline_fixture_acceptance"):
        issues.append(_issue("FAIL", "offline_bot_not_opted_in", "offline_acceptance_bot 清票但未标记 offline_fixture_acceptance"))
    return issues


AUDIENCES = ("fan", "coach", "director")
MIN_AUDIENCE_ITEMS = 3


def validate_audience_layer(brief: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A detailed report must be readable by a fan, a coach and a sporting director.

    Each reader needs their own findings, every finding needs numeric evidence
    and a source (same contract as insights), and every carded player needs a
    note for each reader. Missing any of these is a FAIL, not a review item: a
    report that only one audience can read is not the deliverable.
    """
    issues: List[Dict[str, Any]] = []
    views = brief.get("audience_views")
    if not isinstance(views, dict) or not views:
        return [_issue("FAIL", "audience_views_missing", "详细报告缺少三视角（球迷/教练/体育总监）解读层")]
    for aud in AUDIENCES:
        view = views.get(aud)
        items = (view or {}).get("items") if isinstance(view, dict) else None
        if not isinstance(items, list) or len(items) < MIN_AUDIENCE_ITEMS:
            n = len(items) if isinstance(items, list) else 0
            issues.append(_issue("FAIL", "audience_view_thin", f"{aud} 视角要点不足: {n} < {MIN_AUDIENCE_ITEMS}", f"audience_views.{aud}"))
            continue
        for i, it in enumerate(items):
            path = f"audience_views.{aud}.items[{i}]"
            if not isinstance(it, dict):
                issues.append(_issue("FAIL", "audience_item_incomplete", "视角要点不是对象", path))
                continue
            has_body = bool(str(it.get("text") or "").strip()) or bool(it.get("bullets"))
            if not str(it.get("title") or "").strip() or not has_body:
                issues.append(_issue("FAIL", "audience_item_incomplete", "视角要点缺标题或正文", path))
            ev = it.get("evidence")
            if not isinstance(ev, dict) or not ev:
                issues.append(_issue("FAIL", "audience_item_no_evidence", f"视角要点缺 evidence: {it.get('title')}", path))
                continue
            if not any(_is_number(v) for v in ev.values()):
                issues.append(_issue("FAIL", "audience_item_no_numeric", f"视角要点 evidence 缺数值锚点: {it.get('title')}", path))
            if not str(ev.get("source") or "").strip():
                issues.append(_issue("FAIL", "audience_item_no_source", f"视角要点 evidence 缺 source: {it.get('title')}", path))

    notes = brief.get("player_notes") or {}
    missing = []
    for side in ("home", "away"):
        for p in (brief.get("players") or {}).get(side) or []:
            key = f"{p.get('team_key')}:{p.get('player_name')}"
            note = notes.get(key) or {}
            if not all(str(note.get(aud) or "").strip() for aud in AUDIENCES):
                missing.append(key)
    if missing:
        issues.append(_issue(
            "FAIL",
            "player_notes_missing",
            f"{len(missing)} 名球员缺三视角说明: {', '.join(missing[:5])}",
            "player_notes",
        ))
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

    actual_overlay_n = 0
    updated_overlay_n = 0

    for key, radar in player_radars.items():
        if "overlays" in radar:
            overlays = radar["overlays"] or {}
            for st in ("long", "expected"):
                if st not in overlays:
                    issues.append(_issue("FAIL", "radar_overlay_missing", f"{key} 缺 overlay {st}", key))
                    continue
                # Require enough finite axes; individual null vertices are OK if the shape remains usable.
                issues.extend(validate_radar(overlays[st], min_numeric=4, null_score_level=""))
            # Axis schema parity across present overlays (coach-facing overlay must align vertices)
            base = overlays.get("long") or overlays.get("expected")
            base_keys = [a.get("key") for a in ((base or {}).get("axes") or [])]
            for st, ov in overlays.items():
                keys = [a.get("key") for a in (ov.get("axes") or [])]
                if base_keys and keys != base_keys:
                    issues.append(
                        _issue(
                            "FAIL",
                            "radar_overlay_axis_mismatch",
                            f"{key}.{st} 轴序列与 long 不一致 ({len(keys)} vs {len(base_keys)})",
                            key,
                        )
                    )
                if st in ("actual", "updated_long"):
                    # Same axis schema; short cameos may only fill 1–2 delivery axes.
                    # Still reject NaN/OOB; require ≥1 finite score so hollow overlays cannot pass.
                    issues.extend(validate_radar(ov, min_numeric=1, null_score_level=""))
                    if st == "actual":
                        actual_overlay_n += 1
                    else:
                        updated_overlay_n += 1
        else:
            issues.extend(validate_radar(radar))
    for key, radar in team_radars.items():
        issues.extend(validate_radar(radar))

    # Phase-specific Actual coverage — finite numbers only
    actual_rating_n = 0
    four_state_n = 0
    for p in home_players + away_players:
        r = (p.get("metrics") or {}).get("rating_avg_15m") or {}
        if _is_number(r.get("actual")):
            actual_rating_n += 1
            if all(_is_number(r.get(k)) for k in ("long", "expected", "actual", "updated_long")):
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

    sections = brief.get("sections") or {}
    for key in ("1_provenance", "2_ability_gap", "4_radar_wall", "5_insights", "6_crosscheck", "8_manual_veto"):
        if key not in sections:
            issues.append(_issue("FAIL", "section_missing", f"缺定稿章节 {key}"))

    if brief.get("document_kind") == "detailed_report":
        issues.extend(validate_audience_layer(brief))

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
