"""Application-layer ViewModel shaper for 9 real-world match action metrics (Team & Player)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

ACTION_META: List[tuple[str, str, str, bool]] = [
    # (key, label_zh, unit, higher_is_better)
    ("shots", "射门", "次", True),
    ("shots_on_target", "射正", "次", True),
    ("assists", "助攻", "次", True),
    ("key_passes", "关键传球", "次", True),
    ("tackles_won", "抢断", "次", True),
    ("possession_lost", "被抢断/丢球", "次", False),
    ("dribbled_past", "被突破", "次", False),
    ("errors_led_shot", "防守失误", "次", False),
    ("misplaced_passes", "误传", "次", False),
]

_LINE_ZH = {"GK": "门将", "DEF": "后卫", "MID": "中场", "FWD": "前锋"}


def _sf(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return 0.0 if (f != f) else f
    except (TypeError, ValueError):
        return default


def _clean_zero(val: float, digits: int = 2) -> float:
    eps = 0.5 * (10.0 ** (-digits))
    return 0.0 if abs(val) < eps else round(val, digits)


def _fmt_num(val: float, digits: int = 1) -> str:
    c = _clean_zero(val, digits)
    if digits == 0 or abs(c - round(c)) < 1e-6:
        return f"{int(round(c))}"
    return f"{c:.{digits}f}"


def _fmt_signed(val: float, digits: int = 1) -> str:
    c = _clean_zero(val, digits)
    return f"{c:+.{digits}f}"


def build_action_metrics_viewmodel(
    engine3_tactical: Optional[Mapping[str, Any]],
    *,
    mode: str = "preview",
    frozen_team_expected: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Shape Engine 3.5 action_metrics into crisp team & player action tables (zero recomputation)."""
    raw = (engine3_tactical or {}).get("action_metrics") or {}
    if not raw.get("available"):
        return {"available": False, "mode": mode}

    t_exp = dict(raw.get("team_expected") or {})
    if mode == "review" and isinstance(frozen_team_expected, Mapping) and frozen_team_expected:
        for k, _, _, _ in ACTION_META:
            if k in frozen_team_expected and frozen_team_expected[k] is not None:
                t_exp[k] = frozen_team_expected[k]
    t_act = raw.get("team_actual") or {}
    t_del = {} if (mode == "review" and frozen_team_expected) else (raw.get("team_delta") or {})
    is_review = mode == "review" and bool(t_act)

    team_rows: List[Dict[str, Any]] = []
    for key, lbl_zh, unit, higher_good in ACTION_META:
        ev = _clean_zero(_sf(t_exp.get(key)), 2)
        row: Dict[str, Any] = {
            "key": key,
            "label_zh": lbl_zh,
            "unit": unit,
            "higher_is_better": higher_good,
            "expected": ev,
            "expected_str": f"{ev:.1f}" if key not in ("assists", "errors_led_shot") else f"{ev:.2f}",
        }
        if is_review:
            av = _clean_zero(_sf(t_act.get(key)), 2)
            dv = _clean_zero(_sf(t_del.get(key), av - ev), 2)
            good_delta = (dv >= -0.05) if higher_good else (dv <= 0.05)
            row.update(
                {
                    "actual": av,
                    "actual_str": _fmt_num(av, 0),
                    "delta": dv,
                    "delta_str": _fmt_signed(dv, 1 if key not in ("assists", "errors_led_shot") else 2),
                    "tone": "green" if good_delta else "red",
                }
            )
        team_rows.append(row)

    player_rows_vm: List[Dict[str, Any]] = []
    for p in (raw.get("players") or []):
        pe = p.get("expected") or {}
        pa = p.get("actual") or {}
        pd_m = p.get("delta") or {}
        p_entry: Dict[str, Any] = {
            "player_id": p.get("player_id"),
            "player_name": str(p.get("player_name") or ""),
            "line_zh": _LINE_ZH.get(str(p.get("line") or ""), str(p.get("line") or "")),
            "slot_code": str(p.get("slot_code") or ""),
            "is_starter": bool(p.get("is_starter", False)),
            "minutes": int(p.get("minutes") if is_review else (p.get("expected_mins") or 0)),
            "expected": {k: _clean_zero(_sf(pe.get(k)), 2) for k, _, _, _ in ACTION_META},
        }
        if is_review and pa:
            p_entry["actual"] = {k: _clean_zero(_sf(pa.get(k)), 2) for k, _, _, _ in ACTION_META}
            p_entry["delta"] = {k: _clean_zero(_sf(pd_m.get(k)), 2) for k, _, _, _ in ACTION_META}
        player_rows_vm.append(p_entry)

    return {
        "available": True,
        "mode": mode,
        "is_review": is_review,
        "sample_n": int(raw.get("sample_n") or 0),
        "measurement_mode": str(raw.get("measurement_mode") or "direct"),
        "action_columns": [{"key": k, "label_zh": l} for k, l, _, _ in ACTION_META],
        "team_rows": team_rows,
        "players": player_rows_vm,
    }
