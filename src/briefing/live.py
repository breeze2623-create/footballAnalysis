"""In-match snapshot briefing: Actual(provisional) vs Expected.

Reuses live_half_analyzer outputs when available; raw HT match JSON is fallback.
Does not run a realtime poller — on-demand only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.briefing.common import assemble_brief, write_brief
from src.core.expectancy import build_expected_roster
from src.core.metric_card import MetricValue


def _parse_dribbles_succ(raw: Any) -> Optional[float]:
    """Parse dribbles succeeded. Malformed input → None (missing ≠ invented 0)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    if "/" in s:
        left = s.split("/", 1)[0].strip()
        try:
            return float(left)
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _starter_row_from_ht(p: Dict[str, Any]) -> Dict[str, float]:
    """Map HT analyzer fields; only emit keys that exist on the source row (missing ≠ 0)."""
    row: Dict[str, float] = {}

    def _put(dst: str, src: str, scale: float = 2.0) -> None:
        if src not in p or p.get(src) is None:
            return
        try:
            row[dst] = float(p.get(src)) * scale
        except (TypeError, ValueError):
            return

    _put("gs_weighted_xg_p90", "xg_1h")
    _put("gs_weighted_xa_p90", "xa_1h")
    _put("chances_created_p90", "chances_created_1h")
    _put("def_actions_p90", "def_actions_1h")
    _put("dribbled_past_p90", "dribbled_past_1h")
    _put("possession_lost_p90", "dispossessed_1h")
    _put("fouls_drawn_p90", "fouls_drawn_1h")
    _put("progression_passes_p90", "passes_final3rd_1h")
    if "dribbles_succ_att" in p and p.get("dribbles_succ_att") is not None:
        drib = _parse_dribbles_succ(p.get("dribbles_succ_att"))
        if drib is not None:
            row["dribbles_succ_p90"] = drib * 2.0
    ht_rating = p.get("ht_rating")
    if ht_rating is not None:
        try:
            hr = float(ht_rating)
        except (TypeError, ValueError):
            hr = None
        if hr is not None and 5.0 <= hr <= 10.0:
            row["rating_avg_15m"] = hr
    return row


def _load_ht_player_actuals(
    ht_path: Path,
    home_key: str = "ac_milan",
    away_key: str = "parma",
) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, Any], List[str], List[str]]:
    """Map HT analyzer output or raw match HT into provisional actual stubs.

    Returns actuals, source_kind, legacy_appendix, home_starter_names, away_starter_names.
    """
    data = json.loads(ht_path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    home_starters: List[str] = []
    away_starters: List[str] = []

    players_block = data.get("engine1_live_1h_players_4lines")
    if players_block:
        home_side = players_block.get(home_key) or {}
        away_side = players_block.get(away_key) or {}
        if not home_side or not away_side:
            # Fallback to first two side blocks in insertion order.
            side_vals = list(players_block.values())
            if not home_side and side_vals:
                home_side = side_vals[0]
            if not away_side and len(side_vals) > 1:
                away_side = side_vals[1]
        for p in home_side.get("starters", []) or []:
            home_starters.append(p["player_name"])
            out[p["player_name"]] = _starter_row_from_ht(p)
        for p in away_side.get("starters", []) or []:
            away_starters.append(p["player_name"])
            out[p["player_name"]] = _starter_row_from_ht(p)
        legacy_appendix = {
            "source": "live_half_analyzer",
            "team_funnel_keys": list((data.get("engine1_live_1h_team_funnel") or {}).keys())[:12],
            "fatigue_sim_note": "engine2_live_fatigue_and_2h_sim 仅附录；能力解读以 Long/Expected/Actual 为准",
            "manual_gate_reminder": data.get("manual_gate_reminder"),
            "home_starters": home_starters,
            "away_starters": away_starters,
        }
        return out, "live_half_analyzer", legacy_appendix, home_starters, away_starters

    pstats = data.get("content", {}).get("playerStats", {}) or {}
    for _, pdata in pstats.items():
        name = str(pdata.get("name", ""))
        flat = {}
        for sec in pdata.get("stats", []) or []:
            for k, v in (sec.get("stats") or {}).items():
                if isinstance(v, dict):
                    st = v.get("stat")
                    flat[v.get("key") or k] = st.get("value") if isinstance(st, dict) else st
        rating = flat.get("rating_title")
        if isinstance(rating, dict):
            rating = rating.get("value")
        if rating is None:
            continue
        out[name] = {"rating_avg_15m": float(rating)}
    return out, "raw_match_ht", {"source": "raw_fotmob_ht", "note": "缺少 live_half_analyzer 结构时的降级路径"}, [], []


def build_live_brief(
    home_key: str,
    away_key: str,
    snapshot_path: str,
    *,
    offline_fixture_acceptance: bool = False,
) -> Dict[str, Any]:
    home_players = build_expected_roster(home_key, away_key)
    away_players = build_expected_roster(away_key, home_key)
    actuals, source_kind, legacy, home_starters, away_starters = _load_ht_player_actuals(
        Path(snapshot_path), home_key=home_key, away_key=away_key
    )

    if not home_starters or not away_starters:
        home_names = {c.player_name for c in home_players}
        away_names = {c.player_name for c in away_players}
        home_starters = [n for n in actuals if n in home_names]
        away_starters = [n for n in actuals if n in away_names]

    for card in home_players + away_players:
        act = actuals.get(card.player_name)
        if not act:
            continue
        card.notes.append("Actual=provisional（半场/快照，可能被 Opta 事后修正；优先回看 Long）")
        card.confidence = max(0.15, round(card.confidence * 0.85, 3))
        for k, v in act.items():
            if k not in card.metrics:
                card.metrics[k] = MetricValue(long=None, expected=None)
            card.metrics[k].actual = round(float(v), 4)
            card.metrics[k].source_actual = f"provisional:{source_kind}:{snapshot_path}"

    appendix = {
        "snapshot_path": snapshot_path,
        "actual_source": source_kind,
        "provisional": True,
        "provisional_note": "赛中 Actual 可能被 Opta 事后修正；禁止单独用半场噪声改写能力结论。",
        "legacy_live_half_analyzer": legacy,
        "role": "按需快照解读，非实时运维",
        "sim_and_scripts_policy": "2H 条件概率/换人剧本仅附录",
        "match_xi": {"home_starters": home_starters, "away_starters": away_starters},
        "selection_policy": "live uses HT starters from snapshot, not season-minutes XI",
    }
    brief = assemble_brief(
        "live",
        home_key,
        away_key,
        home_players,
        away_players,
        extras=appendix,
        clear_manual_veto_for_offline=offline_fixture_acceptance,
        home_priority_names=home_starters,
        away_priority_names=away_starters,
    )
    path = write_brief(brief, home_key, away_key, "live")
    brief["output_path"] = str(path)
    val_path = Path("outputs/briefs") / f"_validate_live_{home_key}_vs_{away_key}.json"
    val_path.write_text(json.dumps(brief["validation"], ensure_ascii=False, indent=2), encoding="utf-8")
    return brief
