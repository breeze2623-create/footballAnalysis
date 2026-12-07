"""In-match snapshot briefing: Actual(provisional) vs Expected.

Reuses live_half_analyzer outputs when available; raw HT match JSON is fallback.
Does not run a realtime poller — on-demand only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.briefing.common import assemble_brief, write_brief
from src.core.expectancy import build_expected_roster
from src.core.metric_card import MetricValue


def _load_ht_player_actuals(ht_path: Path) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, Any]]:
    """Map HT analyzer output or raw match HT into provisional actual stubs."""
    data = json.loads(ht_path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    legacy_appendix: Dict[str, Any] = {}

    players_block = data.get("engine1_live_1h_players_4lines")
    if players_block:
        for side in players_block.values():
            for p in side.get("starters", []) or []:
                name = p["player_name"]
                row = {
                    "gs_weighted_xg_p90": float(p.get("xg_1h") or 0) * 2.0,
                    "gs_weighted_xa_p90": float(p.get("xa_1h") or 0) * 2.0,
                    "chances_created_p90": float(p.get("chances_created_1h") or 0) * 2.0,
                    "def_actions_p90": float(p.get("def_actions_1h") or 0) * 2.0,
                    "dribbled_past_p90": float(p.get("dribbled_past_1h") or 0) * 2.0,
                    "possession_lost_p90": float(p.get("dispossessed_1h") or 0) * 2.0,
                }
                ht_rating = p.get("ht_rating")
                if ht_rating is not None:
                    try:
                        hr = float(ht_rating)
                    except (TypeError, ValueError):
                        hr = None
                    if hr is not None and 5.0 <= hr <= 10.0:
                        row["rating_avg_15m"] = hr
                out[name] = row
        # Appendix-only excerpts from legacy live analyzer (not main narrative).
        legacy_appendix = {
            "source": "live_half_analyzer",
            "team_funnel_keys": list((data.get("engine1_live_1h_team_funnel") or {}).keys())[:12],
            "fatigue_sim_note": "engine2_live_fatigue_and_2h_sim 仅附录；能力解读以 Long/Expected/Actual 为准",
            "manual_gate_reminder": data.get("manual_gate_reminder"),
        }
        return out, "live_half_analyzer", legacy_appendix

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
    return out, "raw_match_ht", {"source": "raw_fotmob_ht", "note": "缺少 live_half_analyzer 结构时的降级路径"}


def build_live_brief(
    home_key: str,
    away_key: str,
    snapshot_path: str,
) -> Dict[str, Any]:
    home_players = build_expected_roster(home_key, away_key)
    away_players = build_expected_roster(away_key, home_key)
    actuals, source_kind, legacy = _load_ht_player_actuals(Path(snapshot_path))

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
    }
    brief = assemble_brief("live", home_key, away_key, home_players, away_players, extras=appendix)
    path = write_brief(brief, home_key, away_key, "live")
    brief["output_path"] = str(path)
    val_path = Path("outputs/briefs") / f"_validate_live_{home_key}_vs_{away_key}.json"
    val_path.write_text(json.dumps(brief["validation"], ensure_ascii=False, indent=2), encoding="utf-8")
    return brief
