"""Post-match briefing with four-state player cards.

Reuses FT snapshot + optional post_match_audit as appendix.
UpdatedLong offline path uses reproducible minute-weighted blend; full re-analyze
should overwrite when DuckDB sync is available.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.briefing.common import assemble_brief, write_brief
from src.core.expectancy import build_expected_roster
from src.core.metric_card import MetricValue


def _flat_player_stats(pdata: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for sec in pdata.get("stats", []) or []:
        for k, v in (sec.get("stats") or {}).items():
            if isinstance(v, dict):
                st = v.get("stat")
                if isinstance(st, dict) and "total" in st:
                    flat[str(v.get("key") or k)] = st
                else:
                    flat[str(v.get("key") or k)] = st.get("value") if isinstance(st, dict) else v
            else:
                flat[str(k)] = v
    return flat


def _num_or_none(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, dict):
        if "value" in v:
            v = v.get("value")
        elif "total" in v:
            # present-but-zero totals still count as observed
            try:
                return float(v.get("total"))
            except (TypeError, ValueError):
                return None
        else:
            return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_ft_actuals(ft_path: Path) -> Dict[str, Dict[str, float]]:
    data = json.loads(ft_path.read_text(encoding="utf-8"))
    pstats = data.get("content", {}).get("playerStats", {}) or {}
    out: Dict[str, Dict[str, float]] = {}
    for _, pdata in pstats.items():
        flat = _flat_player_stats(pdata)
        mins = _num_or_none(flat.get("minutes_played"))
        if mins is None or mins <= 0:
            mins = 90.0 if flat.get("rating_title") is not None else 0.0
        if mins <= 0:
            continue
        scale = 90.0 / mins
        # rating_title may be absent for short cameos — NEVER invent 0.0 as an Actual rating.
        rating = _num_or_none(flat.get("rating_title"))
        if rating is not None and (rating <= 0.0 or rating > 10.0):
            rating = None

        def _obs(key: str) -> Optional[float]:
            """Only emit Actual when the source field is present (missing ≠ 0)."""
            if key not in flat:
                return None
            return _num_or_none(flat.get(key))

        xg = _obs("expected_goals")
        xa = _obs("expected_assists")
        cc = _obs("chances_created")
        prog = _obs("passes_into_final_third")
        drib_n = _obs("dribbles_succeeded")
        disp = _obs("dispossessed")
        dp = _obs("dribbled_past")
        tck = _obs("matchstats.headers.tackles")
        inter = _obs("interceptions")
        blocks = _obs("shot_blocks")
        aerial_n = _obs("aerials_won")
        fouled = _obs("was_fouled")
        gp = _obs("goals_prevented")
        xgot = _obs("expected_goals_on_target_variant")

        row: Dict[str, float] = {"_minutes": mins}
        if xg is not None:
            row["gs_weighted_xg_p90"] = round(xg * scale, 4)
        if xa is not None:
            row["gs_weighted_xa_p90"] = round(xa * scale, 4)
        if cc is not None:
            row["chances_created_p90"] = round(cc * scale, 4)
        if prog is not None:
            row["progression_passes_p90"] = round(prog * scale, 4)
        if drib_n is not None:
            row["dribbles_succ_p90"] = round(drib_n * scale, 4)
        if disp is not None:
            row["possession_lost_p90"] = round(disp * scale, 4)
        if dp is not None:
            row["dribbled_past_p90"] = round(dp * scale, 4)
        def_parts = [v for v in (tck, inter, blocks) if v is not None]
        if def_parts:
            row["def_actions_p90"] = round(sum(def_parts) * scale, 4)
        if aerial_n is not None:
            row["aerials_won_p90"] = round(aerial_n * scale, 4)
        if fouled is not None:
            row["fouls_drawn_p90"] = round(fouled * scale, 4)
        if xgot is not None and xg is not None:
            row["finishing_xgot_minus_xg"] = round(xgot - xg, 4)
        if gp is not None:
            row["gk_goals_prevented"] = gp
        if rating is not None:
            row["rating_avg_15m"] = rating
        out[str(pdata.get("name"))] = row
    return out


def _minute_weighted_blend(long_v: Optional[float], actual_v: Optional[float], window_mins: int, match_mins: float) -> Optional[float]:
    """Reproducible offline blend. Not a Bayesian posterior — name must stay honest."""
    if long_v is None and actual_v is None:
        return None
    if long_v is None:
        return actual_v
    if actual_v is None:
        return None  # no observation ⇒ do not fabricate UpdatedLong
    w = max(window_mins, 1)
    m = max(match_mins, 1.0)
    return round((long_v * w + actual_v * m) / (w + m), 4)


def _parse_match_story(ft_path: Path) -> Dict[str, Any]:
    data = json.loads(ft_path.read_text(encoding="utf-8"))
    content = data.get("content") or {}
    lineup = content.get("lineup") or {}
    home_lu = lineup.get("homeTeam") or {}
    away_lu = lineup.get("awayTeam") or {}
    home_starters = [p.get("name") for p in (home_lu.get("starters") or []) if p.get("name")]
    away_starters = [p.get("name") for p in (away_lu.get("starters") or []) if p.get("name")]
    events = (((content.get("matchFacts") or {}).get("events") or {}).get("events")) or []
    goals: List[Dict[str, Any]] = []
    cards: List[Dict[str, Any]] = []
    final_home = final_away = None
    for e in events:
        if e.get("type") == "Goal":
            ns = e.get("newScore")
            score_obj: Dict[str, Any]
            if isinstance(ns, dict):
                score_obj = {"home": ns.get("home"), "away": ns.get("away")}
            elif isinstance(ns, (list, tuple)) and len(ns) >= 2:
                score_obj = {"home": ns[0], "away": ns[1]}
            else:
                score_obj = {"home": e.get("homeScore"), "away": e.get("awayScore")}
            goals.append({
                "minute": e.get("time"),
                "player": (e.get("player") or {}).get("name") or e.get("fullName"),
                "is_home": e.get("isHome"),
                "description": e.get("goalDescription"),
                "score": score_obj,
            })
            # Prefer newScore; FotMob often leaves homeScore/awayScore stuck at 0 on Goal events.
            if score_obj.get("home") is not None:
                final_home = score_obj["home"]
            if score_obj.get("away") is not None:
                final_away = score_obj["away"]
        if e.get("type") == "Card" or e.get("card"):
            cards.append({
                "minute": e.get("time"),
                "player": (e.get("player") or {}).get("name"),
                "card": e.get("card"),
                "is_home": e.get("isHome"),
            })
    # played minutes order for priority (starters first, then subs with minutes)
    actuals = _parse_ft_actuals(ft_path)
    played = sorted(
        ((n, float(v.get("_minutes") or 0)) for n, v in actuals.items()),
        key=lambda x: -x[1],
    )
    return {
        "home_team": home_lu.get("name"),
        "away_team": away_lu.get("name"),
        "home_formation": home_lu.get("formation"),
        "away_formation": away_lu.get("formation"),
        "home_starters": home_starters,
        "away_starters": away_starters,
        "score": {"home": final_home, "away": final_away},
        "goals": goals,
        "cards": cards,
        "played_by_minutes": [{"player_name": n, "minutes": m} for n, m in played],
        "source": str(ft_path),
    }


def _priority_from_story(
    story: Dict[str, Any],
    side: str,
    roster_names: set,
) -> List[str]:
    """Build side-local match XI. Never leak the other team's played minutes into this list."""
    starters = [n for n in (story.get(f"{side}_starters") or []) if n in roster_names]
    starter_set = set(starters)
    extras = [
        row["player_name"]
        for row in story.get("played_by_minutes") or []
        if row["player_name"] in roster_names
        and row["player_name"] not in starter_set
        and float(row.get("minutes") or 0) > 0
    ]
    return starters + extras


def build_post_brief(
    home_key: str,
    away_key: str,
    ft_snapshot_path: str,
    audit_path: Optional[str] = None,
    *,
    offline_fixture_acceptance: bool = False,
) -> Dict[str, Any]:
    home_players = build_expected_roster(home_key, away_key)
    away_players = build_expected_roster(away_key, home_key)
    actuals = _parse_ft_actuals(Path(ft_snapshot_path))
    story = _parse_match_story(Path(ft_snapshot_path))
    home_names = {c.player_name for c in home_players}
    away_names = {c.player_name for c in away_players}
    home_priority = _priority_from_story(story, "home", home_names)
    away_priority = _priority_from_story(story, "away", away_names)
    # If lineup names missing, fall back to observed FT minutes on each roster.
    if not home_priority:
        home_priority = [n for n, _ in sorted(
            ((n, float(v.get("_minutes") or 0)) for n, v in actuals.items() if n in home_names),
            key=lambda x: -x[1],
        )]
    if not away_priority:
        away_priority = [n for n, _ in sorted(
            ((n, float(v.get("_minutes") or 0)) for n, v in actuals.items() if n in away_names),
            key=lambda x: -x[1],
        )]

    for card in home_players + away_players:
        act = actuals.get(card.player_name)
        if not act:
            # Nonparticipant / unmatched name: leave UpdatedLong null with explicit reason.
            for mv in card.metrics.values():
                mv.updated_long = None
                mv.source_updated_long = ""
                mv.quality = "not_observed"
                mv.missing_reason = "not_observed_no_ft_row"
            continue
        match_mins = float(act.get("_minutes", 90))
        observed_keys = set()
        for k, v in act.items():
            if k.startswith("_"):
                continue
            if k not in card.metrics:
                card.metrics[k] = MetricValue(long=None, expected=None, kind="raw")
            mv = card.metrics[k]
            mv.actual = round(float(v), 4)
            mv.source_actual = f"ft:{ft_snapshot_path}"
            mv.match_minutes = match_mins
            mv.quality = "ok"
            mv.missing_reason = ""
            mv.updated_long = _minute_weighted_blend(mv.long, mv.actual, card.window_mins, match_mins)
            mv.source_updated_long = (
                "minute_weighted_blend(long, actual, minutes)" if mv.updated_long is not None else ""
            )
            observed_keys.add(k)
        # Metrics without an observed Actual stay null UpdatedLong (not identity).
        for k, mv in card.metrics.items():
            if k in observed_keys:
                continue
            mv.updated_long = None
            mv.source_updated_long = ""
            if not mv.missing_reason:
                mv.missing_reason = "not_observed_for_metric"
            if mv.quality == "ok" and mv.actual is None:
                mv.quality = "not_observed"

    appendix: Dict[str, Any] = {
        "ft_snapshot_path": ft_snapshot_path,
        "updated_long_method": (
            "minute_weighted_blend(long, actual, minutes) — offline reproducible approximation; "
            "NOT a Bayesian posterior. Full re-sync + analyze should overwrite; never hand-edit."
        ),
        "role": "赛后能力兑现与长期修正",
        "legacy_post_match_audit": "可选附录；Brier/LogLoss 等模型自检不得压过四态主叙事",
        "design_amendments": "docs/DESIGN_AMENDMENTS_V2.2.md",
        "selection_policy": "post uses FT starters + significant-minute subs, not season-minutes XI",
        "match_xi": {"home": home_priority, "away": away_priority},
    }
    if audit_path and Path(audit_path).exists():
        audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
        appendix["audit_summary"] = {
            "source": audit_path,
            "final_score": audit.get("meta", {}).get("final_score"),
            "opta_live_vs_post_xg_drift": audit.get("opta_live_vs_post_audit_1h_xg_drift"),
            "scoring_rules_excerpt": {
                k: v for k, v in (audit.get("proper_scoring_rules_1x2") or {}).items()
                if k in ("pre_match_model_2_dual_engine", "ht_model_b_bayesian_posterior")
            },
            "key_players_ht_vs_ft": audit.get("key_players_ht_vs_ft_audit"),
        }

    brief = assemble_brief(
        "post",
        home_key,
        away_key,
        home_players,
        away_players,
        extras=appendix,
        clear_manual_veto_for_offline=offline_fixture_acceptance,
        home_priority_names=home_priority,
        away_priority_names=away_priority,
    )
    # Match story belongs in main sections (coach-facing), not only appendix.
    brief["sections"]["2b_match_story"] = {
        "score": story.get("score"),
        "goals": story.get("goals"),
        "cards": story.get("cards"),
        "formations": {
            "home": story.get("home_formation"),
            "away": story.get("away_formation"),
        },
        "home_starters": story.get("home_starters"),
        "away_starters": story.get("away_starters"),
        "note": "赛果/进球/红黄牌是兑现语境；能力主轴仍看四态 MetricCard + 雷达。",
        "source_path": story.get("source"),
    }
    brief["match_story"] = brief["sections"]["2b_match_story"]
    # Re-validate after section injection.
    from src.core.validate import validate_brief

    brief["validation"] = validate_brief(brief, phase="post")
    path = write_brief(brief, home_key, away_key, "post")
    brief["output_path"] = str(path)
    val_path = Path("outputs/briefs") / f"_validate_post_{home_key}_vs_{away_key}.json"
    val_path.write_text(json.dumps(brief["validation"], ensure_ascii=False, indent=2), encoding="utf-8")
    return brief
