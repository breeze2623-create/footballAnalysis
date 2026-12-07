"""Post-match briefing with four-state player cards.

Reuses FT snapshot + optional post_match_audit as appendix.
UpdatedLong offline path uses reproducible minute-weighted blend; full re-analyze
should overwrite when DuckDB sync is available.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


CUMULATIVE_METRICS = ("finishing_xgot_minus_xg", "gk_goals_prevented")
RATING_MIN_MINUTES = 45.0


def _updated_long(key: str, long_v: Optional[float], actual_v: Optional[float], window_mins: int, match_mins: float) -> Tuple[Optional[float], str]:
    """UpdatedLong and the rule that produced it.

    Running totals take the match value on top; a minute-weighted mean of a multi-match total
    and a single-match value would shrink the total and can even move it the wrong way.
    The average rating only counts appearances of at least 45 minutes, so shorter ones leave it unchanged.
    """
    if long_v is None or actual_v is None:
        value = _minute_weighted_blend(long_v, actual_v, window_mins, match_mins)
        return value, ("minute_weighted_blend(long, actual, minutes)" if value is not None else "")
    if key in CUMULATIVE_METRICS:
        return round(long_v + actual_v, 4), "cumulative_add(long, actual)"
    if key == "rating_avg_15m" and match_mins < RATING_MIN_MINUTES:
        return long_v, "unchanged(appearance under 45 minutes is outside the average rating)"
    return _minute_weighted_blend(long_v, actual_v, window_mins, match_mins), "minute_weighted_blend(long, actual, minutes)"


def _minute_label(event: Dict[str, Any]) -> str:
    """'90+5' for added time; the provider's plain minute otherwise."""
    extra = event.get("overloadTime")
    if isinstance(extra, int) and extra > 0:
        return f"{event.get('time')}+{extra}"
    return str(event.get("time"))


def _parse_match_story(ft_path: Path) -> Dict[str, Any]:
    data = json.loads(ft_path.read_text(encoding="utf-8"))
    content = data.get("content") or {}
    lineup = content.get("lineup") or {}
    home_lu = lineup.get("homeTeam") or {}
    away_lu = lineup.get("awayTeam") or {}
    home_starters = [p.get("name") for p in (home_lu.get("starters") or []) if p.get("name")]
    away_starters = [p.get("name") for p in (away_lu.get("starters") or []) if p.get("name")]
    match_facts = content.get("matchFacts") or {}
    events = ((match_facts.get("events") or {}).get("events")) or []
    goals: List[Dict[str, Any]] = []
    cards: List[Dict[str, Any]] = []
    substitutions: List[Dict[str, Any]] = []
    final_home = final_away = None
    for e in events:
        if e.get("type") == "Substitution":
            swap = e.get("swap") or []
            # FotMob lists the player coming on first, then the player going off.
            if len(swap) >= 2 and swap[0].get("name") and swap[1].get("name"):
                substitutions.append({
                    "minute": e.get("time"),
                    "injured_out": bool(e.get("injuredPlayerOut")),
                    "is_home": e.get("isHome"),
                    "player_in": swap[0].get("name"),
                    "player_out": swap[1].get("name"),
                })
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
                "minute_label": _minute_label(e),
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
                "minute_label": _minute_label(e),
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
    # The match header is the authoritative score (it also covers 0-0, where no
    # goal event exists). Goal events are the fallback, never an assumed 0-0.
    header_teams = (data.get("header") or {}).get("teams") or []
    score_source = "goal_events"
    if len(header_teams) >= 2:
        hs, as_ = header_teams[0].get("score"), header_teams[1].get("score")
        if isinstance(hs, int) and isinstance(as_, int):
            final_home, final_away, score_source = hs, as_, "match_header"

    return {
        "score_source": score_source,
        "home_team": home_lu.get("name"),
        "away_team": away_lu.get("name"),
        "home_formation": home_lu.get("formation"),
        "away_formation": away_lu.get("formation"),
        "home_starters": home_starters,
        "away_starters": away_starters,
        "score": {"home": final_home, "away": final_away},
        "goals": goals,
        "cards": cards,
        "substitutions": substitutions,
        "team_stats": _parse_team_stats(content),
        "context": _parse_match_context(data),
        "player_of_the_match": _parse_potm(match_facts),
        "coaches": {
            "home": (home_lu.get("coach") or {}).get("name"),
            "away": (away_lu.get("coach") or {}).get("name"),
        },
        "unavailable": {
            "home": _parse_unavailable(home_lu),
            "away": _parse_unavailable(away_lu),
        },
        "played_by_minutes": [{"player_name": n, "minutes": m} for n, m in played],
        "source": str(ft_path),
    }


def _parse_team_stats(content: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Full-match team stats exactly as published: one group per stat family, values untouched."""
    periods = (content.get("stats") or {}).get("Periods") or {}
    groups = []
    for grp in (periods.get("All") or {}).get("stats") or []:
        rows = []
        for s in grp.get("stats") or []:
            vals = s.get("stats") or []
            if s.get("type") == "title" or len(vals) < 2 or (vals[0] is None and vals[1] is None):
                continue
            rows.append({"key": s.get("key"), "title": s.get("title"), "home": vals[0], "away": vals[1]})
        if rows:
            groups.append({"key": grp.get("key"), "title": grp.get("title"), "rows": rows})
    return groups


def _parse_match_context(data: Dict[str, Any]) -> Dict[str, Any]:
    general = data.get("general") or {}
    info = ((data.get("content") or {}).get("matchFacts") or {}).get("infoBox") or {}
    stadium = info.get("Stadium") or {}
    referee = info.get("Referee") or {}
    weather = (data.get("content") or {}).get("weather") or {}
    status = (data.get("header") or {}).get("status") or {}
    return {
        "competition": general.get("leagueName"),
        "round": general.get("leagueRoundName") or general.get("matchRound"),
        "kickoff_utc": general.get("matchTimeUTCDate"),
        "finished": status.get("finished"),
        "stadium": stadium.get("name"),
        "city": stadium.get("city"),
        "attendance": info.get("Attendance"),
        "referee": referee.get("text"),
        "weather": {
            "temperature_c": weather.get("temperature"),
            "description": weather.get("description"),
        } if weather else {},
    }


def _parse_potm(match_facts: Dict[str, Any]) -> Dict[str, Any]:
    potm = match_facts.get("playerOfTheMatch") or {}
    name = (potm.get("name") or {}).get("fullName") if isinstance(potm.get("name"), dict) else potm.get("name")
    if not name:
        return {}
    rating = _num_or_none(((potm.get("rating") or {}).get("num")))
    return {"player_name": name, "team_name": potm.get("teamName"), "rating": rating}


def _parse_unavailable(lineup_side: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for p in lineup_side.get("unavailable") or []:
        un = p.get("unavailability") or {}
        rows.append({"name": p.get("name"), "type": un.get("type"), "return": un.get("expectedReturn")})
    return rows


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
            mv.updated_long, mv.source_updated_long = _updated_long(k, mv.long, mv.actual, card.window_mins, match_mins)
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
            "minute_weighted_blend(long, actual, minutes) for rates and ratings; cumulative_add(long, actual) "
            "for running totals; the average rating is unchanged by appearances under 45 minutes. "
            "Offline reproducible approximation, NOT a Bayesian posterior and not a re-run of the sliding window. "
            "Full re-sync + analyze should overwrite; never hand-edit."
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

    minutes_by_player = {row["player_name"]: row["minutes"] for row in story.get("played_by_minutes") or []}
    # Match story belongs in main sections (every reader starts from the result), not only appendix.
    match_story = {
        "score": story.get("score"),
        "score_source": story.get("score_source"),
        "goals": story.get("goals"),
        "cards": story.get("cards"),
        "substitutions": story.get("substitutions"),
        "team_stats": story.get("team_stats"),
        "context": story.get("context"),
        "player_of_the_match": story.get("player_of_the_match"),
        "coaches": story.get("coaches"),
        "unavailable": story.get("unavailable"),
        "formations": {
            "home": story.get("home_formation"),
            "away": story.get("away_formation"),
        },
        "home_starters": story.get("home_starters"),
        "away_starters": story.get("away_starters"),
        "minutes_by_player": minutes_by_player,
        "note": "赛果、进球、红黄牌是解读球员表现的背景；能力判断仍以四种数据状态和雷达图为准。",
        "source_path": story.get("source"),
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
        extra_sections={"2b_match_story": match_story},
    )
    brief["match_story"] = brief["sections"]["2b_match_story"]
    write_brief(brief, home_key, away_key, "post")
    return brief
