"""Dual-team cross-check matrix: every claim needs opponent-side evidence."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.core.metric_card import PlayerCard, TeamCard


def _team_label(team: TeamCard) -> str:
    return team.team_name_zh or team.team_name


def _status(ok: bool, weak: bool = False) -> str:
    if ok:
        return "consistent"
    if weak:
        return "weak"
    return "conflict"


def build_crosscheck(
    home: TeamCard,
    away: TeamCard,
    home_players: Optional[List[PlayerCard]] = None,
    away_players: Optional[List[PlayerCard]] = None,
) -> Dict[str, Any]:
    home_players = home_players or []
    away_players = away_players or []
    rows: List[Dict[str, Any]] = []

    h_att = home.metrics.get("bayesian_smoothed_npxg_pm")
    a_def = away.metrics.get("bayesian_smoothed_npxga_pm")
    if h_att and a_def and h_att.long is not None and a_def.long is not None:
        ok = h_att.long >= 1.35 and a_def.long >= 1.45
        weak = h_att.long >= 1.25 and a_def.long >= 1.35
        rows.append({
            "claim": f"{_team_label(home)}整体创造机会的能力强",
            "home_evidence": {"npxg_pm": h_att.long},
            "away_evidence": {"npxga_pm": a_def.long},
            "status": _status(ok, weak and not ok),
            "note": "主队创造的机会多，同时客队放给对手的机会也多，两边数据才算互相印证",
        })

    a_att = away.metrics.get("bayesian_smoothed_npxg_pm")
    h_def = home.metrics.get("bayesian_smoothed_npxga_pm")
    if a_att and h_def and a_att.long is not None and h_def.long is not None:
        # claim: away attack weak
        ok = a_att.long <= 1.15
        rows.append({
            "claim": f"{_team_label(away)}创造机会的能力偏弱",
            "home_evidence": {"home_npxga_pm": h_def.long},
            "away_evidence": {"away_npxg_pm": a_att.long},
            "status": _status(ok, a_att.long <= 1.25 and not ok),
            "note": "要由客队自己创造的机会少来证实，而不是只看主队防守好",
        })

    h_fin = home.metrics.get("finishing_xgot_minus_xg")
    a_gk = None
    for p in away_players:
        if p.line == "GK":
            a_gk = p
            break
    if h_fin and h_fin.long is not None and h_fin.long < 0:
        # Only emit finishing-uncertainty claim when home finishing is actually negative.
        gk_gp = a_gk.metrics.get("gk_goals_prevented").long if (a_gk and "gk_goals_prevented" in a_gk.metrics) else None
        rows.append({
            "claim": f"{_team_label(home)}把握机会的能力存在不确定性",
            "home_evidence": {"finishing_xgot_minus_xg": h_fin.long},
            "away_evidence": {
                "opp_gk": a_gk.player_name if a_gk else None,
                "opp_gk_goals_prevented": gk_gp,
            },
            "status": "consistent" if (gk_gp is not None and gk_gp > 0.5) or h_fin.long <= -0.5 else "weak",
            "note": "只在主队射术为负时才提出；客队门将的扑救贡献作为另一侧的证据",
        })

    # Fatigue claims must be player-evidenced on both sides of the ledger:
    # own load numbers + opponent pressure context (PPDA / attack rate), never placeholder text.
    fatigued = [p for p in home_players + away_players if p.load_light_14d in ("AMBER_WATCH", "RED_HIGH_RISK") or p.mins_14d >= 225]
    for p in fatigued:
        rating = p.metrics.get("rating_avg_15m")
        opp = away if p.team_key != away.team_key else home
        opp_att = opp.metrics.get("bayesian_smoothed_npxg_pm")
        opp_ppda = opp.metrics.get("avg_proxy_ppda")
        consistent = bool(rating and rating.expected is not None and rating.long is not None and rating.expected < rating.long)
        rows.append({
            "claim": f"{p.player_name} 可能受体能负荷影响",
            "home_evidence": {
                "team": _team_label(home if p.team_key == home.team_key else away),
                "mins_14d": p.mins_14d,
                "load_light": p.load_light_14d,
                "rating_long": rating.long if rating else None,
                "rating_expected": rating.expected if rating else None,
            },
            "away_evidence": {
                "opp_team": _team_label(opp),
                "opp_npxg_pm": opp_att.long if opp_att else None,
                "opp_proxy_ppda": opp_ppda.long if opp_ppda else None,
            },
            "status": "consistent" if consistent else "weak",
            "note": "本场预期低于长期水平即视为印证；对手一侧提供其防守动作密度和创造能力作为背景",
        })

    # Wing/defense mismatch using dribbled_past and def_actions
    def _avg(players: List[PlayerCard], line: str, metric: str) -> Optional[float]:
        vals = []
        for p in players:
            if p.line != line:
                continue
            mv = p.metrics.get(metric)
            if mv and mv.long is not None:
                vals.append(mv.long)
        if not vals:
            return None
        return round(sum(vals) / len(vals), 3)

    home_wing_drib = _avg(home_players, "FWD", "dribbles_succ_p90")
    away_def_actions = _avg(away_players, "DEF", "def_actions_p90")
    if home_wing_drib is not None and away_def_actions is not None:
        # Only publish when evidence clearly supports or clearly conflicts; skip mushy middle
        # so weak placeholders cannot quietly block APPROVED.
        strong = home_wing_drib >= 1.2 and away_def_actions <= 3.5
        conflict = home_wing_drib >= 1.2 and away_def_actions >= 5.0
        if strong or conflict:
            rows.append({
                "claim": f"{_team_label(home)}前锋的持球突破能否打穿{_team_label(away)}的防线",
                "home_evidence": {"fwd_dribbles_succ_p90_avg": home_wing_drib},
                "away_evidence": {"def_actions_p90_avg": away_def_actions},
                "status": "consistent" if strong else "conflict",
                "note": "需要两边同时成立：本方前锋过人多，对方后卫防守动作少；证据不足时不提出",
            })

    conflict_n = sum(1 for r in rows if r["status"] == "conflict")
    weak_n = sum(1 for r in rows if r["status"] == "weak")
    return {
        "home": _team_label(home),
        "away": _team_label(away),
        "rows": rows,
        "summary": {
            "total": len(rows),
            "consistent": sum(1 for r in rows if r["status"] == "consistent"),
            "weak": weak_n,
            "conflict": conflict_n,
            "verdict": "PASS" if conflict_n == 0 else "NEEDS_REVIEW",
        },
    }
