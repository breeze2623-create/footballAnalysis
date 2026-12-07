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


# A side's own creation that prompts a claim about its attack. Between the two lines nothing is claimed.
ATTACK_CLAIMED_STRONG = 1.35
ATTACK_CLAIMED_WEAK = 1.25


def _attack_rows(attacker: TeamCard, defender: TeamCard, attacker_is_home: bool) -> List[Dict[str, Any]]:
    """Claims about one side's attack, raised only when that side's own numbers prompt them.

    The claim is then checked against the other side. Asserting "home creates a lot, away
    creates little" for every fixture would report a conflict whenever it is simply untrue.
    """
    att = attacker.metrics.get("bayesian_smoothed_npxg_pm")
    dfn = defender.metrics.get("bayesian_smoothed_npxga_pm")
    if not (att and dfn and att.long is not None and dfn.long is not None):
        return []
    side, other = ("home", "away") if attacker_is_home else ("away", "home")
    role, other_role = ("主队", "客队") if attacker_is_home else ("客队", "主队")
    rows: List[Dict[str, Any]] = []
    # Evidence keys name the side, so a reader can tell whose number each one is.
    if att.long >= ATTACK_CLAIMED_STRONG:
        evidence = {side: {f"{side}_npxg_pm": att.long}, other: {f"{other}_npxga_pm": dfn.long}}
        rows.append({
            "claim": f"{_team_label(attacker)}整体创造机会的能力强",
            "home_evidence": evidence["home"],
            "away_evidence": evidence["away"],
            "status": _status(dfn.long >= 1.45, dfn.long >= 1.35),
            "note": f"{role}创造的机会多，同时{other_role}放给对手的机会也多，两边数据才算互相印证",
        })
    if att.long <= ATTACK_CLAIMED_WEAK:
        evidence = {side: {f"{side}_npxg_pm": att.long}, other: {f"{other}_npxga_pm": dfn.long}}
        rows.append({
            "claim": f"{_team_label(attacker)}创造机会的能力偏弱",
            "home_evidence": evidence["home"],
            "away_evidence": evidence["away"],
            "status": _status(att.long <= 1.15, True),
            "note": f"要由{role}自己创造的机会少来证实，而不是只看{other_role}防守好",
        })
    return rows


def build_crosscheck(
    home: TeamCard,
    away: TeamCard,
    home_players: Optional[List[PlayerCard]] = None,
    away_players: Optional[List[PlayerCard]] = None,
) -> Dict[str, Any]:
    home_players = home_players or []
    away_players = away_players or []
    rows: List[Dict[str, Any]] = []
    rows += _attack_rows(home, away, attacker_is_home=True)
    rows += _attack_rows(away, home, attacker_is_home=False)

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

    if not rows:
        # Nothing prompted a claim. Say so with both sides' numbers; an empty matrix reads as "not checked".
        figures = {
            side: {
                key: team.metrics[metric].long
                for key, metric in (("npxg_pm", "bayesian_smoothed_npxg_pm"), ("npxga_pm", "bayesian_smoothed_npxga_pm"))
                if team.metrics.get(metric) and team.metrics[metric].long is not None
            }
            for side, team in (("home", home), ("away", away))
        }
        if figures["home"] and figures["away"]:
            rows.append({
                "claim": "两队长期创造和放出的机会都在中间区间，没有需要互相印证的强弱判断",
                "home_evidence": figures["home"],
                "away_evidence": figures["away"],
                "status": "consistent",
                "note": "只有一方的数据提示明显偏强或偏弱时才提出判断，这里没有",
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
