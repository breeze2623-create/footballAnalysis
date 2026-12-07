"""Rule-based insights with mandatory evidence anchors."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.core.glossary import fmt_num, injury_label, load_label
from src.core.metric_card import PlayerCard, TeamCard


def _team_label(team: TeamCard) -> str:
    return team.team_name_zh or team.team_name


def _insight(kind: str, subject: str, direction: str, text: str, evidence: Dict[str, Any], confidence: float) -> Dict[str, Any]:
    ev = dict(evidence or {})
    ev.setdefault("source", "src.core.insights")
    return {
        "kind": kind,
        "subject": subject,
        "direction": direction,  # negative | positive | neutral | risk
        "text": text,
        "evidence": ev,
        "confidence": round(confidence, 3),
    }

def player_insights(card: PlayerCard, phase: str = "pre") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    rating = card.metrics.get("rating_avg_15m")

    if card.load_light_14d in ("AMBER_WATCH", "RED_HIGH_RISK") or card.mins_14d >= 225:
        exp = rating.expected if rating else None
        long_v = rating.long if rating else None
        out.append(_insight(
            "fatigue_drag",
            card.player_name,
            "negative",
            f"{card.player_name} 近14天出场 {card.mins_14d} 分钟（负荷{load_label(card.load_light_14d)}），本场预期相应下调。",
            {
                "mins_14d": card.mins_14d,
                "load_light_14d": card.load_light_14d,
                "rating_long": long_v,
                "rating_expected": exp,
                "phase": phase,
            },
            min(card.confidence + 0.05, 0.95),
        ))

    if card.is_muscle_injury or card.current_tm_injury not in ("None", "", "none"):
        out.append(_insight(
            "injury_drag",
            card.player_name,
            "negative",
            f"{card.player_name} 带{'肌肉' if card.is_muscle_injury else ''}伤病标签「{injury_label(card.current_tm_injury)}」，本场预期和数据可信度都已下调；能否出场需要人工确认。",
            {
                "current_tm_injury": card.current_tm_injury,
                "is_muscle_injury": card.is_muscle_injury,
                "confidence": card.confidence,
            },
            card.confidence,
        ))

    on_off = card.metrics.get("on_off_npxg_diff_p90")
    xg = card.metrics.get("gs_weighted_xg_p90")
    # A keeper's on/off split only mirrors the other keeper's minutes.
    if card.line != "GK" and on_off and on_off.long is not None and on_off.long >= 0.4:
        surface = (xg.long or 0) if xg else 0
        if surface < 0.25:
            out.append(_insight(
                "system_value",
                card.player_name,
                "positive",
                f"{card.player_name} 的价值不只在个人数据：他在场时球队每90分钟的机会净差比他不在场时高 {fmt_num(on_off.long)}"
                + (f"，而他个人的预期进球只有每90分钟 {fmt_num(surface)}。" if card.line in ("MID", "FWD") else "，这在个人进攻数据里看不出来。"),
                {"on_off_npxg_diff_p90": on_off.long, "gs_weighted_xg_p90": surface},
                card.confidence,
            ))

    cv = card.metrics.get("consistency_cv")
    if cv and cv.long is not None and cv.long >= 0.12 and card.window_mins >= 270:
        out.append(_insight(
            "volatility",
            card.player_name,
            "risk",
            f"{card.player_name} 发挥起伏偏大（评分波动率 {fmt_num(cv.long, 3)}，达到0.12即视为偏大），单场表现偏离平时水平的可能性更高。",
            {"consistency_cv": cv.long, "window_mins": card.window_mins},
            max(0.4, card.confidence - 0.1),
        ))

    if card.window_mins < 270:
        out.append(_insight(
            "small_sample",
            card.player_name,
            "risk",
            f"{card.player_name} 近期只出场 {card.window_mins} 分钟，不到270分钟的门槛，数据只能当线索，不能当稳定水平。",
            {"window_mins": card.window_mins, "sample_tier": card.sample_tier, "threshold": 270},
            max(0.35, card.confidence - 0.15),
        ))

    fin = card.metrics.get("finishing_xgot_minus_xg")
    if card.line == "FWD" and fin and fin.long is not None and fin.long <= -0.15:
        out.append(_insight(
            "finishing_variance",
            card.player_name,
            "negative",
            f"{card.player_name} 射门转化长期偏低：射正质量比机会质量累计少 {fmt_num(abs(fin.long))}（射术 {fmt_num(fin.long, signed=True)}）。",
            {"finishing_xgot_minus_xg": fin.long, "line": card.line},
            card.confidence,
        ))

    gp = card.metrics.get("gk_goals_prevented")
    if card.line == "GK" and gp and gp.long is not None and abs(gp.long) >= 0.8:
        out.append(_insight(
            "gk_variance",
            card.player_name,
            "positive" if gp.long > 0 else "negative",
            (
                f"{card.player_name} 的扑救贡献为正：按对手射正质量算，累计少丢 {fmt_num(gp.long)} 球。"
                if gp.long > 0
                else f"{card.player_name} 的扑救贡献为负：按对手射正质量算，累计多丢 {fmt_num(abs(gp.long))} 球。"
            )
            + "需要和球队放给对手的机会多少一起看。",
            {"gk_goals_prevented": gp.long},
            card.confidence,
        ))

    # Post/live actual vs expected — ignore non-credible ratings (missing/0.0 parse traps).
    if phase in ("live", "post") and rating and rating.actual is not None and rating.expected is not None:
        if 5.0 <= float(rating.actual) <= 10.0:
            delta = rating.actual - rating.expected
            if abs(delta) >= 0.35:
                direction = "positive" if delta > 0 else "negative"
                # Live/post deviations must outrank stale long-term talking points.
                gap_conf = min(0.99, max(card.confidence, 0.75) + min(abs(delta) / 2.0, 0.2))
                if phase == "live":
                    gap_conf = min(0.99, gap_conf + 0.08)
                out.append(_insight(
                    "delivery_gap",
                    card.player_name,
                    direction,
                    f"{card.player_name} 本场评分 {fmt_num(rating.actual)}，比赛前预期的 {fmt_num(rating.expected)} "
                    f"{'高' if delta > 0 else '低'} {fmt_num(abs(delta))}。"
                    + ("这是赛中临时数据，不据此改变对他长期水平的判断。" if phase == "live" else ""),
                    {
                        "rating_actual": rating.actual,
                        "rating_expected": rating.expected,
                        "delta": round(delta, 3),
                        "phase": phase,
                        "provisional": phase == "live",
                        "source": f"metric_card.rating_avg_15m:{phase}",
                    },
                    gap_conf,
                ))

    if phase == "post" and rating and rating.updated_long is not None and rating.long is not None:
        d = round(rating.updated_long - rating.long, 3)
        if abs(d) >= 0.05:
            out.append(_insight(
                "long_update",
                card.player_name,
                "positive" if d > 0 else "negative",
                f"{card.player_name} 赛后长期评分由 {fmt_num(rating.long)} 调整为 {fmt_num(rating.updated_long)}（{fmt_num(d, signed=True)}）。",
                {"long": rating.long, "updated_long": rating.updated_long, "delta": round(d, 3)},
                card.confidence,
            ))

    return out


def team_insights(team: TeamCard, opp: Optional[TeamCard] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    att = team.metrics.get("bayesian_smoothed_npxg_pm")
    dn = team.metrics.get("bayesian_smoothed_npxga_pm")
    fin = team.metrics.get("finishing_xgot_minus_xg")
    if att and att.long is not None and att.long >= 1.45:
        out.append(_insight("team_attack", team.team_name, "positive", f"{_team_label(team)}长期创造机会的能力偏强（场均创造的机会 NPxG 为 {fmt_num(att.long)}）。", {"npxg_pm": att.long}, 0.8))
    if dn and dn.long is not None and dn.long >= 1.55:
        out.append(_insight("team_defense", team.team_name, "negative", f"{_team_label(team)}长期放给对手的机会偏多（场均放给对手的机会 NPxGA 为 {fmt_num(dn.long)}）。", {"npxga_pm": dn.long}, 0.8))
    if fin and fin.long is not None and fin.long <= -1.0:
        out.append(_insight("team_finishing", team.team_name, "negative", f"{_team_label(team)}把握机会的能力长期偏弱（全队射术累计 {fmt_num(fin.long, signed=True)}），创造出的机会不一定能变成进球。", {"finishing": fin.long}, 0.75))

    if opp and att and dn:
        opp_att = opp.metrics.get("bayesian_smoothed_npxg_pm")
        opp_def = opp.metrics.get("bayesian_smoothed_npxga_pm")
        if opp_def and att.long is not None and opp_def.long is not None and att.long - (2.64 - opp_def.long) > 0.25:
            out.append(_insight(
                "matchup_edge",
                f"{team.team_name} vs {opp.team_name}",
                "positive",
                f"对位上，{_team_label(team)}的创造能力（场均创造 {fmt_num(att.long)} 个预期进球）对上{_team_label(opp)}偏松的防守（场均放给对手 {fmt_num(opp_def.long)} 个），有压制对手的基础。",
                {"own_npxg": att.long, "opp_npxga": opp_def.long},
                0.72,
            ))
        if opp_att and dn and dn.long is not None and opp_att.long is not None and opp_att.long > dn.long + 0.15:
            out.append(_insight(
                "matchup_risk",
                f"{team.team_name} vs {opp.team_name}",
                "risk",
                f"{_team_label(team)}的防守（场均放给对手 {fmt_num(dn.long)} 个预期进球）面对{_team_label(opp)}的进攻（场均创造 {fmt_num(opp_att.long)} 个），有被压制的风险。",
                {"own_npxga": dn.long, "opp_npxg": opp_att.long},
                0.7,
            ))
    return out


def collect_brief_insights(
    home_players: List[PlayerCard],
    away_players: List[PlayerCard],
    home_team: TeamCard,
    away_team: TeamCard,
    phase: str = "pre",
    limit: Optional[int] = 10,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    items.extend(team_insights(home_team, away_team))
    items.extend(team_insights(away_team, home_team))
    # Prefer core / high-signal players
    pool = sorted(
        home_players + away_players,
        key=lambda c: (-(1 if c.sample_tier == "core" else 0), -c.window_mins, c.player_name),
    )
    for card in pool:
        items.extend(player_insights(card, phase=phase))
    # de-duplicate by subject+kind, keep higher confidence
    best: Dict[str, Dict[str, Any]] = {}
    for it in items:
        k = f"{it['kind']}::{it['subject']}"
        if k not in best or it["confidence"] > best[k]["confidence"]:
            best[k] = it

    def _rank_key(it: Dict[str, Any]):
        # Phase-sensitive: largest delivery gaps first for live/post coach reports.
        gap = 0.0
        if it.get("kind") == "delivery_gap":
            gap = abs(float((it.get("evidence") or {}).get("delta") or 0.0))
        kind_boost = 1 if it.get("kind") == "delivery_gap" and phase in ("live", "post") else 0
        return (-kind_boost, -gap, -it["confidence"], it["kind"], it["subject"])

    ranked = sorted(best.values(), key=_rank_key)
    if limit is None:
        return ranked
    return ranked[:limit]
