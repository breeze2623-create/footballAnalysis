"""Rule-based insights with mandatory evidence anchors."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.core.metric_card import PlayerCard, TeamCard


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
            f"{card.player_name} 存在疲劳先验：14天 {card.mins_14d}'（{card.load_light_14d}），本场 Expected 相对 Long 下调。",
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
            f"{card.player_name} 赛前伤病标签：{card.current_tm_injury}（muscle={card.is_muscle_injury}），Expected/置信同步下调。",
            {
                "current_tm_injury": card.current_tm_injury,
                "is_muscle_injury": card.is_muscle_injury,
                "confidence": card.confidence,
            },
            card.confidence,
        ))

    on_off = card.metrics.get("on_off_npxg_diff_p90")
    xg = card.metrics.get("gs_weighted_xg_p90")
    if on_off and on_off.long is not None and on_off.long >= 0.4:
        surface = (xg.long or 0) if xg else 0
        if surface < 0.25:
            out.append(_insight(
                "system_value",
                card.player_name,
                "positive",
                f"{card.player_name} 属于高体系贡献型：On-Off={on_off.long} 高于表面进攻产量，不宜只看个人 xG。",
                {"on_off_npxg_diff_p90": on_off.long, "gs_weighted_xg_p90": surface},
                card.confidence,
            ))

    cv = card.metrics.get("consistency_cv")
    if cv and cv.long is not None and cv.long >= 0.12 and card.window_mins >= 270:
        out.append(_insight(
            "volatility",
            card.player_name,
            "risk",
            f"{card.player_name} 波动率偏高（CV={cv.long}），单场偏离长期画像的概率更大，需降置信解读。",
            {"consistency_cv": cv.long, "window_mins": card.window_mins},
            max(0.4, card.confidence - 0.1),
        ))

    if card.window_mins < 270:
        out.append(_insight(
            "small_sample",
            card.player_name,
            "risk",
            f"{card.player_name} 样本不足（{card.window_mins}' < 270'），禁止把短窗表现当稳定能力结论。",
            {"window_mins": card.window_mins, "sample_tier": card.sample_tier, "threshold": 270},
            max(0.35, card.confidence - 0.15),
        ))

    fin = card.metrics.get("finishing_xgot_minus_xg")
    if card.line == "FWD" and fin and fin.long is not None and fin.long <= -0.15:
        out.append(_insight(
            "finishing_variance",
            card.player_name,
            "negative",
            f"{card.player_name} 射术长期为负（xGOT-xG={fin.long}），创造与进球之间存在转化方差。",
            {"finishing_xgot_minus_xg": fin.long, "line": card.line},
            card.confidence,
        ))

    gp = card.metrics.get("gk_goals_prevented")
    if card.line == "GK" and gp and gp.long is not None and abs(gp.long) >= 0.8:
        out.append(_insight(
            "gk_variance",
            card.player_name,
            "positive" if gp.long > 0 else "negative",
            f"{card.player_name} 门将拯救项 GoalsPrevented={gp.long}，需与球队 NPxGA 交叉解读。",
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
                    f"{card.player_name} 本场评分 Actual={rating.actual} vs Expected={rating.expected}（Δ={delta:+.2f}）"
                    + ("；半场 provisional，勿改写长期能力。" if phase == "live" else "。"),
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
        d = rating.updated_long - rating.long
        if abs(d) >= 0.05:
            out.append(_insight(
                "long_update",
                card.player_name,
                "positive" if d > 0 else "negative",
                f"{card.player_name} 长期画像修正：Long {rating.long} → UpdatedLong {rating.updated_long}（Δ={d:+.2f}）。",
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
        out.append(_insight("team_attack", team.team_name, "positive", f"{team.team_name} 长期创造能力偏强（NPxG={att.long}）。", {"npxg_pm": att.long}, 0.8))
    if dn and dn.long is not None and dn.long >= 1.55:
        out.append(_insight("team_defense", team.team_name, "negative", f"{team.team_name} 长期防守漏斗偏软（NPxGA={dn.long}）。", {"npxga_pm": dn.long}, 0.8))
    if fin and fin.long is not None and fin.long <= -1.0:
        out.append(_insight("team_finishing", team.team_name, "negative", f"{team.team_name} 射术长期为负（xGOT-xG={fin.long}），创造不一定转化为进球。", {"finishing": fin.long}, 0.75))

    if opp and att and dn:
        opp_att = opp.metrics.get("bayesian_smoothed_npxg_pm")
        opp_def = opp.metrics.get("bayesian_smoothed_npxga_pm")
        if opp_def and att.long is not None and opp_def.long is not None and att.long - (2.64 - opp_def.long) > 0.25:
            out.append(_insight(
                "matchup_edge",
                f"{team.team_name} vs {opp.team_name}",
                "positive",
                f"对位上看，{team.team_name} 创造（{att.long}）对 {opp.team_name} 防守漏斗（NPxGA {opp_def.long}）具备压制基础。",
                {"own_npxg": att.long, "opp_npxga": opp_def.long},
                0.72,
            ))
        if opp_att and dn and dn.long is not None and opp_att.long is not None and opp_att.long > dn.long + 0.15:
            out.append(_insight(
                "matchup_risk",
                f"{team.team_name} vs {opp.team_name}",
                "risk",
                f"{team.team_name} 防守（NPxGA {dn.long}）面对 {opp.team_name} 进攻（NPxG {opp_att.long}）存在被压风险。",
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
