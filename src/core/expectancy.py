"""Generate Expected metrics from Long + fatigue/injury/matchup priors."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.core.metric_card import (
    PLAYER_METRIC_KEYS,
    PlayerCard,
    build_player_card,
    build_roster_cards,
    build_team_card,
    iter_player_rows,
    load_team_report,
)


def fatigue_multiplier(load_light: str, mins_14d: int) -> Tuple[float, str]:
    if load_light == "RED_HIGH_RISK" or mins_14d >= 315:
        return 0.90, "近14天负荷红灯，本场预期下调10%"
    if load_light == "AMBER_WATCH" or mins_14d >= 225:
        return 0.95, "近14天负荷黄灯，本场预期下调5%"
    return 1.00, "负荷正常，本场预期不因体能下调"


def injury_multiplier(card: PlayerCard) -> Tuple[float, str]:
    inj = str(card.current_tm_injury or "None")
    if card.is_muscle_injury:
        return 0.88, f"带肌肉伤病标签「{inj}」，本场预期下调12%"
    if inj not in ("None", "", "none"):
        return 0.93, f"带伤病标签「{inj}」，本场预期下调7%"
    return 1.00, "没有伤病标签"


def matchup_multipliers(
    player: PlayerCard,
    own_team: Dict[str, Any],
    opp_team: Dict[str, Any],
) -> Dict[str, float]:
    """Transparent, conservative matchup tilts by line."""
    own = own_team["engine1"]["team_engine1"]
    opp = opp_team["engine1"]["team_engine1"]
    # Attack vs opponent defense quality
    opp_def = float(opp.get("bayesian_smoothed_npxga_pm", 1.3))
    # higher opp NPxGA => easier to attack
    atk_tilt = 1.0 + max(-0.08, min(0.08, (opp_def - 1.32) * 0.12))
    # Defense vs opponent attack quality
    opp_atk = float(opp.get("bayesian_smoothed_npxg_pm", 1.3))
    def_pressure = 1.0 + max(-0.08, min(0.08, (opp_atk - 1.32) * 0.10))

    out = {k: 1.0 for k in PLAYER_METRIC_KEYS}
    if player.line in ("FWD", "MID"):
        for k in ("gs_weighted_xg_p90", "gs_weighted_xa_p90", "chances_created_p90", "progression_passes_p90"):
            out[k] = atk_tilt
        # if opponent presses harder (lower PPDA), possession lost risk rises
        opp_ppda = float(opp.get("avg_proxy_ppda", 8.0))
        if opp_ppda < 6.0:
            out["possession_lost_p90"] = 1.06
            out["dribbled_past_p90"] = 1.04
    if player.line in ("DEF", "GK"):
        for k in ("def_actions_p90", "aerials_won_p90"):
            out[k] = def_pressure
        out["dribbled_past_p90"] = def_pressure
    return out


def apply_expected_to_card(
    card: PlayerCard,
    own_report: Dict[str, Any],
    opp_report: Optional[Dict[str, Any]] = None,
) -> PlayerCard:
    fat_m, fat_note = fatigue_multiplier(card.load_light_14d, card.mins_14d)
    inj_m, inj_note = injury_multiplier(card)
    mm = matchup_multipliers(card, own_report, opp_report) if opp_report else {k: 1.0 for k in PLAYER_METRIC_KEYS}

    notes = []
    if fat_m != 1.0:
        notes.append(fat_note)
    if inj_m != 1.0:
        notes.append(inj_note)
    if opp_report:
        notes.append("已按对手强弱做小幅对位修正")

    for key, mv in card.metrics.items():
        if mv.long is None:
            continue
        # For "lower better" risk metrics, fatigue/injury should raise expected risk.
        risk_keys = {"possession_lost_p90", "dribbled_past_p90", "cards_p90", "consistency_cv"}
        base = float(mv.long)
        m_match = mm.get(key, 1.0)
        if key in risk_keys:
            # worse risk when fatigued/injured
            mult = (2.0 - fat_m) * (2.0 - inj_m) * m_match
        else:
            mult = fat_m * inj_m * m_match
        # Keep rating shrinkage milder
        if key == "rating_avg_15m":
            mult = 1.0 - (1.0 - fat_m * inj_m) * 0.5
        # Scale the magnitude so that a reduction lowers negative values too (-0.62 -> -0.66, not -0.58).
        mv.expected = round(base + abs(base) * (mult - 1.0), 4)
        mv.source_expected = "src.core.expectancy"
    card.notes.extend(notes)
    card.confidence = max(0.1, round(card.confidence * (0.92 if inj_m < 1 else 1.0) * (0.95 if fat_m < 1 else 1.0), 3))
    return card


def build_expected_roster(
    team_key: str,
    opp_key: Optional[str] = None,
    outputs_dir: str = "outputs",
) -> List[PlayerCard]:
    own = load_team_report(team_key, outputs_dir)
    opp = load_team_report(opp_key, outputs_dir) if opp_key else None
    cards = []
    for row in iter_player_rows(own):
        card = build_player_card(team_key, row, own)
        cards.append(apply_expected_to_card(card, own, opp))
    return cards


def team_expected_metrics(team_key: str, opp_key: Optional[str] = None, outputs_dir: str = "outputs") -> Dict[str, Any]:
    own_card = build_team_card(team_key, outputs_dir=outputs_dir)
    if not opp_key:
        for mv in own_card.metrics.values():
            mv.expected = mv.long
            mv.source_expected = "identity"
        return own_card.to_dict()

    opp_card = build_team_card(opp_key, outputs_dir=outputs_dir)
    # Simple attack/defense expectancy blend for team-level context labels
    own_att = own_card.metrics["bayesian_smoothed_npxg_pm"].long or 1.3
    own_def = own_card.metrics["bayesian_smoothed_npxga_pm"].long or 1.3
    opp_att = opp_card.metrics["bayesian_smoothed_npxg_pm"].long or 1.3
    opp_def = opp_card.metrics["bayesian_smoothed_npxga_pm"].long or 1.3
    # Neutral product style, no HFA here (briefing layer can add venue later)
    mu = 1.32
    exp_att = (own_att * opp_def) / mu
    exp_aga = (opp_att * own_def) / mu
    own_card.metrics["bayesian_smoothed_npxg_pm"].expected = round(exp_att, 3)
    own_card.metrics["bayesian_smoothed_npxg_pm"].source_expected = "expectancy.team_attack_vs_opp_def"
    own_card.metrics["bayesian_smoothed_npxga_pm"].expected = round(exp_aga, 3)
    own_card.metrics["bayesian_smoothed_npxga_pm"].source_expected = "expectancy.team_defense_vs_opp_att"
    for k, mv in own_card.metrics.items():
        if mv.expected is None:
            mv.expected = mv.long
            mv.source_expected = "identity"
    return own_card.to_dict()
