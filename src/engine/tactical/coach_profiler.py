from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.math_utils import CHANNEL_KEYS, clamp, compute_five_channels_from_shots
from src.contracts.engine_protocol import ConfidenceTier
from src.engine.simulation.scoreline import TEMPO_BUCKETS_15M
from src.storage.repositories import StorageFacade


_COARSE_LINE_FROM_USUAL = {0: "GK", 1: "DEF", 2: "MID", 3: "FWD"}
_OFFENSIVE_ROLE_SCORE = {
    "GK": 0.0,
    "CB": 1.0,
    "WB_FB": 1.5,
    "CM_DM": 2.0,
    "AM_W": 3.0,
    "ST": 3.5,
}


def formation_family(formation: str) -> str:
    """Classify formation string into structural back-line family ('3-back', '4-back', '5-back', 'unknown')."""
    txt = str(formation or "").strip()
    if not txt:
        return "unknown"
    parts = [p for p in txt.split("-") if p.isdigit()]
    if not parts:
        return "unknown"
    first = int(parts[0])
    if first == 3:
        return "3-back"
    if first == 4:
        return "4-back"
    if first >= 5:
        return "5-back"
    return "unknown"


def _confidence_from_n(n: int) -> ConfidenceTier:
    if n >= 10:
        return ConfidenceTier.HIGH
    if n >= 5:
        return ConfidenceTier.MEDIUM
    if n >= 1:
        return ConfidenceTier.LOW
    return ConfidenceTier.UNAVAILABLE


def resolve_active_head_coach(
    meta_df: pd.DataFrame,
) -> Tuple[int, str, pd.DataFrame, Dict[str, Any]]:
    """
    Resolve active head coach robustly using the mode of the last 5 matches so a 1-game
    touchline-ban caretaker (e.g. Gaetano Caridi in match 5749747) does not erase the true
    head coach's tenure, while still isolating genuine mid-season managerial changes.
    """
    if meta_df is None or meta_df.empty:
        return 0, "", pd.DataFrame(), {"total_team_matches": 0, "coach_tenure_matches": 0, "caretaker_outliers": 0}

    ordered = meta_df.sort_values("kickoff_utc", ascending=False).copy()
    valid = ordered[ordered["coach_id"].fillna(0).astype(int) > 0]
    if valid.empty:
        return 0, "", ordered, {"total_team_matches": len(ordered), "coach_tenure_matches": 0, "caretaker_outliers": 0}

    recent5 = valid.head(5)
    counts = Counter(int(r["coach_id"]) for _, r in recent5.iterrows())
    # Tie-break by most recent appearance
    active_cid = max(
        counts.keys(),
        key=lambda cid: (counts[cid], -list(recent5["coach_id"].astype(int)).index(cid)),
    )
    active_name = str(valid[valid["coach_id"].astype(int) == active_cid].iloc[0]["coach_name"] or "")

    # Walk backward from newest match; allow isolated 1-game caretaker gaps sandwiched inside the active tenure
    cids_desc = [int(x) for x in valid["coach_id"].fillna(0).astype(int).tolist()]
    keep_indices: List[int] = []
    caretaker_outliers = 0
    for idx, cid in enumerate(cids_desc):
        if cid == active_cid:
            keep_indices.append(idx)
        else:
            # Check if active_cid appears again earlier (touchline ban sandwich)
            has_earlier_active = active_cid in cids_desc[idx + 1 :]
            consecutive_other = 1
            if idx + 1 < len(cids_desc) and cids_desc[idx + 1] == cid:
                consecutive_other += 1
            if has_earlier_active and consecutive_other == 1:
                caretaker_outliers += 1
                continue
            # Genuine managerial transition boundary reached
            if keep_indices:
                break

    tenure_df = valid.iloc[keep_indices].copy() if keep_indices else valid.head(1).copy()
    return (
        active_cid,
        active_name,
        tenure_df,
        {
            "total_team_matches": int(len(ordered)),
            "coach_tenure_matches": int(len(tenure_df)),
            "caretaker_outliers_filtered": int(caretaker_outliers),
        },
    )


def compute_15m_tempo_profile(
    shots_df: pd.DataFrame,
    team_id: int,
    n_matches: int,
) -> Dict[str, Any]:
    """Compute empirical 6-bucket (15-minute) attacking & conceding NPxG tempo distribution."""
    n_g = max(int(n_matches), 1)
    att = {b: 0.0 for b in TEMPO_BUCKETS_15M}
    con = {b: 0.0 for b in TEMPO_BUCKETS_15M}

    if shots_df is not None and not shots_df.empty:
        non_pen = shots_df[~shots_df["is_penalty"].astype(bool)]
        for _, r in non_pen.iterrows():
            m = int(r["minute"])
            if m <= 15:
                b = "01-15"
            elif m <= 30:
                b = "16-30"
            elif m <= 45:
                b = "31-45+"
            elif m <= 60:
                b = "46-60"
            elif m <= 75:
                b = "61-75"
            else:
                b = "76-90+"
            xg = float(r["xg"] or 0.0)
            if int(r["team_id"]) == int(team_id):
                att[b] += xg
            else:
                con[b] += xg

    att_pm = {b: round(att[b] / n_g, 3) for b in TEMPO_BUCKETS_15M}
    con_pm = {b: round(con[b] / n_g, 3) for b in TEMPO_BUCKETS_15M}
    att_vec = [att_pm[b] for b in TEMPO_BUCKETS_15M]
    con_vec = [con_pm[b] for b in TEMPO_BUCKETS_15M]
    att_tot = sum(att_vec)
    con_tot = sum(con_vec)
    att_shares = [round(v / att_tot, 4) if att_tot > 1e-6 else round(1.0 / 6.0, 4) for v in att_vec]
    con_shares = [round(v / con_tot, 4) if con_tot > 1e-6 else round(1.0 / 6.0, 4) for v in con_vec]

    return {
        "attack_npxg_pm": att_pm,
        "concede_npxg_pm": con_pm,
        "attack_shares": att_shares,
        "concede_shares": con_shares,
        "peak_attack_bucket": TEMPO_BUCKETS_15M[int(np.argmax(att_vec))] if att_tot > 1e-6 else "46-60",
        "peak_concede_bucket": TEMPO_BUCKETS_15M[int(np.argmax(con_vec))] if con_tot > 1e-6 else "76-90+",
    }


def _compute_role_deployments(
    players_df: pd.DataFrame,
    tenure_mids: set[int],
) -> List[Dict[str, Any]]:
    """
    Identify how the coach deploys key players — specifically detecting cross-line adaptations
    by comparing coarse `usual_pos_id` ({0:GK, 1:DEF, 2:MID, 3:FWD}) against match-level
    `tactical_role`, `position_line`, and spatial `pos_x, pos_y` (never comparing distinct ID spaces directly).
    """
    if players_df is None or players_df.empty or not tenure_mids:
        return []
    sub = players_df[
        (players_df["match_id"].isin(tenure_mids))
        & (players_df["is_starter"].astype(bool))
        & (players_df["minutes_played"] >= 30)
    ].copy()
    if sub.empty:
        return []

    deployments: List[Dict[str, Any]] = []
    for pid, grp in sub.groupby("player_id"):
        if len(grp) < 2:
            continue
        pname = str(grp.iloc[0]["player_name"])
        u_vals = [int(x) for x in grp["usual_pos_id"].dropna().tolist() if int(x) in _COARSE_LINE_FROM_USUAL]
        usual_line = _COARSE_LINE_FROM_USUAL[Counter(u_vals).most_common(1)[0][0]] if u_vals else str(grp.iloc[0]["position_line"])
        roles = [str(x) for x in grp["tactical_role"].tolist() if str(x)]
        if not roles:
            continue
        primary_role, role_cnt = Counter(roles).most_common(1)[0]
        avg_x = round(float(grp["pos_x"].mean()), 3)
        avg_y = round(float(grp["pos_y"].mean()), 3)
        avg_touches_box = round(float(grp["touches_opp_box"].mean()), 1)
        avg_prog = round(float((grp["passes_final3rd"].fillna(0) + grp["line_breaking_passes"].fillna(0)).mean()), 1)

        # Detect genuine cross-line / special tactical deployment
        adaptation_code = "STANDARD_ROLE"
        if usual_line == "FWD" and primary_role == "WB_FB":
            adaptation_code = "WINGER_CONVERTED_WINGBACK"
        elif usual_line == "DEF" and primary_role in ("CM_DM", "AM_W"):
            adaptation_code = "DEFENDER_PUSHED_MIDFIELD"
        elif usual_line == "MID" and primary_role == "CB":
            adaptation_code = "MIDFIELDER_AT_CENTERBACK"
        elif usual_line == "MID" and primary_role == "WB_FB":
            adaptation_code = "MIDFIELDER_AT_WINGBACK"
        elif usual_line == "FWD" and primary_role == "CM_DM":
            adaptation_code = "FORWARD_DROPPED_CENTRAL_MID"
        elif primary_role == "CB" and avg_prog >= 6.0:
            adaptation_code = "BALL_PLAYING_PROGRESSIVE_CB"
        elif primary_role == "WB_FB" and avg_touches_box >= 3.0:
            adaptation_code = "HIGH_ATTACKING_WINGBACK"
        elif primary_role == "AM_W" and abs(avg_y - 0.5) <= 0.22:
            adaptation_code = "INVERTED_HALFSPACE_PLAYMAKER"

        if adaptation_code != "STANDARD_ROLE":
            deployments.append(
                {
                    "player_id": int(pid),
                    "player_name": pname,
                    "usual_line": usual_line,
                    "deployed_role": primary_role,
                    "adaptation_code": adaptation_code,
                    "starts_in_role": int(role_cnt),
                    "total_starts": int(len(grp)),
                    "avg_pos_x": avg_x,
                    "avg_pos_y": avg_y,
                    "avg_box_touches": avg_touches_box,
                    "avg_progression_passes": avg_prog,
                }
            )

    deployments.sort(key=lambda d: (-d["starts_in_role"], d["player_name"]))
    return deployments[:6]


def _compute_substitution_habits(
    subs_df: pd.DataFrame,
    tenure_mids: set[int],
) -> Dict[str, Any]:
    """Summarize coach substitution timing, offensive/defensive tilt by game state, and trusted impact subs."""
    empty_state = {
        "sample_subs": 0,
        "matches_with_subs": 0,
        "avg_first_sub_min": None,
        "pre_65m_rate": 0.0,
        "offensive_shift_index": 0.0,
    }
    if subs_df is None or subs_df.empty or not tenure_mids:
        return {
            "total_tactical_subs": 0,
            "avg_first_tactical_sub_min": None,
            "pre_65m_first_sub_rate": 0.0,
            "by_game_state": {"leading": dict(empty_state), "drawing": dict(empty_state), "trailing": dict(empty_state)},
            "trusted_impact_subs": [],
        }

    sub = subs_df[
        (subs_df["match_id"].isin(tenure_mids)) & (~subs_df["injured_out"].astype(bool))
    ].copy()
    if sub.empty:
        return {
            "total_tactical_subs": 0,
            "avg_first_tactical_sub_min": None,
            "pre_65m_first_sub_rate": 0.0,
            "by_game_state": {"leading": dict(empty_state), "drawing": dict(empty_state), "trailing": dict(empty_state)},
            "trusted_impact_subs": [],
        }

    first_per_match = sub.groupby("match_id")["minute"].min()
    avg_first = round(float(first_per_match.mean()), 1)
    pre_65_rate = round(float((first_per_match <= 65).mean()), 3)

    def _state_bucket(sd: int) -> str:
        if sd > 0:
            return "leading"
        if sd < 0:
            return "trailing"
        return "drawing"

    sub["game_state"] = sub["score_diff_at_sub"].astype(int).apply(_state_bucket)
    sub["off_shift"] = sub.apply(
        lambda r: _OFFENSIVE_ROLE_SCORE.get(str(r["player_in_role"]), 2.0)
        - _OFFENSIVE_ROLE_SCORE.get(str(r["player_out_role"]), 2.0),
        axis=1,
    )

    by_state: Dict[str, Any] = {}
    for st in ("leading", "drawing", "trailing"):
        g = sub[sub["game_state"] == st]
        if g.empty:
            by_state[st] = dict(empty_state)
        else:
            fm = g.groupby("match_id")["minute"].min()
            by_state[st] = {
                "sample_subs": int(len(g)),
                "matches_with_subs": int(len(fm)),
                "avg_first_sub_min": round(float(fm.mean()), 1),
                "pre_65m_rate": round(float((fm <= 65).mean()), 3),
                "offensive_shift_index": round(float(g["off_shift"].mean()), 2),
            }

    sub_counts = Counter(str(n) for n in sub["player_in_name"].tolist() if str(n).strip())
    trusted = []
    for pname, cnt in sub_counts.most_common(4):
        p_rows = sub[sub["player_in_name"] == pname]
        trusted.append(
            {
                "player_name": pname,
                "sub_appearances": int(cnt),
                "avg_sub_on_min": round(float(p_rows["minute"].mean()), 1),
                "role": str(p_rows.iloc[0]["player_in_role"] or ""),
            }
        )

    return {
        "total_tactical_subs": int(len(sub)),
        "avg_first_tactical_sub_min": avg_first,
        "pre_65m_first_sub_rate": pre_65_rate,
        "by_game_state": by_state,
        "trusted_impact_subs": trusted,
    }


def _compute_conditional_formation_triggers(
    tenure_df: pd.DataFrame,
    unavail_df: pd.DataFrame,
    primary_formation: str,
) -> List[Dict[str, Any]]:
    """
    Detect empirical triggers under which the coach deviated from `primary_formation`
    (e.g. opponent 3-back vs 4-back, cup/European competition, or injury absence load).
    Strictly reports observed counts `k/n` without overfitting sparse cells.
    """
    if tenure_df.empty or not primary_formation:
        return []
    n_tot = len(tenure_df)
    alt_rows = tenure_df[tenure_df["formation"] != primary_formation]
    if alt_rows.empty:
        return []

    triggers: List[Dict[str, Any]] = []
    # Trigger 1: Opponent formation family
    for opp_fam in ("3-back", "4-back"):
        fam_rows = tenure_df[tenure_df["opp_formation"].apply(formation_family) == opp_fam]
        if len(fam_rows) >= 3:
            sw = int((fam_rows["formation"] != primary_formation).sum())
            rate = sw / len(fam_rows)
            if sw >= 2 and rate >= 0.35:
                top_alt = Counter(fam_rows[fam_rows["formation"] != primary_formation]["formation"]).most_common(1)[0][0]
                triggers.append(
                    {
                        "trigger_code": f"OPP_FAMILY_{opp_fam.upper().replace('-', '_')}",
                        "switched_matches": sw,
                        "total_matches": int(len(fam_rows)),
                        "switch_rate": round(rate, 3),
                        "preferred_alt_formation": str(top_alt),
                    }
                )

    # Trigger 2: High injury unavailability (>= 3 unavailable players)
    if unavail_df is not None and not unavail_df.empty:
        unavail_cnts = unavail_df.groupby("match_id")["player_id"].nunique().to_dict()
        hi_unav = tenure_df[tenure_df["match_id"].apply(lambda mid: unavail_cnts.get(int(mid), 0) >= 3)]
        if len(hi_unav) >= 3:
            sw = int((hi_unav["formation"] != primary_formation).sum())
            rate = sw / len(hi_unav)
            if sw >= 2 and rate >= 0.35:
                top_alt = Counter(hi_unav[hi_unav["formation"] != primary_formation]["formation"]).most_common(1)[0][0]
                triggers.append(
                    {
                        "trigger_code": "HIGH_SQUAD_INJURY_ABSENCES",
                        "switched_matches": sw,
                        "total_matches": int(len(hi_unav)),
                        "switch_rate": round(rate, 3),
                        "preferred_alt_formation": str(top_alt),
                    }
                )

    # Trigger 3: Overall flexibility summary if coach switched >= 25% of games
    if len(alt_rows) >= 2 and (len(alt_rows) / n_tot) >= 0.25 and not triggers:
        top_alt = Counter(alt_rows["formation"]).most_common(1)[0][0]
        triggers.append(
            {
                "trigger_code": "GENERAL_TACTICAL_FLEXIBILITY",
                "switched_matches": int(len(alt_rows)),
                "total_matches": int(n_tot),
                "switch_rate": round(len(alt_rows) / n_tot, 3),
                "preferred_alt_formation": str(top_alt),
            }
        )

    return triggers


def build_coach_tactical_profile(
    conn,
    team_id: int,
    cutoff_utc: Optional[datetime] = None,
    team_name: str = "",
) -> Dict[str, Any]:
    """
    Build a strict zero-leakage Coach & Team Tactical Profile from L2 storage via StorageFacade.
    Pure domain data & semantic codes (zero Chinese narrative prose).
    """
    if conn is None or int(team_id) <= 0:
        return {"available": False, "reason": "no_connection", "confidence": ConfidenceTier.UNAVAILABLE.value}

    tid = int(team_id)
    store = StorageFacade(conn)
    meta_df = store.tactical.get_team_tactical_meta(tid, before_utc=cutoff_utc)
    ctx_df = store.matches.get_team_recent_contexts(tid, limit=30, before_utc=cutoff_utc)
    if meta_df.empty and ctx_df.empty:
        return {"available": False, "reason": "no_tactical_history", "confidence": ConfidenceTier.UNAVAILABLE.value}

    coach_id, coach_name, tenure_df, tenure_info = resolve_active_head_coach(meta_df)
    tenure_mids = set(int(m) for m in tenure_df["match_id"].tolist()) if not tenure_df.empty else set()
    sample_n = len(tenure_df) if not tenure_df.empty else len(ctx_df)
    conf = _confidence_from_n(sample_n)

    # Formation distribution & entropy
    forms = [str(f).strip() for f in tenure_df["formation"].tolist() if str(f).strip()] if not tenure_df.empty else []
    form_counts = Counter(forms)
    primary_form = form_counts.most_common(1)[0][0] if form_counts else ""
    secondary_form = form_counts.most_common(2)[1][0] if len(form_counts) >= 2 else None
    form_dist = {k: int(v) for k, v in form_counts.most_common()}
    if forms:
        probs = [v / len(forms) for v in form_counts.values()]
        entropy = round(-sum(p * math.log2(p) for p in probs if p > 0), 3)
    else:
        entropy = 0.0

    # Context metrics aligned to active coach tenure (or fallback to all team contexts)
    c_sub = ctx_df[ctx_df["match_id"].isin(tenure_mids)].copy() if (tenure_mids and not ctx_df.empty) else ctx_df.copy()
    valid_c = c_sub[c_sub["imputed_flag"] == 0] if (not c_sub.empty and "imputed_flag" in c_sub.columns) else c_sub
    if not valid_c.empty:
        avg_poss = round(float(valid_c["possession_pct"].mean()), 1)
        tilts = valid_c["opp_half_passes_for"] / (valid_c["opp_half_passes_for"] + valid_c["opp_half_passes_against"]).clip(lower=1)
        ppdas = valid_c["own_half_passes_against"] / valid_c["def_actions_for"].clip(lower=1)
        avg_tilt = round(float(tilts.mean()), 3)
        avg_ppda = round(float(ppdas.mean()), 2)
        avg_npxg_for = round(float(valid_c["npxg_for"].mean()), 2)
        avg_npxg_ag = round(float(valid_c["npxg_against"].mean()), 2)
    else:
        avg_poss, avg_tilt, avg_ppda, avg_npxg_for, avg_npxg_ag = 50.0, 0.50, 11.0, 1.32, 1.32

    # Attacking zone corridor averages & H1 -> H2 adjustment magnitude
    if not tenure_df.empty:
        az_valid = tenure_df[(tenure_df["att_zone_left"] + tenure_df["att_zone_center"] + tenure_df["att_zone_right"]) > 0]
        if not az_valid.empty:
            az_avg = {
                "left": round(float(az_valid["att_zone_left"].mean()), 1),
                "center": round(float(az_valid["att_zone_center"].mean()), 1),
                "right": round(float(az_valid["att_zone_right"].mean()), 1),
            }
            h1_h2 = az_valid[(az_valid["att_zone_h1_left"] + az_valid["att_zone_h1_center"] + az_valid["att_zone_h1_right"]) > 0]
            if not h1_h2.empty:
                dl = (h1_h2["att_zone_h2_left"] - h1_h2["att_zone_h1_left"]).abs().mean()
                dc = (h1_h2["att_zone_h2_center"] - h1_h2["att_zone_h1_center"]).abs().mean()
                dr = (h1_h2["att_zone_h2_right"] - h1_h2["att_zone_h1_right"]).abs().mean()
                mean_h1_h2_shift = round(float((dl + dc + dr) / 3.0), 1)
            else:
                mean_h1_h2_shift = 0.0
        else:
            az_avg = {"left": 33.3, "center": 33.4, "right": 33.3}
            mean_h1_h2_shift = 0.0
        starter_avg_age = round(float(tenure_df["starter_avg_age"].replace(0, np.nan).mean() or 0.0), 1)
    else:
        az_avg = {"left": 33.3, "center": 33.4, "right": 33.3}
        mean_h1_h2_shift = 0.0
        starter_avg_age = 0.0

    # 15m tempo profile + 5-channel shot distribution
    shots_df = (
        store.matches.get_team_shots_before(tid, cutoff_utc)
        if cutoff_utc is not None
        else store.matches.get_team_shots(tid)
    )
    if tenure_mids and not shots_df.empty:
        shots_tenure = shots_df[shots_df["match_id"].isin(tenure_mids)]
    else:
        shots_tenure = shots_df
    tempo_15m = compute_15m_tempo_profile(shots_tenure, tid, n_matches=max(len(valid_c), 1))
    five_channels = compute_five_channels_from_shots(shots_tenure, tid) if not shots_tenure.empty else {}

    # Style archetype codes (machine-readable, never prose)
    style_codes: List[str] = []
    if avg_poss >= 55.0 or avg_tilt >= 0.56:
        style_codes.append("POSSESSION_TERRITORIAL_CONTROL")
    elif avg_poss <= 44.0 or avg_tilt <= 0.42:
        style_codes.append("LOW_BLOCK_COUNTER_ATTACK")
    else:
        style_codes.append("BALANCED_TRANSITION")
    if avg_ppda <= 7.5 and avg_tilt >= 0.44:
        style_codes.append("HIGH_INTENSITY_PRESS")
    elif avg_ppda <= 7.5 and avg_tilt < 0.44:
        style_codes.append("COMPACT_AGGRESSIVE_DUEL_BLOCK")
    elif avg_ppda >= 11.5:
        style_codes.append("MID_LOW_PASSIVE_BLOCK")
    if az_avg["left"] >= 40.0:
        style_codes.append("LEFT_FLANK_OVERLOAD")
    elif az_avg["right"] >= 40.0:
        style_codes.append("RIGHT_FLANK_OVERLOAD")
    elif az_avg["center"] >= 34.0:
        style_codes.append("CENTRAL_COMBINATION_FOCUS")

    # V5.0: Half-by-half stats, momentum, and rich style indicators (strictly causal)
    half_df = store.matches.get_team_half_stats(tid, before_utc=cutoff_utc)
    if tenure_mids and not half_df.empty:
        h_sub = half_df[half_df["match_id"].isin(tenure_mids)]
        if not h_sub.empty:
            half_df = h_sub
    half_metrics: Dict[str, Any] = {"available": False}
    if not half_df.empty:
        h1_xg_f = round(float(half_df["h1_xg_for"].mean()), 3)
        h2_xg_f = round(float(half_df["h2_xg_for"].mean()), 3)
        h1_xg_a = round(float(half_df["h1_xg_against"].mean()), 3)
        h2_xg_a = round(float(half_df["h2_xg_against"].mean()), 3)
        h1_mom = round(float(half_df["h1_momentum_mean"].mean()), 2)
        h2_mom = round(float(half_df["h2_momentum_mean"].mean()), 2)
        late_mom = round(float(half_df["late_momentum_75_90"].mean()), 2)
        bc_pm = round(float(half_df["big_chances_for"].mean()), 2)
        bc_ag_pm = round(float(half_df["big_chances_against"].mean()), 2)
        sib = float(half_df["shots_in_box_for"].sum())
        sob = float(half_df["shots_out_box_for"].sum())
        box_share = round(sib / max(sib + sob, 1.0), 3)
        half_metrics = {
            "available": True,
            "sample_n": int(len(half_df)),
            "h1_xg_for": h1_xg_f,
            "h2_xg_for": h2_xg_f,
            "h2_xg_shift": round(h2_xg_f - h1_xg_f, 3),
            "h1_xg_against": h1_xg_a,
            "h2_xg_against": h2_xg_a,
            "h1_momentum_mean": h1_mom,
            "h2_momentum_mean": h2_mom,
            "late_momentum_75_90": late_mom,
            "big_chances_pm": bc_pm,
            "big_chances_against_pm": bc_ag_pm,
            "box_shot_share": box_share,
            "acc_crosses_pm": round(float(half_df["acc_crosses_for"].mean()), 2),
            "acc_long_balls_pm": round(float(half_df["acc_long_balls_for"].mean()), 2),
            "offsides_pm": round(float(half_df["offsides_for"].mean()), 2),
            "corners_pm": round(float(half_df["corners_for"].mean()), 2),
        }

    # V5.0: EWMA / recent-5 vs full-tenure tactical trend detection
    recent_trend: Dict[str, Any] = {"available": False}
    if not valid_c.empty and len(valid_c) >= 4:
        vc_desc = valid_c.sort_values("kickoff_utc", ascending=False)
        r5 = vc_desc.head(5)
        r5_poss = round(float(r5["possession_pct"].mean()), 1)
        r5_ppda = round(float((r5["own_half_passes_against"] / r5["def_actions_for"].clip(lower=1)).mean()), 2)
        r5_npxg = round(float(r5["npxg_for"].mean()), 2)
        r5_forms = [str(f).strip() for f in tenure_df.head(5)["formation"].tolist() if str(f).strip()] if not tenure_df.empty else []
        r5_primary_form = Counter(r5_forms).most_common(1)[0][0] if r5_forms else primary_form
        recent_trend = {
            "available": True,
            "window_n": int(len(r5)),
            "recent_possession_pct": r5_poss,
            "possession_drift": round(r5_poss - avg_poss, 1),
            "recent_proxy_ppda": r5_ppda,
            "pressing_drift": round(r5_ppda - avg_ppda, 2),
            "recent_npxg_for": r5_npxg,
            "recent_primary_formation": r5_primary_form,
            "formation_drift_detected": bool(r5_primary_form and primary_form and r5_primary_form != primary_form),
        }

    # V5.0: Cross-team / multi-season coach career prior from Master Lakehouse tenure table (strictly causal)
    career_prior: Dict[str, Any] = {"available": False}
    if coach_id > 0:
        try:
            ct_df = store.lake.get_coach_tenure_summary(coach_id, before_utc=cutoff_utc)
            if not ct_df.empty:
                tot_m = int(ct_df["matches_count"].fillna(0).sum())
                tot_w = int(ct_df["wins"].fillna(0).sum()) if "wins" in ct_df.columns else 0
                tot_d = int(ct_df["draws"].fillna(0).sum()) if "draws" in ct_df.columns else 0
                tot_l = int(ct_df["losses"].fillna(0).sum()) if "losses" in ct_df.columns else 0
                if tot_m > 0:
                    career_prior = {
                        "available": True,
                        "total_recorded_matches": tot_m,
                        "wins": tot_w,
                        "draws": tot_d,
                        "losses": tot_l,
                        "career_ppg": round((3.0 * tot_w + tot_d) / max(tot_w + tot_d + tot_l, 1), 2) if (tot_w + tot_d + tot_l) > 0 else 0.0,
                        "teams_managed_recorded": int(ct_df["team_id"].nunique()),
                    }
        except Exception:
            pass

    # Substitutions, role deployments (annotated with live availability truth), conditional formation switches
    subs_df = store.tactical.get_team_substitutions(tid, before_utc=cutoff_utc)
    sub_habits = _compute_substitution_habits(subs_df, tenure_mids)

    players_df = (
        store.players.get_team_player_history_before(tid, cutoff_utc)
        if cutoff_utc is not None
        else store.players.get_team_appearances(tid, only_played=False)
    )
    avail_map = store.players.get_effective_availability(
        tid,
        before_utc=cutoff_utc,
        include_live_squad=(cutoff_utc is None),
    )
    role_deployments = _compute_role_deployments(players_df, tenure_mids)
    for rd in role_deployments:
        av = avail_map.get(int(rd["player_id"]))
        rd["availability_status"] = str(av["status"]) if av else "AVAILABLE"
        rd["is_available"] = not bool(av and av.get("is_hard_excluded"))
        rd["expected_return"] = str(av.get("expected_return") or "") if av else ""

    # Fetch unavailable counts per match for trigger analysis
    unavail_rows = []
    for mid in tenure_mids:
        u = store.players.get_match_unavailable(mid, team_id=tid)
        if not u.empty:
            unavail_rows.append(u)
    unavail_df = pd.concat(unavail_rows, ignore_index=True) if unavail_rows else pd.DataFrame()
    cond_switches = _compute_conditional_formation_triggers(tenure_df, unavail_df, primary_form)

    # Projected starting GK shot-stopping rate (strictly excluding injured/suspended GKs!)
    starting_gk: Dict[str, Any] = {"player_name": None, "goals_prevented_p90": None, "matches": 0}
    if players_df is not None and not players_df.empty:
        gk_df = players_df[(players_df["position_line"] == "GK") & (players_df["minutes_played"] >= 45)]
        if not gk_df.empty:
            gk_agg = (
                gk_df.groupby(["player_id", "player_name"])
                .agg(mins=("minutes_played", "sum"), gp=("goals_prevented", "sum"), games=("match_id", "nunique"))
                .sort_values("mins", ascending=False)
                .reset_index()
            )
            chosen_gk = None
            for _, grow in gk_agg.iterrows():
                g_av = avail_map.get(int(grow["player_id"]))
                if g_av and g_av.get("is_hard_excluded"):
                    continue
                chosen_gk = grow
                break
            if chosen_gk is None:
                chosen_gk = gk_agg.iloc[0]
            if float(chosen_gk["mins"]) >= 90.0:
                gk_m = float(chosen_gk["mins"])
                gk_eb_p90 = round((float(chosen_gk["gp"]) / (gk_m / 90.0)) * (gk_m / (gk_m + 360.0)), 3)
                starting_gk = {
                    "player_id": int(chosen_gk["player_id"]),
                    "player_name": str(chosen_gk["player_name"]),
                    "goals_prevented_p90": gk_eb_p90,
                    "matches": int(chosen_gk["games"]),
                }

    return {
        "available": True,
        "team_id": tid,
        "team_name": team_name,
        "coach_id": coach_id,
        "coach_name": coach_name,
        "confidence": conf.value,
        "sample_matches": int(sample_n),
        "tenure_info": tenure_info,
        "career_prior": career_prior,
        "primary_formation": primary_form,
        "secondary_formation": secondary_form,
        "formation_family": formation_family(primary_form),
        "formation_distribution": form_dist,
        "formation_entropy": entropy,
        "starter_avg_age": starter_avg_age,
        "style_vector": {
            "avg_possession_pct": avg_poss,
            "avg_half_pitch_tilt": avg_tilt,
            "avg_proxy_ppda": avg_ppda,
            "avg_npxg_for": avg_npxg_for,
            "avg_npxg_against": avg_npxg_ag,
            "attacking_zones_pct": az_avg,
            "mean_h1_to_h2_zone_shift": mean_h1_h2_shift,
        },
        "half_and_momentum_profile": half_metrics,
        "recent_trend": recent_trend,
        "style_codes": style_codes,
        "five_channels": five_channels,
        "tempo_15m": tempo_15m,
        "substitution_habits": sub_habits,
        "role_deployments": role_deployments,
        "conditional_formation_triggers": cond_switches,
        "starting_gk": starting_gk,
    }
