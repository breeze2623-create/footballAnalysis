from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.math_utils import clamp
from src.contracts.engine_protocol import ConfidenceTier, FactorContribution, FactorDomain
from src.engine.simulation.expectation import ENV_INTENSITY_MAX, ENV_INTENSITY_MIN
from src.storage.repositories import StorageFacade


_UCL_IDS = {42}
_EURO_SECONDARY_IDS = {73, 10216}


def classify_competition_tier(
    competition_id: int,
    competition_name: str,
    total_teams: int = 0,
    domestic_league_id: int = 0,
) -> str:
    """Dynamically classify any global competition into strategic priority tiers without hardcoded league lock-in."""
    cid = int(competition_id or 0)
    cname = str(competition_name or "").lower()
    if cid in _UCL_IDS or "champions league" in cname:
        return "UEFA_CHAMPIONS_LEAGUE"
    if cid in _EURO_SECONDARY_IDS or "europa" in cname or "conference" in cname:
        return "UEFA_SECONDARY_CUP"
    if any(k in cname for k in ("coppa", "fa cup", "efl", "carabao", "copa del rey", "dfb", "coupe", "cup", "pokal", "taça")):
        return "DOMESTIC_CUP"
    if (domestic_league_id > 0 and cid == int(domestic_league_id)) or (12 <= int(total_teams or 0) <= 24):
        return "DOMESTIC_LEAGUE"
    if any(
        k in cname
        for k in (
            "serie a", "premier league", "la liga", "laliga", "bundesliga", "ligue 1",
            "eredivisie", "primeira", "liga portugal", "championship", "super lig", "pro league",
        )
    ):
        return "DOMESTIC_LEAGUE"
    return "OTHER_COMPETITION"


def _evaluate_table_stakes(st_row: Optional[Dict[str, Any]], comp_tier: str) -> Tuple[str, Dict[str, Any]]:
    """Derive objective table-pressure code from standings row."""
    if not st_row:
        return "CAUSAL_UNAVAILABLE", {}

    rank = int(st_row.get("rank_idx", 0))
    total = int(st_row.get("total_teams", 0))
    pts = int(st_row.get("pts", 0))
    played = int(st_row.get("played", 0))
    d1 = int(st_row.get("pts_to_top1", 0))
    d4 = int(st_row.get("pts_to_top4", 0))
    d8 = int(st_row.get("pts_to_top8", 0))
    d24 = int(st_row.get("pts_to_playoff_cut", 0))
    d_rel = int(st_row.get("pts_to_relegation", 0))

    summary = {
        "competition_id": int(st_row.get("competition_id", 0)),
        "competition_name": str(st_row.get("competition_name", "")),
        "rank_idx": rank,
        "total_teams": total,
        "played": played,
        "pts": pts,
        "pts_to_top1": d1,
        "pts_to_top4": d4,
        "pts_to_top8": d8,
        "pts_to_playoff_cut": d24,
        "pts_to_relegation": d_rel,
    }

    if comp_tier == "DOMESTIC_LEAGUE":
        if rank <= 4 and abs(d1) <= 6:
            return "TITLE_AND_UCL_RACE", summary
        if abs(d4) <= 5:
            return "UCL_TOP4_RACE", summary
        if total >= 16 and (rank >= total - 4 or d_rel <= 3):
            return "RELEGATION_FIGHT", summary
        return "LEAGUE_MID_TABLE", summary

    if comp_tier in ("UEFA_CHAMPIONS_LEAGUE", "UEFA_SECONDARY_CUP") and total >= 24:
        if rank <= 8:
            return "EURO_DIRECT_TOP8_ZONE", summary
        if rank <= 24:
            if d24 <= 2:
                return "EURO_PLAYOFF_ELIMINATION_EDGE", summary
            return "EURO_PLAYOFF_MIDDLE_ZONE", summary
        return "EURO_BELOW_PLAYOFF_CUT", summary

    return "KNOCKOUT_OR_CUP_MATCH", summary


def _measure_historical_cup_rotation(
    conn,
    team_id: int,
    domestic_league_id: int,
    cutoff_utc: Optional[datetime],
) -> Dict[str, Any]:
    """
    Empirically calibrate the coach's ACTUAL rotation difference between domestic league matches
    and European/domestic cup matches from historical starting lineups (zero guessing).
    """
    store = StorageFacade(conn)
    meta_df = store.tactical.get_team_tactical_meta(team_id, before_utc=cutoff_utc)
    if meta_df.empty or len(meta_df) < 4:
        return {"available": False, "league_matches": 0, "cup_matches": 0}

    lg_df = meta_df[meta_df["competition_id"].astype(int) == int(domestic_league_id)]
    cup_df = meta_df[meta_df["competition_id"].astype(int) != int(domestic_league_id)]
    if lg_df.empty or cup_df.empty:
        return {
            "available": False,
            "league_matches": int(len(lg_df)),
            "cup_matches": int(len(cup_df)),
        }

    players_df = (
        store.players.get_team_player_history_before(team_id, cutoff_utc)
        if cutoff_utc is not None
        else store.players.get_team_appearances(team_id, only_played=True)
    )
    if players_df.empty:
        return {"available": False, "league_matches": int(len(lg_df)), "cup_matches": int(len(cup_df))}

    # Identify top-11 most-started league players as the team's "First-Choice XI"
    lg_mids = set(int(m) for m in lg_df["match_id"].tolist())
    cup_mids = set(int(m) for m in cup_df["match_id"].tolist())
    starters = players_df[players_df["is_starter"].astype(bool)]
    lg_starters = starters[starters["match_id"].isin(lg_mids)]
    cup_starters = starters[starters["match_id"].isin(cup_mids)]

    if lg_starters.empty or cup_starters.empty:
        return {"available": False, "league_matches": int(len(lg_df)), "cup_matches": int(len(cup_df))}

    core11 = set(
        int(pid)
        for pid in lg_starters.groupby("player_id")["match_id"].nunique().sort_values(ascending=False).head(11).index
    )

    lg_overlap = float(lg_starters.groupby("match_id")["player_id"].apply(lambda s: len(set(s) & core11) / 11.0).mean())
    cup_overlap = float(cup_starters.groupby("match_id")["player_id"].apply(lambda s: len(set(s) & core11) / 11.0).mean())
    rotation_gap = round(lg_overlap - cup_overlap, 3)

    lg_age = float(lg_df["starter_avg_age"].replace(0, pd.NA).dropna().mean() or 0.0)
    cup_age = float(cup_df["starter_avg_age"].replace(0, pd.NA).dropna().mean() or 0.0)

    return {
        "available": True,
        "league_matches": int(len(lg_df)),
        "cup_matches": int(len(cup_df)),
        "league_core11_share": round(lg_overlap, 3),
        "cup_core11_share": round(cup_overlap, 3),
        "cup_rotation_delta": rotation_gap,
        "league_starter_avg_age": round(lg_age, 2),
        "cup_starter_avg_age": round(cup_age, 2),
    }


def _build_team_environment_side(
    conn,
    team_id: int,
    domestic_league_id: int,
    target_comp_id: int,
    target_comp_name: str,
    target_kickoff_utc: Optional[datetime],
    target_match_id: Optional[int],
    cutoff_utc: Optional[datetime],
    opp_baselines: Optional[Dict[int, Dict[str, Any]]] = None,
    tactical_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build objective competition, standings, look-ahead congestion, and cup-rotation profile for one team."""
    tp = tactical_params or {}
    d_cup_int = float(tp.get("sandwich_cup_intensity_delta", -0.03))
    d_prio_int = float(tp.get("sandwich_priority_intensity_delta", -0.025))
    d_stakes_boost = float(tp.get("high_stakes_intensity_boost", 0.015))

    eff_dom_lg_id = int(domestic_league_id or 0)
    if conn is None or int(team_id) <= 0:
        comp_tier = classify_competition_tier(target_comp_id, target_comp_name, domestic_league_id=eff_dom_lg_id)
        return {
            "available": False,
            "team_id": int(team_id or 0),
            "competition_tier": comp_tier,
            "standings_tier": "CAUSAL_UNAVAILABLE",
            "rotation_propensity": 0.0,
            "intensity_mod": 1.0,
        }

    store = StorageFacade(conn)
    if eff_dom_lg_id <= 0:
        try:
            tm_rec = store.lake.get_team_master(int(team_id))
            if tm_rec and int(tm_rec.get("primary_league_id") or 0) > 0:
                eff_dom_lg_id = int(tm_rec["primary_league_id"])
        except Exception:
            pass

    st_df = store.environment.get_team_standings(int(team_id), cutoff_utc=cutoff_utc)

    cur_st_row: Optional[Dict[str, Any]] = None
    dom_st_row: Optional[Dict[str, Any]] = None
    all_comp_standings: List[Dict[str, Any]] = []
    if not st_df.empty:
        for _, r in st_df.iterrows():
            rd = r.to_dict()
            all_comp_standings.append(
                {
                    "competition_id": int(rd["competition_id"]),
                    "competition_name": str(rd["competition_name"]),
                    "rank_idx": int(rd["rank_idx"]),
                    "total_teams": int(rd["total_teams"]),
                    "played": int(rd["played"]),
                    "pts": int(rd["pts"]),
                    "pts_to_top1": int(rd["pts_to_top1"]),
                    "pts_to_top4": int(rd["pts_to_top4"]),
                    "pts_to_playoff_cut": int(rd["pts_to_playoff_cut"]),
                    "pts_to_relegation": int(rd["pts_to_relegation"]),
                }
            )
            if int(rd["competition_id"]) == int(target_comp_id):
                cur_st_row = rd
            row_tier = classify_competition_tier(
                int(rd["competition_id"]),
                str(rd["competition_name"]),
                total_teams=int(rd.get("total_teams") or 0),
                domestic_league_id=eff_dom_lg_id,
            )
            if (eff_dom_lg_id > 0 and int(rd["competition_id"]) == eff_dom_lg_id) or row_tier == "DOMESTIC_LEAGUE":
                if dom_st_row is None:
                    dom_st_row = rd
                    if eff_dom_lg_id <= 0:
                        eff_dom_lg_id = int(rd["competition_id"])

    cur_total_teams = int((cur_st_row or {}).get("total_teams") or 0)
    comp_tier = classify_competition_tier(
        target_comp_id,
        target_comp_name,
        total_teams=cur_total_teams,
        domestic_league_id=eff_dom_lg_id,
    )

    stakes_code, stakes_detail = _evaluate_table_stakes(cur_st_row, comp_tier)
    dom_stakes_code, dom_stakes_detail = _evaluate_table_stakes(dom_st_row, "DOMESTIC_LEAGUE")
    standings_tier = "CAUSAL_READY" if (cur_st_row is not None or dom_st_row is not None) else "CAUSAL_UNAVAILABLE"

    # Look-ahead schedule congestion within next 7 days (strictly AFTER target_kickoff_utc)
    next_fixture: Optional[Dict[str, Any]] = None
    hours_to_next: Optional[float] = None
    sandwich_code = "NO_IMMEDIATE_CONGESTION"
    if target_kickoff_utc is not None:
        la_df = store.environment.get_lookahead_fixtures(
            team_id=int(team_id),
            target_kickoff_utc=target_kickoff_utc,
            target_match_id=target_match_id,
            horizon_days=7,
        )
        if not la_df.empty:
            nxt = la_df.iloc[0]
            nxt_ko = pd.to_datetime(nxt["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            hours_to_next = round((nxt_ko - target_kickoff_utc.replace(tzinfo=None)).total_seconds() / 3600.0, 1)
            nxt_cid = int(nxt["competition_id"])
            nxt_cname = str(nxt["competition_name"] or "")
            nxt_tier = classify_competition_tier(nxt_cid, nxt_cname, domestic_league_id=eff_dom_lg_id)
            nxt_opp_id = int(nxt["opponent_id"])
            nxt_opp_base = (opp_baselines or {}).get(nxt_opp_id)
            nxt_opp_strong = bool(nxt_opp_base and float(nxt_opp_base.get("xg_for", 1.32)) >= 1.45)

            next_fixture = {
                "match_id": int(nxt["match_id"]),
                "competition_id": nxt_cid,
                "competition_name": nxt_cname,
                "competition_tier": nxt_tier,
                "opponent_id": nxt_opp_id,
                "opponent_name": str(nxt["opponent_name"] or ""),
                "kickoff_utc": nxt_ko.isoformat(),
                "is_home": bool(nxt["is_home"]),
                "hours_after_target": hours_to_next,
                "next_opp_strong": nxt_opp_strong,
            }
            if hours_to_next <= 96.0:
                if comp_tier in ("UEFA_SECONDARY_CUP", "DOMESTIC_CUP") and nxt_tier == "DOMESTIC_LEAGUE":
                    sandwich_code = "CUP_BEFORE_LEAGUE_SANDWICH"
                elif comp_tier == "DOMESTIC_LEAGUE" and nxt_tier == "UEFA_CHAMPIONS_LEAGUE":
                    sandwich_code = "LEAGUE_BEFORE_UCL_SANDWICH"
                else:
                    sandwich_code = "TIGHT_96H_TURNAROUND"

    hist_rot = _measure_historical_cup_rotation(conn, int(team_id), eff_dom_lg_id, cutoff_utc)

    # Compute bounded objective rotation propensity & intensity_mod
    rot_prop = 0.05
    intensity_delta = 0.0
    signal_codes: List[str] = []
    gate10_prompts: List[str] = []

    if sandwich_code == "CUP_BEFORE_LEAGUE_SANDWICH":
        rot_prop += 0.30
        intensity_delta += d_cup_int
        signal_codes.append("CUP_BEFORE_LEAGUE_SANDWICH")
        if dom_stakes_code in ("TITLE_AND_UCL_RACE", "UCL_TOP4_RACE", "RELEGATION_FIGHT"):
            rot_prop += 0.25
            intensity_delta += d_prio_int
            signal_codes.append(f"DOMESTIC_PRIORITY_{dom_stakes_code}")
            gate10_prompts.append("VERIFY_SECONDARY_CUP_ROTATION_PRIORITY")
        if next_fixture and not next_fixture["is_home"]:
            rot_prop += 0.08
            intensity_delta -= 0.01
            signal_codes.append("NEXT_FIXTURE_AWAY_TRAVEL")
        if next_fixture and next_fixture.get("next_opp_strong"):
            rot_prop += 0.10
            intensity_delta -= 0.01
            signal_codes.append("NEXT_FIXTURE_STRONG_OPPONENT")
    elif sandwich_code == "LEAGUE_BEFORE_UCL_SANDWICH":
        rot_prop += 0.22
        intensity_delta -= 0.02
        signal_codes.append("LEAGUE_BEFORE_UCL_SANDWICH")
        if next_fixture and not next_fixture["is_home"]:
            rot_prop += 0.06
            intensity_delta -= 0.005
            signal_codes.append("NEXT_FIXTURE_AWAY_TRAVEL")
        if next_fixture and next_fixture.get("next_opp_strong"):
            rot_prop += 0.08
            intensity_delta -= 0.005
            signal_codes.append("NEXT_FIXTURE_STRONG_OPPONENT")
    elif sandwich_code == "TIGHT_96H_TURNAROUND":
        rot_prop += 0.15
        intensity_delta -= 0.015
        signal_codes.append("TIGHT_96H_TURNAROUND")
        if next_fixture and next_fixture.get("next_opp_strong"):
            rot_prop += 0.08
            intensity_delta -= 0.005
            signal_codes.append("NEXT_FIXTURE_STRONG_OPPONENT")

    # Empirical calibration from coach's actual historical cup-vs-league rotation behavior
    if comp_tier in ("UEFA_SECONDARY_CUP", "DOMESTIC_CUP") and hist_rot.get("available"):
        cup_rot_delta = float(hist_rot.get("cup_rotation_delta", 0.0))
        if cup_rot_delta >= 0.15:
            rot_prop += clamp(cup_rot_delta, 0.0, 0.30)
            intensity_delta -= clamp(cup_rot_delta * 0.12, 0.0, 0.03)
            signal_codes.append("HISTORICAL_COACH_CUP_ROTATION_CONFIRMED")
        elif cup_rot_delta <= 0.05:
            rot_prop -= 0.10
            intensity_delta += 0.01
            signal_codes.append("HISTORICAL_COACH_FULL_STRENGTH_IN_CUP")

    # Current-competition stakes modulation (strictly UEFA-only for KNOCKOUT_OR_CUP_MATCH so domestic cups aren't inverted!)
    if stakes_code == "KNOCKOUT_OR_CUP_MATCH" and comp_tier in ("UEFA_CHAMPIONS_LEAGUE", "UEFA_SECONDARY_CUP"):
        rot_prop -= 0.30
        intensity_delta += 0.025
        signal_codes.append("UEFA_KNOCKOUT_FULL_STRENGTH")
    elif stakes_code in ("EURO_PLAYOFF_ELIMINATION_EDGE", "EURO_BELOW_PLAYOFF_CUT"):
        rot_prop -= 0.15
        intensity_delta += 0.015
        signal_codes.append(f"HIGH_STAKES_{stakes_code}")
    elif stakes_code == "EURO_DIRECT_TOP8_ZONE":
        st_played = int(stakes_detail.get("played", 0) or 0)
        st_top8_buf = int(stakes_detail.get("pts_to_top8", 0) or 0)
        if st_played >= 6 or st_top8_buf >= 3:
            rot_prop += 0.15
            intensity_delta -= 0.01
            signal_codes.append("EURO_DIRECT_TOP8_COMFORT")

    # High-stakes relegation or title six-pointer boost
    if comp_tier == "DOMESTIC_LEAGUE" and stakes_code in ("TITLE_AND_UCL_RACE", "RELEGATION_FIGHT"):
        intensity_delta += d_stakes_boost
        rot_prop = max(0.0, rot_prop - 0.10)
        signal_codes.append(f"HIGH_STAKES_{stakes_code}")

    rot_prop = round(clamp(rot_prop, 0.0, 0.95), 3)
    intensity_mod = round(clamp(1.0 + intensity_delta, ENV_INTENSITY_MIN, ENV_INTENSITY_MAX), 4)

    strategic_posture = "FULL_STRENGTH"
    if rot_prop >= 0.50:
        strategic_posture = "STRATEGIC_ROTATION_LIKELY"
    elif rot_prop >= 0.30:
        strategic_posture = "MODERATE_ROTATION_WATCH"

    return {
        "available": True,
        "team_id": int(team_id),
        "competition_id": int(target_comp_id),
        "competition_name": target_comp_name,
        "competition_tier": comp_tier,
        "standings_tier": standings_tier,
        "current_stakes_code": stakes_code,
        "current_stakes_detail": stakes_detail,
        "domestic_stakes_code": dom_stakes_code,
        "domestic_stakes_detail": dom_stakes_detail,
        "all_standings": all_comp_standings,
        "sandwich_code": sandwich_code,
        "next_fixture_7d": next_fixture,
        "historical_cup_rotation": hist_rot,
        "strategic_posture": strategic_posture,
        "rotation_propensity": rot_prop,
        "intensity_mod": intensity_mod,
        "signal_codes": signal_codes,
        "gate10_prompts": gate10_prompts,
    }


def build_environment_context(
    team_conn,
    cfg: Dict[str, Any],
    opponent_conn,
    opponent_id: Optional[int],
    target_comp_id: int,
    target_comp_name: str,
    target_kickoff_utc: Optional[datetime],
    target_match_id: Optional[int] = None,
    cutoff_utc: Optional[datetime] = None,
    tactical_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[FactorContribution]]:
    """
    Build symmetric bidirectional Competition/Standings/Schedule Environment Context for BOTH
    our team and the opponent, strictly adhering to `cutoff_utc` anti-leakage guarantees.
    """
    our_tid = int(cfg["fotmob_team_id"])
    dom_lg_id = int(cfg.get("fotmob_league_id", 0))
    opp_baselines = StorageFacade(team_conn).baselines.get_opponent_map() if team_conn is not None else {}

    our_env = _build_team_environment_side(
        conn=team_conn,
        team_id=our_tid,
        domestic_league_id=dom_lg_id,
        target_comp_id=target_comp_id,
        target_comp_name=target_comp_name,
        target_kickoff_utc=target_kickoff_utc,
        target_match_id=target_match_id,
        cutoff_utc=cutoff_utc,
        opp_baselines=opp_baselines,
        tactical_params=tactical_params,
    )
    opp_env = _build_team_environment_side(
        conn=opponent_conn if opponent_conn is not None else team_conn,
        team_id=int(opponent_id or 0),
        domestic_league_id=0,
        target_comp_id=target_comp_id,
        target_comp_name=target_comp_name,
        target_kickoff_utc=target_kickoff_utc,
        target_match_id=target_match_id,
        cutoff_utc=cutoff_utc,
        opp_baselines=opp_baselines,
        tactical_params=tactical_params,
    )

    # Net relative intensity modifier (bounded strictly to [ENV_INTENSITY_MIN, ENV_INTENSITY_MAX])
    our_int = float(our_env.get("intensity_mod", 1.0))
    opp_int = float(opp_env.get("intensity_mod", 1.0))
    net_intensity_mod = round(clamp(our_int / max(opp_int, 0.85), ENV_INTENSITY_MIN, ENV_INTENSITY_MAX), 4)

    factors: List[FactorContribution] = []
    if abs(our_int - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"ENV_OUR_{our_env['strategic_posture']}",
                domain=FactorDomain.ENVIRONMENT,
                target_metric="expected_npxg_for",
                value=our_int,
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if our_env["standings_tier"] == "CAUSAL_READY" else ConfidenceTier.MEDIUM,
                sample_n=int((our_env.get("historical_cup_rotation") or {}).get("cup_matches", 0) or 1),
                unit="ratio",
                higher_is_better=True,
                evidence={
                    "competition_tier": our_env["competition_tier"],
                    "sandwich_code": our_env["sandwich_code"],
                    "rotation_propensity": our_env["rotation_propensity"],
                    "domestic_stakes": our_env["domestic_stakes_code"],
                },
            )
        )
    if abs(opp_int - 1.0) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code=f"ENV_OPP_{opp_env['strategic_posture']}",
                domain=FactorDomain.ENVIRONMENT,
                target_metric="expected_npxg_against",
                value=opp_int,
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if opp_env["standings_tier"] == "CAUSAL_READY" else ConfidenceTier.MEDIUM,
                sample_n=1,
                unit="ratio",
                higher_is_better=False,
                evidence={
                    "opp_sandwich_code": opp_env["sandwich_code"],
                    "opp_rotation_propensity": opp_env["rotation_propensity"],
                    "opp_domestic_stakes": opp_env["domestic_stakes_code"],
                },
            )
        )

    payload = {
        "available": True,
        "our_environment": our_env,
        "opponent_environment": opp_env,
        "environment_deltas": {
            "intensity_mod": net_intensity_mod,
            "our_intensity_mod": our_int,
            "opp_intensity_mod": opp_int,
        },
        "gate10_prompts": sorted(set(our_env.get("gate10_prompts", []) + opp_env.get("gate10_prompts", []))),
    }
    return payload, factors
