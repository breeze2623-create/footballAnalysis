from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.app.radar.axes import (
    FIVE_CHANNEL_AXES,
    GK_PLAYER_AXES,
    MATCH_RADAR_AXES,
    OUTFIELD_PLAYER_AXES,
    normalize_axis,
    normalize_match_vector,
)
from src.app.radar.match_model import (
    _compute_baseline_from_matches,
    build_post_match_review,
    build_pre_match_preview,
)
from src.common.math_utils import clamp as _clamp
from src.storage.repositories import StorageFacade


def build_team_and_channel_radars(
    conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    preloaded_matches: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Build Team Season Tactical 7-Axis Radar and Five-Channel Attack vs Defense Radar."""
    tid = cfg["fotmob_team_id"]
    df_m = preloaded_matches if preloaded_matches is not None else StorageFacade(conn).matches.get_team_matches(tid, ascending=True)
    valid_m = df_m[df_m["imputed_flag"] == 0].copy() if not df_m.empty else pd.DataFrame()
    baseline = _compute_baseline_from_matches(valid_m, cfg)

    p_for = float(cfg["league_prior_npxg"])
    p_ag = float(cfg["league_prior_npxga"])
    league_ref_raw = {
        "open_play_xg_for": round(p_for * 0.78, 3),
        "set_play_xg_diff": 0.0,
        "finishing_edge": 0.0,
        "half_pitch_tilt": 0.50,
        "proxy_ppda": 11.0,
        "npxg_against": round(p_ag, 3),
        "gk_goals_prevented": 0.0,
    }
    league_ref_scores = normalize_match_vector(league_ref_raw)

    team_radar = {
        "axes": MATCH_RADAR_AXES,
        "team_raw": baseline["raw_metrics"],
        "team_scores": baseline["scores"],
        "league_prior_raw": league_ref_raw,
        "league_prior_scores": league_ref_scores,
        "radar_series": [
            {"name": "联赛先验基准 (League Prior)", "values": league_ref_scores, "style": "baseline"},
            {"name": f"{cfg['team_name']} 赛季净效", "values": baseline["scores"], "style": "actual"},
        ],
    }

    ch_map = engine1.get("team_engine1", {}).get("five_channels", {}) if isinstance(engine1, dict) else {}
    ch_for_raw = [float(ch_map.get(c["key"], {}).get("npxg_for", 0.0)) for c in FIVE_CHANNEL_AXES]
    ch_ag_raw = [float(ch_map.get(c["key"], {}).get("npxg_against", 0.0)) for c in FIVE_CHANNEL_AXES]
    max_ch = max(max(ch_for_raw + ch_ag_raw, default=1.0), 0.5)
    scale_top = round(max_ch * 1.15, 2)

    ch_for_scores = [normalize_axis(v, 0.0, scale_top, True) for v in ch_for_raw]
    ch_ag_scores = [normalize_axis(v, 0.0, scale_top, True) for v in ch_ag_raw]

    channel_rows = []
    for c in FIVE_CHANNEL_AXES:
        cdata = ch_map.get(c["key"], {"npxg_for": 0.0, "npxg_against": 0.0, "shots_for": 0, "shots_against": 0})
        nf = float(cdata.get("npxg_for", 0.0))
        na = float(cdata.get("npxg_against", 0.0))
        sf = int(cdata.get("shots_for", 0))
        sa = int(cdata.get("shots_against", 0))
        channel_rows.append({
            "channel_key": c["key"],
            "channel_zh": c["label_zh"],
            "channel_en": c["label_en"],
            "npxg_for": round(nf, 2),
            "shots_for": sf,
            "npxg_per_shot_for": round(nf / sf, 3) if sf > 0 else 0.0,
            "npxg_against": round(na, 2),
            "shots_against": sa,
            "npxg_per_shot_against": round(na / sa, 3) if sa > 0 else 0.0,
            "net_npxg": round(nf - na, 2),
        })

    channels_radar = {
        "axes": FIVE_CHANNEL_AXES,
        "scale_max_npxg": scale_top,
        "table_rows": channel_rows,
        "radar_series": [
            {"name": "进攻产出 (NPxG For)", "values": ch_for_scores, "style": "actual"},
            {"name": "防守受压 (NPxG Against)", "values": ch_ag_scores, "style": "conceded"},
        ],
    }

    return {"team_radar": team_radar, "five_channels_radar": channels_radar}


def _score_outfield_player(p: Dict[str, Any]) -> List[float]:
    fin = normalize_axis(p.get("gs_weighted_xg_p90", 0.0) * 1.4 + 0.12 * p.get("finishing_xgot_minus_xg", 0.0), 0.0, 0.9, True)
    cre = normalize_axis(p.get("gs_weighted_xa_p90", 0.0) * 2.0 + p.get("chances_created_p90", 0.0) * 0.25, 0.0, 1.3, True)
    prog = normalize_axis(p.get("progression_passes_p90", 0.0) * 0.7 + (p.get("pass_acc_pct", 70.0) - 65.0) * 0.15, 0.0, 10.5, True)
    off_d = normalize_axis(
        p.get("dribbles_succ_p90", 0.0) * 1.3 + p.get("fouls_drawn_p90", 0.0) * 0.7 - p.get("possession_lost_p90", 0.0) * 0.12,
        -1.0,
        4.5,
        True,
    )
    def_d = normalize_axis(
        p.get("def_actions_p90", 0.0) - p.get("dribbled_past_p90", 0.0) * 1.0 - p.get("errors_led_shot", 0) * 0.8,
        -1.0,
        5.5,
        True,
    )
    aerial = normalize_axis(p.get("aerials_won_p90", 0.0), 0.0, 3.5, True)
    if p.get("physical_mode") == "tracking" and p.get("distance_km_p90") is not None:
        phys = normalize_axis(float(p["distance_km_p90"]), 8.5, 12.2, True)
    else:
        phys = normalize_axis(p.get("high_intensity_events_p90", 0.0), 1.0, 9.0, True)
    health_raw = float(p.get("availability_squad_pct", 0.0)) - (15.0 if p.get("is_muscle_injury") else 0.0)
    health = normalize_axis(health_raw, 0.0, 100.0, True)

    cv = p.get("consistency_cv")
    cv_bonus = (0.14 - float(cv)) * 8.0 if cv is not None else 0.0
    on_off = p.get("on_off_npxg_diff_p90")
    oo_bonus = _clamp(float(on_off), -1.0, 1.0) * 0.4 if on_off is not None else 0.0
    stab = normalize_axis(float(p.get("rating_avg_15m", 6.5)) + cv_bonus + oo_bonus, 5.8, 8.2, True)

    return [fin, cre, prog, off_d, def_d, aerial, phys, health, stab]


def _score_gk_player(p: Dict[str, Any]) -> List[float]:
    shot_stop = normalize_axis(float(p.get("gk_goals_prevented", 0.0)), -3.0, 4.0, True)
    pass_acc = normalize_axis(float(p.get("pass_acc_pct", 65.0)), 45.0, 92.0, True)
    prog = normalize_axis(float(p.get("progression_passes_p90", 0.0)), 0.0, 5.0, True)
    health_raw = float(p.get("availability_squad_pct", 0.0)) - (15.0 if p.get("is_muscle_injury") else 0.0)
    health = normalize_axis(health_raw, 0.0, 100.0, True)
    rating = normalize_axis(float(p.get("rating_avg_15m", 6.5)), 5.8, 8.2, True)
    cv = p.get("consistency_cv")
    stab = normalize_axis(float(cv), 0.02, 0.16, False) if cv is not None else 50.0
    return [shot_stop, pass_acc, prog, health, rating, stab]


def build_player_line_radars(
    engine1: Dict[str, Any],
    top_n_per_line: int = 5,
    engine2_ml: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build MECE Four-Line (GK / DEF / MID / FWD) Player 9-Dim Radar profiles."""
    core = engine1.get("core_players_by_9dims", []) if isinstance(engine1, dict) else []
    small = engine1.get("small_sample_watch", []) if isinstance(engine1, dict) else []

    ml_by_pid: Dict[int, Dict[str, Any]] = {}
    ml_by_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(engine2_ml, dict) and engine2_ml.get("available"):
        for mp in engine2_ml.get("players", []):
            if mp.get("player_id") is not None:
                ml_by_pid[int(mp["player_id"])] = mp
            if mp.get("player_name"):
                ml_by_name[str(mp["player_name"]).strip().lower()] = mp

    def _annotate_ml(plist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not ml_by_pid and not ml_by_name:
            return plist
        annotated = []
        for p in plist:
            row = dict(p)
            mp = ml_by_pid.get(int(p["player_id"])) if p.get("player_id") is not None else None
            if mp is None and p.get("player_name"):
                mp = ml_by_name.get(str(p["player_name"]).strip().lower())
            if mp is not None:
                row["ml_readiness_score"] = mp["readiness_score"]
                row["ml_risk_tier"] = mp["risk_tier"]
                row["ml_quadrant"] = mp["quadrant"]
                row["ml_tactical_role"] = mp["tactical_role"]
            annotated.append(row)
        return annotated

    line_names = {
        "GK": "门将线 (GK)",
        "DEF": "后卫线 (DEF)",
        "MID": "中场线 (MID)",
        "FWD": "前锋线 (FWD)",
    }
    out: Dict[str, Any] = {}
    for line in ("GK", "DEF", "MID", "FWD"):
        axes = GK_PLAYER_AXES if line == "GK" else OUTFIELD_PLAYER_AXES
        score_fn = _score_gk_player if line == "GK" else _score_outfield_player
        core_line = _annotate_ml([p for p in core if p.get("line") == line])
        small_line = _annotate_ml(sorted([p for p in small if p.get("line") == line], key=lambda x: -int(x.get("window_mins", 0))))

        using_small_fallback = False
        plot_candidates = core_line[:top_n_per_line]
        if not plot_candidates and small_line:
            plot_candidates = small_line[:min(3, len(small_line))]
            using_small_fallback = True

        series = []
        for idx, p in enumerate(plot_candidates):
            tag = " [小样本]" if using_small_fallback else ""
            series.append({
                "name": f"{p['player_name']} ({p['window_mins']}m){tag}",
                "player_name": p["player_name"],
                "values": score_fn(p),
                "style": f"player_{idx}",
            })

        out[line] = {
            "line": line,
            "title": line_names[line],
            "axes": axes,
            "core_count": len(core_line),
            "small_sample_count": len(small_line),
            "using_small_sample_fallback": using_small_fallback,
            "radar_series": series,
            "core_players": core_line,
            "small_sample_players": small_line,
        }
    return out


def build_all_radar_outputs(
    conn,
    cfg: Dict[str, Any],
    engine1: Dict[str, Any],
    engine2: Dict[str, Any],
    review_match_id: Optional[int] = None,
    preview_opponent: Optional[str] = None,
    preview_is_home: Optional[bool] = None,
    engine2_ml: Optional[Dict[str, Any]] = None,
    physical_audit: Optional[Dict[str, Any]] = None,
    tactical_deltas: Optional[Dict[str, Any]] = None,
    env_deltas: Optional[Dict[str, Any]] = None,
    preview_opp_map: Optional[Dict[int, Dict[str, Any]]] = None,
    review_opp_map: Optional[Dict[int, Dict[str, Any]]] = None,
    schedule_params: Optional[Dict[str, Any]] = None,
    sim_params: Optional[Dict[str, Any]] = None,
    review_tactical_deltas: Optional[Dict[str, Any]] = None,
    review_env_deltas: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble complete MECE radar profiles + pre-match preview + post-match review (single DB read shared)."""
    tid = cfg["fotmob_team_id"]
    store = StorageFacade(conn)
    df_matches = store.matches.get_team_matches(tid, ascending=True)
    opp_map = preview_opp_map if preview_opp_map is not None else store.baselines.get_opponent_map()

    tc = build_team_and_channel_radars(conn, cfg, engine1, preloaded_matches=df_matches)
    player_lines = build_player_line_radars(engine1, engine2_ml=engine2_ml)
    preview = build_pre_match_preview(
        conn,
        cfg,
        engine2,
        opponent_name_override=preview_opponent,
        is_home_override=preview_is_home,
        engine2_ml=engine2_ml,
        preloaded_matches=df_matches,
        preloaded_opp_map=opp_map,
        tactical_deltas=tactical_deltas,
        env_deltas=env_deltas,
        schedule_params=schedule_params,
        sim_params=sim_params,
    )
    review = build_post_match_review(
        conn,
        cfg,
        match_id=review_match_id,
        physical_audit=physical_audit,
        preloaded_matches=df_matches,
        preloaded_opp_map=review_opp_map,
        tactical_deltas=review_tactical_deltas,
        env_deltas=review_env_deltas,
        schedule_params=schedule_params,
        sim_params=sim_params,
    )

    return {
        "radar_profiles": {
            "team_radar": tc["team_radar"],
            "five_channels_radar": tc["five_channels_radar"],
            "player_line_radars": player_lines,
        },
        "match_preview": preview,
        "match_review": review,
    }
