from typing import Any, Dict, Optional
import pandas as pd


def _gs_weight(goal_diff: int) -> float:
    ad = abs(goal_diff)
    return 1.0 if ad <= 1 else (0.7 if ad == 2 else 0.3)


def _slice_channel(y: float, pitch_w: float) -> str:
    """动态适配球场宽度(68或100)；进攻朝右(x增)时 y=0为左侧边线，y=pitch_w为右侧边线"""
    ratio = min(max(y / max(pitch_w, 1.0), 0.0), 1.0)
    if ratio < 0.2:
        return "Left_Wing"
    if ratio < 0.4:
        return "Left_HalfSpace"
    if ratio < 0.6:
        return "Center"
    if ratio < 0.8:
        return "Right_HalfSpace"
    return "Right_Wing"


def _compute_on_off(pid: int, df_p_all: pd.DataFrame, s11: pd.DataFrame, valid_m: pd.DataFrame, tid: int) -> Optional[float]:
    """计算 11v11 非点球 On-Off NPxG 净差（每90分钟），双侧均要求 ≥180分钟"""
    p_rows = df_p_all[(df_p_all["player_id"] == pid) & (df_p_all["minutes_played"] > 0)]
    p_intervals = {int(r["match_id"]): (int(r["sub_on_min"]), int(r["sub_off_min"])) for _, r in p_rows.iterrows()}

    on_mins, off_mins = 0, 0
    on_diff, off_diff = 0.0, 0.0

    for _, m in valid_m.iterrows():
        mid = int(m["match_id"])
        tot = int(m["total_mins"])
        m_shots = s11[s11["match_id"] == mid]
        if mid in p_intervals:
            s_on, s_off = p_intervals[mid]
            p_m = max(s_off - s_on, 0)
            on_mins += p_m
            off_mins += max(tot - p_m, 0)
            in_mask = (m_shots["minute"] >= s_on) & (m_shots["minute"] <= s_off)
            on_s, off_s = m_shots[in_mask], m_shots[~in_mask]
            on_diff += float(on_s[on_s["team_id"] == tid]["xg"].sum() - on_s[on_s["team_id"] != tid]["xg"].sum())
            off_diff += float(off_s[off_s["team_id"] == tid]["xg"].sum() - off_s[off_s["team_id"] != tid]["xg"].sum())
        else:
            off_mins += tot
            off_diff += float(m_shots[m_shots["team_id"] == tid]["xg"].sum() - m_shots[m_shots["team_id"] != tid]["xg"].sum())

    if on_mins < 180 or off_mins < 180:
        return None
    return round((on_diff / (on_mins / 90.0)) - (off_diff / (off_mins / 90.0)), 2)


def run_engine1(conn, cfg: Dict[str, Any]) -> Dict[str, Any]:
    tid = cfg["fotmob_team_id"]
    k = cfg["bayesian_k"]
    p_for, p_ag = cfg["league_prior_npxg"], cfg["league_prior_npxga"]

    df_m = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc ASC", [tid]).df()
    df_s = conn.execute("SELECT * FROM fact_shot_events WHERE match_id IN (SELECT match_id FROM fact_matches_all_comps WHERE team_id = ?)", [tid]).df()
    df_p = conn.execute("SELECT * FROM fact_player_match WHERE team_id = ?", [tid]).df()
    df_opp = conn.execute("SELECT * FROM dim_opponent_baselines").df()
    df_inj = conn.execute("SELECT * FROM fact_injuries_meta").df()

    if df_m.empty:
        return {"error": "暂无完赛数据，请先执行 sync。"}

    valid_m = df_m[df_m["imputed_flag"] == 0].copy()
    n = len(valid_m)

    # 1. 对手实力基准修正（匹配不到的欧战对手自动回退先验）
    opp_map = {
        int(r["team_id"]): (float(r["smoothed_xg_for_pm"]), float(r["smoothed_xg_against_pm"]))
        for _, r in df_opp.iterrows()
    } if not df_opp.empty else {}

    if n > 0:
        valid_m["opp_base_xga"] = valid_m["opponent_id"].apply(lambda x: opp_map.get(int(x), (p_for, p_ag))[1])
        valid_m["opp_base_xgf"] = valid_m["opponent_id"].apply(lambda x: opp_map.get(int(x), (p_for, p_ag))[0])
        opp_adj_att_excess = float((valid_m["npxg_for"] - valid_m["opp_base_xga"]).mean())
        opp_adj_def_excess = float((valid_m["opp_base_xgf"] - valid_m["npxg_against"]).mean())
    else:
        opp_adj_att_excess, opp_adj_def_excess = 0.0, 0.0

    # 2. 事件级 11v11 比分状态加权 + 动态量纲五通道切片
    channels: Dict[str, Any] = {}
    w_npxg_for, w_npxg_ag = 0.0, 0.0
    s11 = pd.DataFrame()
    if not df_s.empty:
        pitch_w = 100.0 if df_s["y"].max() > 70.0 else 68.0
        s11 = df_s[(df_s["is_11v11"]) & (~df_s["is_penalty"])].copy()
        s11["w"] = s11["goal_diff_at_shot"].apply(_gs_weight)
        s11["channel"] = s11["y"].apply(lambda v: _slice_channel(float(v), pitch_w))
        fs, ags = s11[s11["team_id"] == tid], s11[s11["team_id"] != tid]
        w_npxg_for = float((fs["xg"] * fs["w"]).sum())
        w_npxg_ag = float((ags["xg"] * ags["w"]).sum())
        for ch in ["Left_Wing", "Left_HalfSpace", "Center", "Right_HalfSpace", "Right_Wing"]:
            channels[ch] = {
                "npxg_for": round(float(fs[fs["channel"] == ch]["xg"].sum()), 2),
                "npxg_against": round(float(ags[ags["channel"] == ch]["xg"].sum()), 2),
                "shots_for": int(len(fs[fs["channel"] == ch])),
                "shots_against": int(len(ags[ags["channel"] == ch])),
            }

    smoothed_npxg = (n * valid_m["npxg_for"].mean() + k * p_for) / (n + k) if n > 0 else p_for
    smoothed_npxga = (n * valid_m["npxg_against"].mean() + k * p_ag) / (n + k) if n > 0 else p_ag

    team_summary = {
        "matches_total": int(len(df_m)),
        "matches_with_xg": int(n),
        "imputed_cup_matches": int((df_m["imputed_flag"] == 1).sum()),
        "bayesian_smoothed_npxg_pm": round(float(smoothed_npxg), 2),
        "bayesian_smoothed_npxga_pm": round(float(smoothed_npxga), 2),
        "opp_adjusted_attack_excess_pm": round(opp_adj_att_excess, 2),
        "opp_adjusted_defense_excess_pm": round(opp_adj_def_excess, 2),
        "open_play_xg_diff_total": round(float((valid_m["open_play_xg_for"] - valid_m["open_play_xg_against"]).sum()), 2) if n else 0.0,
        "set_play_xg_diff_total": round(float((valid_m["set_play_xg_for"] - valid_m["set_play_xg_against"]).sum()), 2) if n else 0.0,
        "finishing_xgot_minus_xg": round(float((valid_m["xgot_for"] - valid_m["xg_for"]).sum()), 2) if n else 0.0,
        "gk_goals_prevented_total": round(float((valid_m["xgot_against"] - valid_m["goals_against"]).sum()), 2) if n else 0.0,
        "gs_weighted_11v11_npxg_diff": round(w_npxg_for - w_npxg_ag, 2),
        "avg_half_pitch_tilt": round(float((valid_m["opp_half_passes_for"] / (valid_m["opp_half_passes_for"] + valid_m["opp_half_passes_against"]).clip(lower=1)).mean()), 3) if n else 0.5,
        "avg_proxy_ppda": round(float((valid_m["own_half_passes_against"] / valid_m["def_actions_for"].clip(lower=1)).mean()), 2) if n else 0.0,
        "five_channels": channels,
    }

    # 3. 球员 9 维画像（真正应用比分状态权重 gs_weight + 滑动窗口 + 大名单出勤率 + On-Off）
    df_p = df_p.merge(df_m[["match_id", "kickoff_utc", "close_game_mins", "total_mins"]], on="match_id", how="left")
    df_p["gs_weight"] = (df_p["close_game_mins"] / df_p["total_mins"].clip(lower=1)).clip(lower=0.3)

    inj_map = {
        r["player_name_norm"]: {"injury": r["current_injury"], "is_muscle": bool(r["muscle_injury_flag"])}
        for _, r in df_inj.iterrows()
    } if not df_inj.empty else {}

    total_team_games = max(len(df_m), 1)
    min_thresh = cfg["min_player_minutes"]
    win_mins = cfg["sliding_window_minutes"]

    core_players, small_sample = [], []
    for pid, grp_all in df_p.groupby("player_id"):
        squad_games = int(grp_all["in_matchday_squad"].sum())
        availability_pct = round(100.0 * squad_games / total_team_games, 1)

        grp = grp_all[grp_all["minutes_played"] > 0].sort_values("kickoff_utc", ascending=False)
        if grp.empty:
            continue

        cum = grp["minutes_played"].cumsum()
        sub = grp[cum - grp["minutes_played"] < win_mins].copy()
        tot_mins = int(sub["minutes_played"].sum())
        w_p90 = max(float((sub["minutes_played"] * sub["gs_weight"]).sum()) / 90.0, 1e-6)
        raw_p90 = max(tot_mins / 90.0, 1e-6)

        def w_rate(col: str) -> float:
            return round(float((sub[col] * sub["gs_weight"]).sum() / w_p90), 2)

        # 滚动近15场（>=45分钟）波动率 SD/CV
        r_elig = grp[grp["minutes_played"] >= 45].head(15)["rating"]
        r_elig = r_elig[r_elig > 0]
        r_mean = round(float(r_elig.mean()), 2) if len(r_elig) > 0 else 0.0
        r_sd = round(float(r_elig.std(ddof=0)), 3) if len(r_elig) >= 3 else None
        r_cv = round(r_sd / r_mean, 4) if (r_sd is not None and r_mean > 0) else None

        has_track = sub["distance_km"].sum() > 0
        pname = str(sub.iloc[0]["player_name"])
        pnorm = "".join(c for c in pname.lower() if c.isalpha())
        inj_info = inj_map.get(pnorm, {"injury": "None", "is_muscle": False})

        on_off = _compute_on_off(int(pid), df_p, s11, valid_m, tid) if (not s11.empty and n > 0) else None

        rec = {
            "player_name": pname,
            "line": str(sub.iloc[0]["position_line"]),
            "window_mins": tot_mins,
            "availability_squad_pct": availability_pct,
            "rating_avg_15m": r_mean,
            "consistency_cv": r_cv,
            "on_off_npxg_diff_p90": on_off,
            "finishing_xgot_minus_xg": round(float((sub["xgot"] - sub["xg"]).sum()), 2),
            "gs_weighted_xg_p90": w_rate("xg"),
            "gs_weighted_xa_p90": w_rate("xa"),
            "chances_created_p90": w_rate("chances_created"),
            "pass_acc_pct": round(float(100.0 * sub["passes_accurate"].sum() / max(sub["passes_total"].sum(), 1)), 1),
            "progression_passes_p90": round(float(((sub["passes_final3rd"] + sub["line_breaking_passes"]) * sub["gs_weight"]).sum() / w_p90), 2),
            "dribbles_succ_p90": w_rate("dribbles_succ"),
            "possession_lost_p90": w_rate("possession_lost"),
            "dribbled_past_p90": w_rate("dribbled_past"),
            "def_actions_p90": round(float(((sub["tackles_won"] + sub["interceptions"] + sub["blocks"]) * sub["gs_weight"]).sum() / w_p90), 2),
            "aerials_won_p90": w_rate("aerials_won"),
            "fouls_drawn_p90": w_rate("fouls_drawn"),
            "errors_led_shot": int(sub["errors_led_shot"].sum()),
            "gk_goals_prevented": round(float(sub["goals_prevented"].sum()), 2),
            "physical_mode": "tracking" if has_track else "event_proxy",
            "distance_km_p90": round(float(sub["distance_km"].sum() / raw_p90), 2) if has_track else None,
            "high_intensity_events_p90": round(float((sub["tackles_won"] + sub["interceptions"] + sub["dribbles_succ"] + sub["fouls_drawn"]).sum() / raw_p90), 2),
            "cards_p90": round(float((sub["yellow_cards"] + 2 * sub["red_cards"]).sum() / raw_p90), 2),
            "current_tm_injury": inj_info["injury"],
            "is_muscle_injury": inj_info["is_muscle"],
        }
        (core_players if tot_mins >= min_thresh else small_sample).append(rec)

    core_players.sort(key=lambda x: (x["line"], -x["rating_avg_15m"]))
    return {
        "team_engine1": team_summary,
        "core_players_by_9dims": core_players,
        "small_sample_watch": small_sample,
    }
