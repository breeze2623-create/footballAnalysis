from datetime import datetime, timedelta, timezone
import math
from typing import Any, Dict, Optional
import pandas as pd


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def run_engine2(conn, cfg: Dict[str, Any], ref_utc: Optional[datetime] = None) -> Dict[str, Any]:
    tid = cfg["fotmob_team_id"]
    now_utc = (ref_utc or datetime.now(timezone.utc)).replace(tzinfo=None)

    df_m = conn.execute("SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc DESC", [tid]).df()
    df_up = conn.execute("SELECT * FROM meta_upcoming_fixture WHERE team_id = ?", [tid]).df()
    if df_m.empty:
        return {"error": "暂无完赛记录"}

    latest = df_m.iloc[0]
    last_ko = latest["kickoff_utc"].to_pydatetime()

    # 下轮比赛与相对休息时间差（Rest Differential）
    next_info: Dict[str, Any] = {}
    target_ref = now_utc
    rest_diff_hours = None
    if not df_up.empty:
        u = df_up.iloc[0]
        raw_next_ko = u["next_kickoff_utc"]
        next_ko = raw_next_ko.to_pydatetime() if pd.notna(raw_next_ko) else None
        if next_ko and next_ko > last_ko:
            target_ref = next_ko
            rest_hours = round((next_ko - last_ko).total_seconds() / 3600.0, 1)
            raw_opp_last = u["opp_last_kickoff_utc"]
            opp_last = raw_opp_last.to_pydatetime() if pd.notna(raw_opp_last) else None
            if opp_last:
                opp_rest = (next_ko - opp_last).total_seconds() / 3600.0
                rest_diff_hours = round(rest_hours - opp_rest, 1)
            next_info = {
                "next_opponent": u["next_opponent_name"],
                "next_competition": u["next_competition"],
                "next_kickoff_utc": next_ko.isoformat(),
                "next_is_home": bool(u["next_is_home"]),
                "rest_hours_before_next_match": rest_hours,
                "under_72h_red_zone": rest_hours < 72.0,
                "rest_diff_vs_opponent_hours": rest_diff_hours,
            }

    if not next_info:
        rest_hours = round((now_utc - last_ko).total_seconds() / 3600.0, 1)
        next_info = {
            "next_opponent": "Unknown",
            "rest_hours_since_last_match": rest_hours,
            "under_72h_red_zone": rest_hours < 72.0,
            "rest_diff_vs_opponent_hours": None,
        }

    # 过去 7 天客场往返飞行距离
    home_lat, home_lon = cfg["home_stadium"]["lat"], cfg["home_stadium"]["lon"]
    coords = cfg.get("stadium_coords", {})
    m7 = df_m[df_m["kickoff_utc"] >= (target_ref - timedelta(days=7))]
    travel_km = 0.0
    for _, row in m7.iterrows():
        if not row["is_home"]:
            olat, olon = coords.get(row["opponent_name"], [home_lat, home_lon])
            travel_km += 2.0 * _haversine_km(home_lat, home_lon, olat, olon)

    # 上一场物理消耗强度（精确修正：对手对我们的逼抢 = own_half_passes_for / def_actions_against）
    valid_hist = df_m[df_m["imputed_flag"] == 0].head(10)
    if latest["imputed_flag"] == 0:
        prev_opp_ppda = float(latest["own_half_passes_for"] / max(latest["def_actions_against"], 1))
        prev_density = int(latest["total_duels_density"])
        drain_imputed = False
    else:
        prev_opp_ppda = float((valid_hist["own_half_passes_for"] / valid_hist["def_actions_against"].clip(lower=1)).median()) if not valid_hist.empty else 10.0
        prev_density = int(valid_hist["total_duels_density"].median()) if not valid_hist.empty else 140
        drain_imputed = True

    # 过去 14 天全赛事个人累计分钟榜
    cut_14d = target_ref - timedelta(days=14)
    df_p14 = conn.execute("""
        SELECT p.player_name, p.position_line, SUM(p.minutes_played) AS mins_14d, COUNT(*) AS games_14d
        FROM fact_player_match p
        JOIN fact_matches_all_comps m ON p.match_id = m.match_id
        WHERE p.team_id = ? AND p.minutes_played > 0 AND m.kickoff_utc >= ?
        GROUP BY p.player_name, p.position_line
        ORDER BY mins_14d DESC
    """, [tid, cut_14d]).df()

    workload = []
    for _, r in df_p14.iterrows():
        m14 = int(r["mins_14d"])
        light = "RED_HIGH_RISK" if m14 >= 315 else ("AMBER_WATCH" if m14 >= 225 else "GREEN_OK")
        workload.append({
            "player_name": r["player_name"], "line": r["position_line"],
            "mins_14d": m14, "games_14d": int(r["games_14d"]), "load_light": light,
        })

    return {
        "as_of_utc": now_utc.isoformat(),
        "last_match": {
            "opponent": latest["opponent_name"],
            "competition": latest["competition"],
            "kickoff_utc": last_ko.isoformat(),
        },
        "upcoming_schedule": next_info,
        "travel_km_last_7d": round(travel_km, 1),
        "prev_match_drain": {
            "prev_opp_proxy_ppda": round(prev_opp_ppda, 2),
            "prev_duel_event_density": prev_density,
            "extra_time_120m": bool(latest["is_extra_time"]),
            "played_down_a_man_mins": int(latest["red_card_mins_for"]),
            "low_possession_exhaustion": bool(latest["possession_pct"] < 38.0),
            "imputed_from_10m_median": drain_imputed,
        },
        "player_14d_workload_board": workload,
    }
