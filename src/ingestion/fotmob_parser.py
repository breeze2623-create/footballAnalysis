from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple

from src.storage.repositories import StorageFacade


def _to_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, dict):
        val = val.get("value")
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"-?\d+(\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else default


def _to_int(val: Any, default: int = 0) -> int:
    return int(round(_to_float(val, float(default))))


def _parse_ratio(val: Any) -> Tuple[int, int]:
    """解析类似 '28/34 (82%)' 或 FotMob 2026 {'value': 70, 'total': 79} 的字段 -> (acc, total)"""
    if val is None:
        return 0, 0
    if isinstance(val, dict):
        v = _to_int(val.get("value"), 0)
        tot = val.get("total")
        return v, (_to_int(tot, v) if tot is not None else v)
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(val))
    if m:
        return int(m.group(1)), int(m.group(2))
    v = _to_int(val, 0)
    return v, v


def _parse_utc(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(timezone.utc).replace(tzinfo=None)
    except Exception:
        return None


def extract_fixtures(team_raw: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    fixtures = (
        team_raw.get("fixtures", {}).get("allFixtures", {}).get("fixtures")
        or team_raw.get("fixtures", {}).get("fixtures")
        or []
    )
    finished = [f for f in fixtures if f.get("status", {}).get("finished")]
    upcoming = [f for f in fixtures if not f.get("status", {}).get("finished") and not f.get("status", {}).get("cancelled")]
    return finished, (upcoming[0] if upcoming else None)


def parse_and_store_league_baselines(conn, league_raw: Optional[Dict[str, Any]], cfg: Dict[str, Any]) -> int:
    """解析联赛各队赛季 xG/xGA 基准并应用贝叶斯平滑存入 dim_opponent_baselines"""
    if not league_raw:
        return 0
    k = cfg["bayesian_k"]
    p_for, p_ag = cfg["league_prior_npxg"], cfg["league_prior_npxga"]
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    tables = league_raw.get("table", [])
    rows_found: List[Dict[str, Any]] = []
    if isinstance(tables, list) and tables:
        t0 = tables[0].get("data", {})
        t_dict = t0.get("table", {}) if isinstance(t0, dict) else {}
        rows_found = t_dict.get("xg") or t_dict.get("all") or []

    batch: List[Dict[str, Any]] = []
    for r in rows_found:
        tid = _to_int(r.get("id"), 0)
        if tid <= 0:
            continue
        played = max(_to_int(r.get("played"), 0), 0)
        xg_f = _to_float(r.get("xg"), -1.0)
        xg_a = _to_float(r.get("xgConceded"), -1.0)
        if xg_f < 0 or xg_a < 0:
            sc = str(r.get("scoresStr", "0-0")).split("-")
            xg_f = _to_float(sc[0], played * p_for) if len(sc) == 2 else played * p_for
            xg_a = _to_float(sc[1], played * p_ag) if len(sc) == 2 else played * p_ag
        sm_for = (xg_f + k * p_for) / (played + k)
        sm_ag = (xg_a + k * p_ag) / (played + k)
        batch.append({
            "team_id": tid,
            "team_name": str(r.get("name") or r.get("shortName") or ""),
            "league_id": cfg["fotmob_league_id"],
            "matches_played": played,
            "season_xg_for": round(xg_f, 2),
            "season_xg_against": round(xg_a, 2),
            "smoothed_xg_for_pm": round(sm_for, 3),
            "smoothed_xg_against_pm": round(sm_ag, 3),
            "updated_utc": now_utc,
        })
    return StorageFacade(conn).baselines.upsert_baselines(batch)


def _flatten_team_stats(match_json: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    out: Dict[str, Tuple[Any, Any]] = {}
    stats_obj = (match_json.get("content") or {}).get("stats") or {}
    periods = (stats_obj.get("Periods") if isinstance(stats_obj, dict) else None) or {}
    all_period = (periods.get("All") if isinstance(periods, dict) else None) or {}
    for group in (all_period.get("stats") or []):
        for item in (group.get("stats") or []):
            vals = item.get("stats")
            if isinstance(vals, list) and len(vals) == 2 and not (vals[0] is None and vals[1] is None):
                for k in (item.get("key"), item.get("title")):
                    if k:
                        out[str(k).strip().lower()] = (vals[0], vals[1])
    return out


def _pick(smap: Dict[str, Tuple[Any, Any]], keys: List[str], idx: int) -> Any:
    for k in keys:
        if k.lower() in smap:
            return smap[k.lower()][idx]
    return None


def extract_league_teams(league_raw: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """从联赛表 JSON 提取全部参赛球队的 (team_id, name, slug) 列表，供全赛事语料同步使用。"""
    if not league_raw:
        return []
    tables = league_raw.get("table", [])
    rows_found: List[Dict[str, Any]] = []
    if isinstance(tables, list) and tables:
        t0 = tables[0].get("data", {})
        t_dict = t0.get("table", {}) if isinstance(t0, dict) else {}
        rows_found = t_dict.get("all") or t_dict.get("xg") or []
    out: List[Dict[str, Any]] = []
    seen = set()
    for r in rows_found:
        tid = _to_int(r.get("id"), 0)
        if tid > 0 and tid not in seen:
            seen.add(tid)
            out.append({
                "team_id": tid,
                "name": str(r.get("name") or r.get("shortName") or f"team_{tid}"),
                "slug": re.sub(r"[^a-z0-9]+", "-", str(r.get("shortName") or r.get("name") or "team").lower()).strip("-") or "team",
            })
    return out


def _extract_squad_and_subs(match_json: Dict[str, Any], target_team_id: int, is_home: bool, total_mins: int):
    """提取真实大名单（含年龄、阵型坐标、未出场替补、不可用名单）与精确 sub_on/sub_off/伤退标记"""
    lineup = match_json.get("content", {}).get("lineup", {}) or {}
    team_side = lineup.get("homeTeam" if is_home else "awayTeam") or {}
    formation = str(team_side.get("formation") or "")
    starters_map: Dict[int, Dict[str, Any]] = {}
    subs_map: Dict[int, Dict[str, Any]] = {}
    unavailable_list: List[Dict[str, Any]] = []

    for p in team_side.get("starters", []) or []:
        pid = _to_int(p.get("id"), 0)
        if pid > 0:
            hl = p.get("horizontalLayout") or {}
            starters_map[pid] = {
                "name": str(p.get("name", "")),
                "pos_id": _to_int(p.get("positionId"), 0),
                "usual_pos": p.get("usualPlayingPositionId"),
                "age": _to_int(p.get("age"), 0),
                "pos_x": _to_float(hl.get("x"), 0.0),
                "pos_y": _to_float(hl.get("y"), 0.0),
            }
    for p in team_side.get("subs", []) or []:
        pid = _to_int(p.get("id"), 0)
        if pid > 0:
            subs_map[pid] = {
                "name": str(p.get("name", "")),
                "pos_id": _to_int(p.get("positionId"), 0),
                "usual_pos": p.get("usualPlayingPositionId"),
                "age": _to_int(p.get("age"), 0),
                "pos_x": 0.0,
                "pos_y": 0.0,
            }
    for u in team_side.get("unavailable", []) or []:
        uid = _to_int(u.get("id"), 0)
        if uid > 0:
            uinfo = u.get("unavailability") or {}
            unavailable_list.append({
                "player_id": uid,
                "player_name": str(u.get("name", "")),
                "age": _to_int(u.get("age"), 0),
                "unavail_type": str(uinfo.get("type") or "unknown").lower(),
                "injury_id": _to_int(uinfo.get("injuryId"), 0),
                "expected_return": str(uinfo.get("expectedReturn") or ""),
            })

    sub_on: Dict[int, int] = {pid: 0 for pid in starters_map}
    sub_off: Dict[int, int] = {pid: total_mins for pid in starters_map}
    sub_replaced_out: Dict[int, int] = {}
    injured_out_pids: set = set()

    events = match_json.get("content", {}).get("matchFacts", {}).get("events", {}).get("events", []) or []
    for ev in events:
        if str(ev.get("type", "")).lower() == "substitution" and bool(ev.get("isHome")) == is_home:
            t_min = min(max(_to_int(ev.get("time"), 0), 1), total_mins)
            swap = ev.get("swap", [])
            if isinstance(swap, list) and len(swap) >= 2:
                p_in = _to_int(swap[0].get("id"), 0)
                p_out = _to_int(swap[1].get("id"), 0)
                if p_in > 0:
                    sub_on[p_in] = t_min
                    sub_off[p_in] = total_mins
                    if p_out > 0:
                        sub_replaced_out[p_in] = p_out
                if p_out > 0:
                    sub_off[p_out] = t_min
                    if bool(ev.get("injuredPlayerOut")):
                        injured_out_pids.add(p_out)
    return (
        starters_map,
        subs_map,
        sub_on,
        sub_off,
        formation,
        unavailable_list,
        sub_replaced_out,
        injured_out_pids,
    )


def _map_pos_line(is_gk: bool, pos_id: int, usual_pos: Optional[int] = None) -> str:
    if is_gk or pos_id == 11 or usual_pos == 0:
        return "GK"
    if usual_pos in (1, 2, 3):
        return {1: "DEF", 2: "MID", 3: "FWD"}[int(usual_pos)]
    if pos_id in (32, 33, 34, 35, 36, 37, 38, 51, 59):
        return "DEF"
    if pos_id >= 80:
        return "FWD"
    return "MID"


def _map_tactical_role(
    is_gk: bool,
    pos_id: int,
    usual_pos: Optional[int],
    pos_x: float,
    pos_y: float,
    formation: str,
    position_line: str,
) -> str:
    """
    基于阵型与 horizontalLayout(x, y) 动态划分 6 档生理代谢角色：
    GK / CB / WB_FB / CM_DM / AM_W / ST
    """
    if is_gk or pos_id == 11 or position_line == "GK":
        return "GK"

    back_count = 4
    if formation:
        m = re.match(r"^(\d)", formation.strip())
        if m:
            back_count = int(m.group(1))

    if pos_x > 0.0:
        if pos_x < 0.38:
            if back_count == 3:
                return "CB"
            if back_count >= 5:
                return "WB_FB" if (pos_y <= 0.18 or pos_y >= 0.82) else "CB"
            return "WB_FB" if (pos_y <= 0.22 or pos_y >= 0.78) else "CB"
        if pos_x < 0.60:
            if pos_y <= 0.22 or pos_y >= 0.78:
                return "WB_FB" if back_count == 3 else "AM_W"
            return "CM_DM"
        if pos_x < 0.80:
            return "AM_W"
        return "ST"

    if pos_id in (32, 38, 51, 59, 62, 68):
        return "WB_FB"
    if pos_id in (33, 34, 35, 36, 37):
        return "CB"
    if 63 <= pos_id <= 79:
        return "CM_DM"
    if 80 <= pos_id <= 99:
        return "AM_W"
    if pos_id >= 100:
        return "ST"

    return {"DEF": "CB", "MID": "CM_DM", "FWD": "ST"}.get(position_line, "CM_DM")


def parse_and_store_match(
    conn,
    match_json: Dict[str, Any],
    target_team_id: int,
    write_primary_table: bool = True,
    write_shots: bool = True,
) -> bool:
    """Pure offline FotMob match JSON parser -> DuckDB storage via StorageFacade (zero Playwright dependency)."""
    gen = match_json.get("general") or {}
    hdr = match_json.get("header") or {}
    if not gen or not hdr:
        return False
    mid = int(gen["matchId"])
    home_id = int(gen["homeTeam"]["id"])
    away_id = int(gen["awayTeam"]["id"])
    if target_team_id not in (home_id, away_id):
        return False
    is_home = (home_id == target_team_id)
    idx_for, idx_ag = (0, 1) if is_home else (1, 0)
    opp_id = away_id if is_home else home_id
    opp_name = str(gen["awayTeam"]["name"] if is_home else gen["homeTeam"]["name"])

    kickoff_dt = _parse_utc(gen.get("matchTimeUTCDate") or hdr.get("status", {}).get("utcTime"))
    if not kickoff_dt:
        return False

    store = StorageFacade(conn)

    teams_hdr = hdr.get("teams", [{}, {}])
    goals_for = _to_int(teams_hdr[idx_for].get("score"), 0)
    goals_ag = _to_int(teams_hdr[idx_ag].get("score"), 0)
    reason = str(hdr.get("status", {}).get("reason", {}).get("short", "")).upper()
    is_et = ("AET" in reason) or ("PEN" in reason)
    total_mins = 120 if is_et else 90

    content_obj = match_json.get("content") or {}
    events = ((content_obj.get("matchFacts") or {}).get("events") or {}).get("events") or []
    red_for, red_ag = 0, 0
    goal_timeline: List[Tuple[int, int]] = []
    red_times: List[int] = []
    for ev in events:
        etype = str(ev.get("type", "")).lower()
        t_min = _to_int(ev.get("time"), 0)
        ev_for = (bool(ev.get("isHome")) == is_home)
        if "goal" in etype and "missed" not in etype:
            goal_timeline.append((t_min, 1 if ev_for else -1))
        elif "red" in etype or (etype == "card" and "red" in str(ev.get("card", "")).lower()):
            rem = max(total_mins - t_min, 0)
            if ev_for:
                red_for += rem
            else:
                red_ag += rem
            red_times.append(t_min)

    goal_timeline.sort(key=lambda x: x[0])
    close_mins = sum(1 for m in range(1, total_mins + 1) if abs(sum(d for t, d in goal_timeline if t < m)) <= 1)

    smap = _flatten_team_stats(match_json)
    has_xg = _pick(smap, ["expected_goals", "expected goals (xg)"], idx_for) is not None
    imputed_flag = 0 if has_xg else 1

    xg_for = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_for))
    xg_ag = _to_float(_pick(smap, ["expected_goals", "expected goals (xg)"], idx_ag))
    npxg_for = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_for), xg_for)
    npxg_ag = _to_float(_pick(smap, ["expected_goals_non_penalty", "xg non-penalty"], idx_ag), xg_ag)
    op_for = _to_float(_pick(smap, ["expected_goals_open_play", "xg open play"], idx_for), npxg_for)
    op_ag = _to_float(_pick(smap, ["expected_goals_open_play", "xg open play"], idx_ag), npxg_ag)
    sp_for = _to_float(_pick(smap, ["expected_goals_set_play", "xg set play"], idx_for), 0.0)
    sp_ag = _to_float(_pick(smap, ["expected_goals_set_play", "xg set play"], idx_ag), 0.0)
    xgot_for = _to_float(_pick(smap, ["expected_goals_on_target", "xg on target (xgot)"], idx_for))
    xgot_ag = _to_float(_pick(smap, ["expected_goals_on_target", "xg on target (xgot)"], idx_ag))

    poss_for = _to_float(_pick(smap, ["ballposs", "ball possession"], idx_for), 50.0)
    own_h_for = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_for))
    opp_h_for = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_for))
    own_h_ag = _to_int(_pick(smap, ["own_half_passes", "own half"], idx_ag))
    opp_h_ag = _to_int(_pick(smap, ["opposition_half_passes", "opposition half"], idx_ag))
    box_for = _to_int(_pick(smap, ["touches_opp_box", "touches in opposition box"], idx_for))
    box_ag = _to_int(_pick(smap, ["touches_opp_box", "touches in opposition box"], idx_ag))
    pw3_for = _to_int(_pick(smap, ["possession_won_final_3rd", "possession won in final third"], idx_for))

    def_for = (
        _to_int(_pick(smap, ["tackles", "tackles succeeded", "tackles won"], idx_for))
        + _to_int(_pick(smap, ["interceptions"], idx_for))
        + _to_int(_pick(smap, ["fouls", "fouls committed"], idx_for))
    )
    def_ag = (
        _to_int(_pick(smap, ["tackles", "tackles succeeded", "tackles won"], idx_ag))
        + _to_int(_pick(smap, ["interceptions"], idx_ag))
        + _to_int(_pick(smap, ["fouls", "fouls committed"], idx_ag))
    )
    density = (
        _to_int(_pick(smap, ["duel_won", "duels won"], idx_for))
        + _to_int(_pick(smap, ["duel_won", "duels won"], idx_ag))
        + def_for + def_ag
    )

    if write_primary_table:
        store.matches.upsert_match({
            "match_id": mid, "team_id": target_team_id, "opponent_id": opp_id, "opponent_name": opp_name,
            "competition": str(gen.get("leagueName", "")), "kickoff_utc": kickoff_dt, "is_home": is_home,
            "goals_for": goals_for, "goals_against": goals_ag,
            "xg_for": xg_for, "xg_against": xg_ag, "npxg_for": npxg_for, "npxg_against": npxg_ag,
            "open_play_xg_for": op_for, "open_play_xg_against": op_ag,
            "set_play_xg_for": sp_for, "set_play_xg_against": sp_ag,
            "xgot_for": xgot_for, "xgot_against": xgot_ag, "possession_pct": poss_for,
            "own_half_passes_for": own_h_for, "opp_half_passes_for": opp_h_for,
            "own_half_passes_against": own_h_ag, "opp_half_passes_against": opp_h_ag,
            "box_touches_for": box_for, "box_touches_against": box_ag,
            "poss_won_final3rd_for": pw3_for, "def_actions_for": def_for, "def_actions_against": def_ag,
            "total_duels_density": density, "is_extra_time": is_et,
            "red_card_mins_for": red_for, "red_card_mins_against": red_ag,
            "close_game_mins": close_mins, "total_mins": total_mins, "imputed_flag": imputed_flag,
        })

    store.matches.upsert_team_context({
        "match_id": mid, "team_id": target_team_id, "opponent_id": opp_id, "opponent_name": opp_name,
        "competition": str(gen.get("leagueName", "")), "kickoff_utc": kickoff_dt, "is_home": is_home,
        "goals_for": goals_for, "goals_against": goals_ag,
        "xg_for": xg_for, "xg_against": xg_ag, "npxg_for": npxg_for, "npxg_against": npxg_ag,
        "possession_pct": poss_for,
        "own_half_passes_for": own_h_for, "opp_half_passes_for": opp_h_for,
        "own_half_passes_against": own_h_ag, "opp_half_passes_against": opp_h_ag,
        "def_actions_for": def_for, "def_actions_against": def_ag,
        "total_duels_density": density, "is_extra_time": is_et,
        "red_card_mins_for": red_for, "red_card_mins_against": red_ag,
        "close_game_mins": close_mins, "total_mins": total_mins, "imputed_flag": imputed_flag,
    })

    weather = content_obj.get("weather") or {}
    if isinstance(weather, dict) and weather.get("temperature") is not None:
        store.matches.upsert_weather({
            "match_id": mid,
            "temperature": _to_float(weather.get("temperature"), 15.0),
            "relative_humidity": _to_float(weather.get("relativeHumidity"), 60.0),
            "precipitation": _to_float(weather.get("precipitation"), 0.0),
            "wind_speed": _to_float(weather.get("windSpeed"), 0.0),
            "description": str(weather.get("description") or ""),
        })

    if write_shots:
        first_red = min(red_times) if red_times else 999
        shots = (content_obj.get("shotmap") or {}).get("shots") or []
        shot_rows: List[Dict[str, Any]] = []
        for idx, sh in enumerate(shots):
            s_min = _to_int(sh.get("min"), 0)
            diff_now = sum(d for t, d in goal_timeline if t < s_min)
            sit = str(sh.get("situation", ""))
            shot_rows.append({
                "shot_id": f"{mid}_{sh.get('id', idx)}", "match_id": mid,
                "team_id": _to_int(sh.get("teamId"), 0),
                "player_id": _to_int(sh.get("playerId"), 0),
                "player_name": str(sh.get("playerName", "")),
                "minute": s_min, "x": _to_float(sh.get("x")), "y": _to_float(sh.get("y")),
                "xg": _to_float(sh.get("expectedGoals")),
                "xgot": _to_float(sh.get("expectedGoalsOnTarget")),
                "is_goal": str(sh.get("eventType", "")).lower() == "goal",
                "is_penalty": "penalty" in sit.lower(),
                "situation": sit, "shot_type": str(sh.get("shotType", "")),
                "goal_diff_at_shot": diff_now, "is_11v11": s_min < first_red,
            })
        store.matches.upsert_shots(shot_rows)

    (
        starters_map,
        subs_map,
        sub_on_map,
        sub_off_map,
        formation,
        unavailable_list,
        sub_replaced_out,
        injured_out_pids,
    ) = _extract_squad_and_subs(match_json, target_team_id, is_home, total_mins)

    unavail_rows = [
        {
            "match_id": mid,
            "team_id": target_team_id,
            "player_id": u["player_id"],
            "player_name": u["player_name"],
            "age": u["age"],
            "unavail_type": u["unavail_type"],
            "injury_id": u["injury_id"],
            "expected_return": u["expected_return"],
        }
        for u in unavailable_list
    ]
    store.players.upsert_unavailable(unavail_rows)

    starter_roles: Dict[int, str] = {}
    for spid, sinfo in starters_map.items():
        s_is_gk = (sinfo["pos_id"] == 11) or (sinfo.get("usual_pos") == 0)
        s_line = _map_pos_line(s_is_gk, sinfo["pos_id"], usual_pos=sinfo.get("usual_pos"))
        starter_roles[spid] = _map_tactical_role(
            s_is_gk, sinfo["pos_id"], sinfo.get("usual_pos"), sinfo["pos_x"], sinfo["pos_y"], formation, s_line
        )

    card_yellow: Dict[int, int] = {}
    card_red: Dict[int, int] = {}
    for ev in events:
        if str(ev.get("type", "")).lower() == "card" and bool(ev.get("isHome")) == is_home:
            cpid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            if cpid > 0:
                ctype = str(ev.get("card", "")).lower()
                if "yellow" in ctype:
                    card_yellow[cpid] = card_yellow.get(cpid, 0) + 1
                if "red" in ctype:
                    card_red[cpid] = card_red.get(cpid, 0) + 1

    pstats = content_obj.get("playerStats") or {}
    stored_pids = set()
    player_rows: List[Dict[str, Any]] = []

    for pid_str, pdata in pstats.items():
        if _to_int(pdata.get("teamId"), 0) != target_team_id:
            continue
        pid = _to_int(pid_str)
        flat_p: Dict[str, Any] = {}
        for sec in pdata.get("stats", []) or []:
            for k, v in (sec.get("stats") or {}).items():
                stat_obj = v.get("stat") if isinstance(v, dict) and isinstance(v.get("stat"), dict) else v
                flat_p[k.strip().lower()] = stat_obj

        mins = _to_int(flat_p.get("minutes played"), 0)
        is_starter = pid in starters_map or bool(pdata.get("isStarter", False))
        s_on = sub_on_map.get(pid, 0 if is_starter else max(total_mins - mins, 0))
        s_off = sub_off_map.get(pid, min(s_on + mins, total_mins))
        if mins == 0 and (s_off > s_on):
            mins = s_off - s_on

        p_acc, p_tot = _parse_ratio(flat_p.get("accurate passes"))
        d_succ, d_att = _parse_ratio(flat_p.get("successful dribbles"))
        du_w, du_t = _parse_ratio(flat_p.get("ground duels won"))
        ae_w, ae_t = _parse_ratio(flat_p.get("aerial duels won"))
        lb_acc, _ = _parse_ratio(flat_p.get("accurate long balls"))
        cr_acc, _ = _parse_ratio(flat_p.get("accurate crosses"))

        meta_info = starters_map.get(pid) or subs_map.get(pid) or {}
        usual_pos = pdata.get("usualPosition")
        if usual_pos is None:
            usual_pos = meta_info.get("usual_pos")

        is_gk = bool(pdata.get("isGoalkeeper"))
        pos_id = _to_int(pdata.get("positionId"), 0) or int(meta_info.get("pos_id", 0))
        pos_line = _map_pos_line(is_gk, pos_id, usual_pos=usual_pos)
        pos_x = float(meta_info.get("pos_x", 0.0))
        pos_y = float(meta_info.get("pos_y", 0.0))
        age = int(meta_info.get("age", 0)) or _to_int(pdata.get("age"), 0)

        if pid in starter_roles:
            tactical_role = starter_roles[pid]
        elif (not is_gk) and pid in sub_replaced_out and sub_replaced_out[pid] in starter_roles:
            rep_role = starter_roles[sub_replaced_out[pid]]
            tactical_role = rep_role if rep_role != "GK" else _map_tactical_role(is_gk, pos_id, usual_pos, pos_x, pos_y, formation, pos_line)
        else:
            tactical_role = _map_tactical_role(is_gk, pos_id, usual_pos, pos_x, pos_y, formation, pos_line)

        xgot_val = flat_p.get("expected goals on target (xgot)")
        if xgot_val is None:
            xgot_val = flat_p.get("xg on target (xgot)")

        yc = _to_int(flat_p.get("yellow cards"), 0) or card_yellow.get(pid, 0)
        rc = _to_int(flat_p.get("red cards"), 0) or card_red.get(pid, 0)
        lb_passes = _to_int(flat_p.get("line breaking passes") or flat_p.get("line-breaking passes"))

        player_rows.append({
            "match_id": mid, "team_id": target_team_id, "player_id": pid,
            "player_name": str(pdata.get("name", "")),
            "position_line": pos_line,
            "in_matchday_squad": True, "is_starter": is_starter,
            "minutes_played": mins, "sub_on_min": s_on, "sub_off_min": s_off,
            "rating": _to_float(flat_p.get("fotmob rating"), 0.0),
            "goals": _to_int(flat_p.get("goals")), "assists": _to_int(flat_p.get("assists")),
            "xg": _to_float(flat_p.get("expected goals (xg)")),
            "xgot": _to_float(xgot_val),
            "xa": _to_float(flat_p.get("expected assists (xa)")),
            "shots_in_box": _to_int(flat_p.get("shots inside box")),
            "shots_out_box": _to_int(flat_p.get("shots outside box")),
            "big_chances_missed": _to_int(flat_p.get("big chances missed")),
            "chances_created": _to_int(flat_p.get("chances created")),
            "passes_accurate": p_acc, "passes_total": p_tot,
            "passes_final3rd": _to_int(flat_p.get("passes into final third")),
            "line_breaking_passes": lb_passes,
            "long_balls_acc": lb_acc, "crosses_acc": cr_acc,
            "dribbles_succ": d_succ, "dribbles_att": d_att,
            "fouls_drawn": _to_int(flat_p.get("was fouled")),
            "possession_lost": _to_int(flat_p.get("dispossessed")) + _to_int(flat_p.get("possession lost")),
            "tackles_won": _to_int(flat_p.get("tackles won") or flat_p.get("tackles")),
            "dribbled_past": _to_int(flat_p.get("dribbled past")),
            "interceptions": _to_int(flat_p.get("interceptions")),
            "blocks": _to_int(flat_p.get("blocks")),
            "duels_won": du_w + ae_w, "duels_total": du_t + ae_t,
            "aerials_won": ae_w, "aerials_total": ae_t,
            "errors_led_shot": (
                _to_int(flat_p.get("errors led to shot") or flat_p.get("error led to shot"))
                + _to_int(flat_p.get("errors led to goal") or flat_p.get("error led to goal"))
            ),
            "yellow_cards": yc,
            "red_cards": rc,
            "fouls_committed": _to_int(flat_p.get("fouls committed")),
            "saves": _to_int(flat_p.get("saves")),
            "goals_prevented": _to_float(flat_p.get("goals prevented")),
            "high_claims": _to_int(flat_p.get("high claim")),
            "sweeper_actions": _to_int(flat_p.get("acted as sweeper")),
            "distance_km": _to_float(flat_p.get("distance covered"), 0.0),
            "sprints": _to_int(flat_p.get("number of sprints"), 0),
            "age": age,
            "tactical_role": tactical_role,
            "formation": formation,
            "pos_x": pos_x,
            "pos_y": pos_y,
            "recoveries": _to_int(flat_p.get("recoveries")),
            "touches": _to_int(flat_p.get("touches")),
            "touches_opp_box": _to_int(flat_p.get("touches in opposition box")),
            "clearances": _to_int(flat_p.get("clearances")),
            "headed_clearances": _to_int(flat_p.get("headed clearance")),
            "defensive_actions_total": _to_int(flat_p.get("defensive actions")),
            "duels_lost": _to_int(flat_p.get("duels lost")),
            "diving_saves": _to_int(flat_p.get("diving save")),
            "xgot_faced": _to_float(flat_p.get("xgot faced")),
            "punches": _to_int(flat_p.get("punches")),
            "injured_sub_out": pid in injured_out_pids,
            "usual_pos_id": _to_int(usual_pos, -1) if usual_pos is not None else -1,
            "match_pos_id": int(pos_id) if int(pos_id) > 0 else -1,
        })
        stored_pids.add(pid)

    for pid, info in subs_map.items():
        if pid not in stored_pids:
            s_is_gk = (info["pos_id"] == 11) or (info.get("usual_pos") == 0)
            s_line = _map_pos_line(s_is_gk, info["pos_id"], usual_pos=info.get("usual_pos"))
            s_role = _map_tactical_role(s_is_gk, info["pos_id"], info.get("usual_pos"), 0.0, 0.0, formation, s_line)
            s_up = info.get("usual_pos")
            s_mp = int(info.get("pos_id", 0))
            player_rows.append({
                "match_id": mid, "team_id": target_team_id, "player_id": pid,
                "player_name": info["name"], "position_line": s_line,
                "in_matchday_squad": True, "is_starter": False,
                "minutes_played": 0, "sub_on_min": 0, "sub_off_min": 0,
                "rating": 0.0, "goals": 0, "assists": 0, "xg": 0.0, "xgot": 0.0, "xa": 0.0,
                "shots_in_box": 0, "shots_out_box": 0, "big_chances_missed": 0, "chances_created": 0,
                "passes_accurate": 0, "passes_total": 0, "passes_final3rd": 0, "line_breaking_passes": 0,
                "long_balls_acc": 0, "crosses_acc": 0, "dribbles_succ": 0, "dribbles_att": 0,
                "fouls_drawn": 0, "possession_lost": 0, "tackles_won": 0, "dribbled_past": 0,
                "interceptions": 0, "blocks": 0, "duels_won": 0, "duels_total": 0,
                "aerials_won": 0, "aerials_total": 0, "errors_led_shot": 0,
                "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0,
                "saves": 0, "goals_prevented": 0.0, "high_claims": 0, "sweeper_actions": 0,
                "distance_km": 0.0, "sprints": 0,
                "age": int(info.get("age", 0)),
                "tactical_role": s_role,
                "formation": formation,
                "pos_x": 0.0, "pos_y": 0.0,
                "recoveries": 0, "touches": 0, "touches_opp_box": 0, "clearances": 0,
                "headed_clearances": 0, "defensive_actions_total": 0, "duels_lost": 0,
                "diving_saves": 0, "xgot_faced": 0.0, "punches": 0, "injured_sub_out": False,
                "usual_pos_id": _to_int(s_up, -1) if s_up is not None else -1,
                "match_pos_id": s_mp if s_mp > 0 else -1,
            })

    store.players.upsert_player_matches(player_rows)

    # V3.2: Store tactical metadata (coach, formation, H1/H2 attackingZones) & substitutions for BOTH home & away
    meta_rows, sub_rows = _extract_match_tactical_meta_and_subs(match_json, mid, kickoff_dt, total_mins)
    if meta_rows:
        store.tactical.upsert_tactical_meta(meta_rows)
    if sub_rows:
        store.tactical.upsert_substitutions(sub_rows)

    return True


def _canonical_competition_id(obj: Optional[Dict[str, Any]]) -> int:
    """Normalize FotMob stage leagueId vs parentLeagueId (e.g. Europa League stage 943229 -> parent 73)."""
    if not isinstance(obj, dict):
        return 0
    pid = _to_int(obj.get("parentLeagueId"), 0)
    if pid > 0:
        return pid
    return _to_int(obj.get("leagueId") or obj.get("id"), 0)


def _extract_match_tactical_meta_and_subs(
    match_json: Dict[str, Any],
    mid: int,
    kickoff_dt: datetime,
    total_mins: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract both sides' tactical metadata (coach, formation, attackingZones total/H1/H2, starter avg age)
    and full substitution events (minute, score_diff_at_sub, roles, injured_out) from FotMob match JSON.
    """
    gen = match_json.get("general") or {}
    content = match_json.get("content") or {}
    lineup = content.get("lineup") or {}
    az = content.get("attackingZones") or {}
    events = ((content.get("matchFacts") or {}).get("events") or {}).get("events") or []

    comp_id = _canonical_competition_id(gen)
    comp_name = str(gen.get("parentLeagueName") or gen.get("leagueName") or "")

    sides_info: Dict[str, Dict[str, Any]] = {}
    player_role_map: Dict[Tuple[int, int], str] = {}
    for side_key in ("homeTeam", "awayTeam"):
        t_obj = lineup.get(side_key) or {}
        tid = _to_int(t_obj.get("id"), 0)
        if tid <= 0:
            tid = _to_int((gen.get(side_key) or {}).get("id"), 0)
        coach_obj = t_obj.get("coach") or {}
        form = str(t_obj.get("formation") or "")
        sides_info[side_key] = {
            "team_id": tid,
            "coach_id": _to_int(coach_obj.get("id"), 0),
            "coach_name": str(coach_obj.get("name") or ""),
            "formation": form,
            "starter_avg_age": _to_float(t_obj.get("averageStarterAge"), 0.0),
        }
        # Map every squad player's tactical role for substitution role auditing
        for grp_key in ("starters", "subs"):
            for p in t_obj.get(grp_key, []) or []:
                pid = _to_int(p.get("id"), 0)
                if pid <= 0:
                    continue
                pos_id = _to_int(p.get("positionId"), 0)
                u_pos = p.get("usualPlayingPositionId")
                hl = p.get("horizontalLayout") or {}
                is_gk = (pos_id == 11) or (u_pos == 0)
                line = _map_pos_line(is_gk, pos_id, usual_pos=u_pos)
                role = _map_tactical_role(
                    is_gk, pos_id, u_pos, _to_float(hl.get("x"), 0.0), _to_float(hl.get("y"), 0.0), form, line
                )
                player_role_map[(tid, pid)] = role

    meta_rows: List[Dict[str, Any]] = []
    for side_key, opp_key, az_key in (
        ("homeTeam", "awayTeam", "home"),
        ("awayTeam", "homeTeam", "away"),
    ):
        me = sides_info[side_key]
        op = sides_info[opp_key]
        if me["team_id"] <= 0:
            continue
        az_side = az.get(az_key) if isinstance(az, dict) else None
        az_tot = (az_side.get("total") if isinstance(az_side, dict) else None) or {}
        az_h1 = (az_side.get("firstHalf") if isinstance(az_side, dict) else None) or {}
        az_h2 = (az_side.get("secondHalf") if isinstance(az_side, dict) else None) or {}
        meta_rows.append(
            {
                "match_id": mid,
                "team_id": me["team_id"],
                "kickoff_utc": kickoff_dt,
                "competition_id": comp_id,
                "competition_name": comp_name,
                "coach_id": me["coach_id"],
                "coach_name": me["coach_name"],
                "formation": me["formation"],
                "opp_team_id": op["team_id"],
                "opp_coach_id": op["coach_id"],
                "opp_coach_name": op["coach_name"],
                "opp_formation": op["formation"],
                "att_zone_left": _to_float(az_tot.get("left"), 0.0),
                "att_zone_center": _to_float(az_tot.get("center"), 0.0),
                "att_zone_right": _to_float(az_tot.get("right"), 0.0),
                "att_zone_h1_left": _to_float(az_h1.get("left"), 0.0),
                "att_zone_h1_center": _to_float(az_h1.get("center"), 0.0),
                "att_zone_h1_right": _to_float(az_h1.get("right"), 0.0),
                "att_zone_h2_left": _to_float(az_h2.get("left"), 0.0),
                "att_zone_h2_center": _to_float(az_h2.get("center"), 0.0),
                "att_zone_h2_right": _to_float(az_h2.get("right"), 0.0),
                "starter_avg_age": round(float(me["starter_avg_age"]), 2),
            }
        )

    sub_rows: List[Dict[str, Any]] = []
    seq_counter: Dict[int, int] = {}
    for ev in events:
        if str(ev.get("type", "")).lower() != "substitution":
            continue
        ev_is_home = bool(ev.get("isHome"))
        side_key = "homeTeam" if ev_is_home else "awayTeam"
        tid = sides_info[side_key]["team_id"]
        if tid <= 0:
            continue
        swap = ev.get("swap") or []
        if not isinstance(swap, list) or len(swap) < 2:
            continue
        p_in = swap[0] or {}
        p_out = swap[1] or {}
        p_in_id = _to_int(p_in.get("id"), 0)
        p_out_id = _to_int(p_out.get("id"), 0)
        h_sc = _to_int(ev.get("homeScore"), 0)
        a_sc = _to_int(ev.get("awayScore"), 0)
        score_diff = (h_sc - a_sc) if ev_is_home else (a_sc - h_sc)
        seq = seq_counter.get(tid, 0) + 1
        seq_counter[tid] = seq
        sub_rows.append(
            {
                "match_id": mid,
                "team_id": tid,
                "sub_seq": seq,
                "kickoff_utc": kickoff_dt,
                "minute": min(max(_to_int(ev.get("time"), 0), 1), total_mins),
                "player_in_id": p_in_id,
                "player_in_name": str(p_in.get("name") or ""),
                "player_in_role": player_role_map.get((tid, p_in_id), ""),
                "player_out_id": p_out_id,
                "player_out_name": str(p_out.get("name") or ""),
                "player_out_role": player_role_map.get((tid, p_out_id), ""),
                "score_diff_at_sub": int(score_diff),
                "injured_out": bool(ev.get("injuredPlayerOut", False)),
            }
        )

    return meta_rows, sub_rows


def _extract_table_blocks(raw_obj: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract FotMob league/competition table data blocks from team or league raw JSON."""
    if not isinstance(raw_obj, dict):
        return []
    candidates = []
    for container in (raw_obj.get("overview", {}).get("table"), raw_obj.get("table")):
        if isinstance(container, list):
            candidates.extend(container)
        elif isinstance(container, dict):
            candidates.append(container)
    blocks: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for item in candidates:
        if not isinstance(item, dict):
            continue
        data = item.get("data") if isinstance(item.get("data"), dict) else item
        rows = (data.get("table") or {}).get("all") if isinstance(data.get("table"), dict) else None
        if not isinstance(rows, list) or not rows:
            continue
        cid = _canonical_competition_id(data)
        if cid <= 0 or cid in seen_ids:
            continue
        seen_ids.add(cid)
        blocks.append(
            {
                "competition_id": cid,
                "competition_name": str(data.get("leagueName") or ""),
                "rows": rows,
            }
        )
    return blocks


def parse_and_store_team_environment(
    conn,
    team_raw: Optional[Dict[str, Any]],
    league_raw: Optional[Dict[str, Any]] = None,
    team_id_override: Optional[int] = None,
) -> Dict[str, int]:
    """
    Pure offline parser for multi-competition standings snapshots & competitive schedule horizon.
    Anti-leakage guarantee: `snapshot_as_of_utc` is strictly derived from the competition's
    `MAX(finished kickoff_utc)` in `team_raw` (or latest stored match), NEVER wall-clock `datetime.now()`.
    """
    store = StorageFacade(conn)
    standings_rows: List[Dict[str, Any]] = []
    horizon_rows: List[Dict[str, Any]] = []

    team_id = int(team_id_override or 0)
    if team_id <= 0 and isinstance(team_raw, dict):
        team_id = _to_int((team_raw.get("details") or {}).get("id"), 0)

    # 1. Extract competitive schedule horizon & per-competition latest finished kickoff timestamp
    comp_max_fin_dt: Dict[int, datetime] = {}
    global_max_fin_dt: Optional[datetime] = None

    if isinstance(team_raw, dict):
        all_fx = (((team_raw.get("fixtures") or {}).get("allFixtures") or {}).get("fixtures")) or []
        for fx in all_fx:
            if not isinstance(fx, dict):
                continue
            mid = _to_int(fx.get("id"), 0)
            tour = fx.get("tournament") or {}
            comp_id = _canonical_competition_id(tour)
            comp_name = str(tour.get("name") or "")
            if comp_id == 489 or "friendl" in comp_name.lower():
                continue
            st = fx.get("status") or {}
            ko_dt = _parse_utc(st.get("utcTime"))
            if mid <= 0 or ko_dt is None:
                continue
            finished = bool(st.get("finished"))
            if finished:
                prev = comp_max_fin_dt.get(comp_id)
                if prev is None or ko_dt > prev:
                    comp_max_fin_dt[comp_id] = ko_dt
                if global_max_fin_dt is None or ko_dt > global_max_fin_dt:
                    global_max_fin_dt = ko_dt

            home_obj = fx.get("home") or {}
            away_obj = fx.get("away") or {}
            h_id = _to_int(home_obj.get("id"), 0)
            a_id = _to_int(away_obj.get("id"), 0)
            if team_id > 0 and team_id in (h_id, a_id):
                is_home = (h_id == team_id)
                opp_obj = away_obj if is_home else home_obj
                horizon_rows.append(
                    {
                        "team_id": team_id,
                        "match_id": mid,
                        "competition_id": comp_id,
                        "competition_name": comp_name,
                        "opponent_id": _to_int(opp_obj.get("id"), 0),
                        "opponent_name": str(opp_obj.get("name") or ""),
                        "kickoff_utc": ko_dt,
                        "is_home": is_home,
                        "finished": finished,
                    }
                )

    if global_max_fin_dt is None:
        global_max_fin_dt = store.get_max_kickoff_utc()

    # 2. Extract multi-competition standings snapshots (both team overview tables & league table)
    table_blocks = _extract_table_blocks(team_raw)
    seen_cids = {b["competition_id"] for b in table_blocks}
    for lb in _extract_table_blocks(league_raw):
        if lb["competition_id"] not in seen_cids:
            table_blocks.append(lb)
            seen_cids.add(lb["competition_id"])

    for blk in table_blocks:
        cid = int(blk["competition_id"])
        cname = str(blk["competition_name"])
        rows = blk["rows"]
        total_teams = len(rows)
        if total_teams == 0:
            continue

        # Sort by rank idx cleanly
        ordered = sorted(rows, key=lambda r: _to_int(r.get("idx"), 999))
        pts_at = lambda pos_1idx: _to_int(ordered[pos_1idx - 1].get("pts"), 0) if total_teams >= pos_1idx else 0
        p1 = pts_at(1)
        p4 = pts_at(4)
        p8 = pts_at(8)
        p24 = pts_at(24) if total_teams >= 24 else 0
        # Domestic 18-20 team league relegation line is typically rank N-2 (e.g. #18 in 20-team league)
        rel_idx = max(total_teams - 2, 1) if total_teams <= 24 else total_teams
        p_rel = pts_at(rel_idx) if total_teams <= 24 else 0

        as_of_dt = comp_max_fin_dt.get(cid) or global_max_fin_dt
        for r in ordered:
            r_tid = _to_int(r.get("id"), 0)
            if r_tid <= 0:
                continue
            pts = _to_int(r.get("pts"), 0)
            standings_rows.append(
                {
                    "competition_id": cid,
                    "team_id": r_tid,
                    "team_name": str(r.get("name") or ""),
                    "competition_name": cname,
                    "rank_idx": _to_int(r.get("idx"), 0),
                    "total_teams": total_teams,
                    "played": _to_int(r.get("played"), 0),
                    "wins": _to_int(r.get("wins"), 0),
                    "draws": _to_int(r.get("draws"), 0),
                    "losses": _to_int(r.get("losses"), 0),
                    "pts": pts,
                    "goal_diff": _to_int(r.get("goalConDiff"), 0),
                    "pts_to_top1": pts - p1,
                    "pts_to_top4": pts - p4 if total_teams >= 4 else 0,
                    "pts_to_top8": pts - p8 if total_teams >= 8 else 0,
                    "pts_to_playoff_cut": (pts - p24) if total_teams >= 24 else 0,
                    "pts_to_relegation": (pts - p_rel) if total_teams <= 24 else 0,
                    "snapshot_as_of_utc": as_of_dt,
                }
            )

    n_st = store.environment.upsert_standings(standings_rows) if standings_rows else 0
    n_sh = store.environment.upsert_schedule_horizon(horizon_rows) if horizon_rows else 0
    return {"standings_rows": n_st, "schedule_horizon_rows": n_sh}


def parse_and_store_match_both_teams(conn, match_json: Dict[str, Any]) -> int:
    """将单场 FotMob JSON 的主客双方完整上下文、射门、战术元数据、换人、球员、天气与不可用名单同时入库（多队连贯语料专用）。"""
    gen = match_json.get("general") or {}
    home_id = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
    away_id = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
    stored = 0
    # Write shots once on home_id (fact_shot_events already stores both teams' shots for the match_id)
    if home_id > 0 and parse_and_store_match(conn, match_json, home_id, write_primary_table=False, write_shots=True):
        stored += 1
    if away_id > 0 and parse_and_store_match(conn, match_json, away_id, write_primary_table=False, write_shots=False):
        stored += 1
    return stored
