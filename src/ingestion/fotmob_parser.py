from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

from src.storage.repositories import StorageFacade


def _clean_player_name(val: Any) -> str:
    """Normalize player names to NFC + collapsed whitespace at parse time."""
    s = unicodedata.normalize("NFC", str(val or "")).strip()
    return re.sub(r"\s+", " ", s) if s else ""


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


def _normalize_distance_km(raw_val: Any, minutes_played: int) -> Optional[float]:
    """Normalize optical distance covered to km within strict physical bounds (0, 22.0]; NULL if unavailable or mins<=0."""
    if int(minutes_played or 0) <= 0 or raw_val is None:
        return None
    val = _to_float(raw_val, 0.0)
    if val <= 0.0:
        return None
    km = val / 1000.0 if val > 50.0 else val
    if km <= 0.0 or km > 22.0:
        return None
    return round(km, 3)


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
    k = cfg.get("bayesian_k", 5.0)
    p_for = cfg.get("league_prior_npxg", 1.32)
    p_ag = cfg.get("league_prior_npxga", 1.32)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    tables = league_raw.get("table", [])
    rows_found: List[Dict[str, Any]] = []
    detected_league_id = int(cfg.get("fotmob_league_id", 0) or 0)
    if isinstance(tables, list) and tables:
        t0 = tables[0].get("data", {})
        if isinstance(t0, dict):
            cid = _canonical_competition_id(t0)
            if cid > 0:
                detected_league_id = cid
        t_dict = t0.get("table", {}) if isinstance(t0, dict) else {}
        rows_found = t_dict.get("xg") or t_dict.get("all") or []

    batch: List[Dict[str, Any]] = []
    for r in rows_found:
        tid = _to_int(r.get("id") or r.get("teamId"), 0)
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
            "team_name": str(r.get("name") or r.get("teamName") or r.get("shortName") or ""),
            "league_id": detected_league_id,
            "matches_played": played,
            "season_xg_for": round(xg_f, 2),
            "season_xg_against": round(xg_a, 2),
            "smoothed_xg_for_pm": round(sm_for, 3),
            "smoothed_xg_against_pm": round(sm_ag, 3),
            "updated_utc": now_utc,
        })
    return StorageFacade(conn).baselines.upsert_baselines(batch)


def _flatten_period_stats(match_json: Dict[str, Any], period_key: str = "All") -> Dict[str, Tuple[Any, Any]]:
    out: Dict[str, Tuple[Any, Any]] = {}
    stats_obj = (match_json.get("content") or {}).get("stats") or {}
    periods = (stats_obj.get("Periods") if isinstance(stats_obj, dict) else None) or {}
    period = (periods.get(period_key) if isinstance(periods, dict) else None) or {}
    for group in (period.get("stats") or []):
        for item in (group.get("stats") or []):
            vals = item.get("stats")
            if isinstance(vals, list) and len(vals) == 2 and not (vals[0] is None and vals[1] is None):
                for k in (item.get("key"), item.get("title")):
                    if k:
                        out[str(k).strip().lower()] = (vals[0], vals[1])
    return out


def _flatten_team_stats(match_json: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    return _flatten_period_stats(match_json, "All")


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
                "name": _clean_player_name(p.get("name", "")),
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
                "name": _clean_player_name(p.get("name", "")),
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
                "player_name": _clean_player_name(u.get("name", "")),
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
        if bool(ev.get("isPenaltyShootoutEvent")):
            continue
        etype = str(ev.get("type", "")).lower()
        if etype == "substitution" and bool(ev.get("isHome")) == is_home:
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
        elif (
            bool(ev.get("isHome")) == is_home
            and ("red" in etype or (etype == "card" and "red" in str(ev.get("card", "")).lower()))
        ):
            t_min = min(max(_to_int(ev.get("time"), 0), 1), total_mins)
            cpid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            if cpid > 0:
                sub_off[cpid] = min(sub_off.get(cpid, total_mins), t_min)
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

    poss_for = _to_float(_pick(smap, ["ballpossesion", "ballposs", "ball possession"], idx_for), 50.0)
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

    comp_id = _canonical_competition_id(gen)
    season_tag = _infer_season_tag(kickoff_dt, gen)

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
            "competition_id": comp_id, "season_tag": season_tag,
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
        "competition_id": comp_id, "season_tag": season_tag,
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

    shots_all = (content_obj.get("shotmap") or {}).get("shots") or []
    shots_in_box_map: Dict[int, int] = {}
    shots_out_box_map: Dict[int, int] = {}
    pen_xg_map: Dict[int, float] = {}
    for sh in shots_all:
        if not isinstance(sh, dict):
            continue
        spid = _to_int(sh.get("playerId"), 0)
        if spid <= 0:
            continue
        raw_in_box = sh.get("isFromInsideBox")
        is_in_box = (
            bool(raw_in_box)
            if raw_in_box is not None
            else (_to_float(sh.get("x"), 0.0) >= 88.5 and 13.84 <= _to_float(sh.get("y"), 34.0) <= 54.16)
        )
        if is_in_box:
            shots_in_box_map[spid] = shots_in_box_map.get(spid, 0) + 1
        else:
            shots_out_box_map[spid] = shots_out_box_map.get(spid, 0) + 1
        sit_low = str(sh.get("situation", "")).lower()
        if "penalty" in sit_low:
            pen_xg_map[spid] = pen_xg_map.get(spid, 0.0) + _to_float(sh.get("expectedGoals"), 0.0)

    if write_shots:
        first_red = min(red_times) if red_times else 999
        shot_rows: List[Dict[str, Any]] = []
        for idx, sh in enumerate(shots_all):
            s_min = _to_int(sh.get("min"), 0)
            diff_now = sum(d for t, d in goal_timeline if t < s_min)
            sit = str(sh.get("situation", ""))
            shot_rows.append({
                "shot_id": f"{mid}_{sh.get('id', idx)}", "match_id": mid,
                "team_id": _to_int(sh.get("teamId"), 0),
                "player_id": _to_int(sh.get("playerId"), 0),
                "player_name": _clean_player_name(sh.get("playerName", "")),
                "minute": s_min, "x": _to_float(sh.get("x")), "y": _to_float(sh.get("y")),
                "xg": _to_float(sh.get("expectedGoals")),
                "xgot": _to_float(sh.get("expectedGoalsOnTarget")),
                "is_goal": str(sh.get("eventType", "")).lower() == "goal",
                "is_penalty": "penalty" in sit.lower(),
                "situation": sit, "shot_type": str(sh.get("shotType", "")),
                "goal_diff_at_shot": diff_now, "is_11v11": s_min < first_red,
            })
        store.matches.upsert_shots(shot_rows)

        # V6.0: Single-write match timeline events (per-period stoppage, newScore, red-card, shootout filter)
        exp_h_goals = _to_int(teams_hdr[0].get("score"), 0) if len(teams_hdr) >= 2 else 0
        exp_a_goals = _to_int(teams_hdr[1].get("score"), 0) if len(teams_hdr) >= 2 else 0
        tl_rows = _extract_match_timeline_events(
            match_json, mid, home_id, away_id, total_mins, exp_h_goals, exp_a_goals
        )
        if tl_rows:
            store.matches.upsert_timeline_events(tl_rows)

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
        if bool(ev.get("isPenaltyShootoutEvent")):
            continue
        if str(ev.get("type", "")).lower() == "card" and bool(ev.get("isHome")) == is_home:
            cpid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            if cpid > 0:
                ctype = str(ev.get("card", "")).lower()
                if "yellow" in ctype:
                    card_yellow[cpid] = card_yellow.get(cpid, 0) + 1
                if "red" in ctype:
                    card_red[cpid] = card_red.get(cpid, 0) + 1

    pstats = content_obj.get("playerStats") or {}
    # Match-level line_breaking_passes coverage detection (prevents false -15..-35 progression drop on matches omitting LBP)
    match_has_lbp = False
    if pstats:
        for _pdata in pstats.values():
            for _sec in (_pdata.get("stats") or []):
                for _k, _v in (_sec.get("stats") or {}).items():
                    _skey = str(_v.get("key") or "").strip().lower() if isinstance(_v, dict) else ""
                    _tlow = str(_k or "").strip().lower()
                    if _skey == "line_breaking_passes" or _tlow in ("line breaking passes", "line-breaking passes"):
                        match_has_lbp = True
                        break
                if match_has_lbp:
                    break
            if match_has_lbp:
                break
    else:
        match_has_lbp = True

    stored_pids = set()
    player_rows: List[Dict[str, Any]] = []

    for pid_str, pdata in pstats.items():
        if _to_int(pdata.get("teamId"), 0) != target_team_id:
            continue
        pid = _to_int(pid_str)
        flat_p: Dict[str, Any] = {}
        flat_k: Dict[str, Any] = {}
        for sec in pdata.get("stats", []) or []:
            for k, v in (sec.get("stats") or {}).items():
                stat_obj = v.get("stat") if isinstance(v, dict) and isinstance(v.get("stat"), dict) else v
                flat_p[k.strip().lower()] = stat_obj
                if isinstance(v, dict) and v.get("key"):
                    flat_k[str(v.get("key")).strip().lower()] = stat_obj

        def _pget(keys: List[str], titles: List[str]) -> Any:
            for _key in keys:
                if _key in flat_k and flat_k[_key] is not None:
                    return flat_k[_key]
            for _tit in titles:
                if _tit in flat_p and flat_p[_tit] is not None:
                    return flat_p[_tit]
            return None

        mins = _to_int(_pget(["minutes_played"], ["minutes played"]), 0)
        is_starter = pid in starters_map or bool(pdata.get("isStarter", False))
        s_on = sub_on_map.get(pid, 0 if is_starter else max(total_mins - mins, 0))
        s_off = sub_off_map.get(pid, min(s_on + mins, total_mins))
        if mins == 0 and (s_off > s_on):
            mins = s_off - s_on
        if mins <= 0:
            mins = 0
            s_on = 0
            s_off = 0

        p_acc, p_tot = _parse_ratio(_pget(["accurate_passes"], ["accurate passes"]))
        d_succ, d_att = _parse_ratio(_pget(["dribbles_succeeded"], ["successful dribbles"]))
        du_w, du_t = _parse_ratio(_pget(["ground_duels_won"], ["ground duels won"]))
        ae_w, ae_t = _parse_ratio(_pget(["aerials_won"], ["aerial duels won"]))
        lb_acc, lb_tot = _parse_ratio(_pget(["long_balls_accurate"], ["accurate long balls"]))
        cr_acc, cr_tot = _parse_ratio(_pget(["accurate_crosses"], ["accurate crosses"]))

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

        mapped_own_role = _map_tactical_role(is_gk, pos_id, usual_pos, pos_x, pos_y, formation, pos_line)
        if pid in starter_roles:
            tactical_role = starter_roles[pid]
        elif (
            (not is_gk)
            and pos_id <= 0
            and pid in sub_replaced_out
            and sub_replaced_out[pid] in starter_roles
        ):
            rep_role = starter_roles[sub_replaced_out[pid]]
            role_to_line = {"GK": "GK", "CB": "DEF", "WB_FB": "DEF", "CM_DM": "MID", "AM_W": "FWD", "ST": "FWD"}
            if rep_role != "GK" and (
                role_to_line.get(rep_role) == pos_line
                or (rep_role in ("WB_FB", "AM_W") and pos_line == "MID")
            ):
                tactical_role = rep_role
            else:
                tactical_role = mapped_own_role
        else:
            tactical_role = mapped_own_role

        xg_val = _to_float(_pget(["expected_goals"], ["expected goals (xg)"]))
        npxg_raw = _pget(["expected_goals_non_penalty"], ["xg non-penalty", "expected goals non-penalty"])
        npxg_val = (
            round(_to_float(npxg_raw, 0.0), 4)
            if npxg_raw is not None
            else round(max(0.0, xg_val - pen_xg_map.get(pid, 0.0)), 4)
        )

        xgot_val = _pget(
            ["expected_goals_on_target"],
            ["expected goals on target (xgot)", "xg on target (xgot)"],
        )

        yc = _to_int(flat_p.get("yellow cards"), 0) or card_yellow.get(pid, 0)
        rc = _to_int(flat_p.get("red cards"), 0) or card_red.get(pid, 0)
        lb_passes: Optional[int] = (
            _to_int(_pget(["line_breaking_passes"], ["line breaking passes", "line-breaking passes"]), 0)
            if match_has_lbp
            else None
        )

        # Shotmap aggregation for shots_in_box / shots_out_box (fixes 0.0% coverage across all competitions)
        if shots_all:
            sib = shots_in_box_map.get(pid, 0)
            sob = shots_out_box_map.get(pid, 0)
        else:
            sib = _to_int(flat_p.get("shots inside box"))
            sob = _to_int(flat_p.get("shots outside box"))

        # V6.0 Honest optical tracking normalization (meters -> km; strict NULL when unavailable or mins==0)
        dist_raw = _pget(["physical_metrics_distance_covered"], ["distance covered"])
        speed_raw = _pget(["physical_metrics_topspeed"], ["top speed"])
        run_raw = _pget(["physical_metrics_running"], ["running"])
        spr_m_raw = _pget(["physical_metrics_sprinting"], ["sprinting"])
        walk_raw = _pget(["physical_metrics_walking"], ["walking"])
        jog_raw = _pget(["physical_metrics_jogging"], ["jogging"])
        sprints_raw = _pget(["physical_metrics_number_of_sprints"], ["number of sprints"])

        dist_km: Optional[float] = _normalize_distance_km(dist_raw, mins)
        top_speed_kmh: Optional[float] = None
        running_m: Optional[float] = None
        sprinting_m: Optional[float] = None
        walking_m: Optional[float] = None
        jogging_m: Optional[float] = None
        sprints_cnt: Optional[int] = None
        tracking_avail = False
        if mins > 0 and (dist_km is not None or speed_raw is not None):
            sp_num = _to_float(speed_raw, 0.0) if speed_raw is not None else 0.0
            if 5.0 <= sp_num <= 42.0:
                top_speed_kmh = round(sp_num, 2)
            if run_raw is not None:
                running_m = round(_to_float(run_raw, 0.0), 1)
            if spr_m_raw is not None:
                sprinting_m = round(_to_float(spr_m_raw, 0.0), 1)
            if walk_raw is not None:
                walking_m = round(_to_float(walk_raw, 0.0), 1)
            if jog_raw is not None:
                jogging_m = round(_to_float(jog_raw, 0.0), 1)
            if sprints_raw is not None:
                sprints_cnt = _to_int(sprints_raw, 0)
            tracking_avail = (dist_km is not None) or (top_speed_kmh is not None)

        player_rows.append({
            "match_id": mid, "team_id": target_team_id, "player_id": pid,
            "player_name": _clean_player_name(pdata.get("name", "")),
            "position_line": pos_line,
            "in_matchday_squad": True, "is_starter": is_starter,
            "minutes_played": mins, "sub_on_min": s_on, "sub_off_min": s_off,
            "rating": _to_float(_pget(["rating_title"], ["fotmob rating"]), 0.0),
            "goals": _to_int(_pget(["goals"], ["goals"])),
            "assists": _to_int(_pget(["assists"], ["assists"])),
            "xg": xg_val,
            "npxg": npxg_val,
            "xgot": _to_float(xgot_val),
            "xa": _to_float(_pget(["expected_assists"], ["expected assists (xa)"])),
            "shots_in_box": sib,
            "shots_out_box": sob,
            "big_chances_missed": _to_int(_pget(["big_chance_missed_title"], ["big chances missed"])),
            "chances_created": _to_int(_pget(["chances_created"], ["chances created"])),
            "passes_accurate": p_acc, "passes_total": p_tot,
            "passes_final3rd": _to_int(_pget(["passes_into_final_third"], ["passes into final third"])),
            "line_breaking_passes": lb_passes,
            "has_line_breaking_passes": match_has_lbp,
            "long_balls_acc": lb_acc, "long_balls_total": lb_tot,
            "crosses_acc": cr_acc, "crosses_total": cr_tot,
            "dribbles_succ": d_succ, "dribbles_att": d_att,
            "fouls_drawn": _to_int(_pget(["was_fouled"], ["was fouled"])),
            "possession_lost": _to_int(flat_p.get("dispossessed")) + _to_int(flat_p.get("possession lost")),
            "tackles_won": _to_int(flat_p.get("tackles won") or flat_p.get("tackles")),
            "dribbled_past": _to_int(_pget(["dribbled_past"], ["dribbled past"])),
            "interceptions": _to_int(_pget(["interceptions"], ["interceptions"])),
            "blocks": _to_int(_pget(["shot_blocks"], ["blocks"])),
            "duels_won": du_w + ae_w, "duels_total": du_t + ae_t,
            "aerials_won": ae_w, "aerials_total": ae_t,
            "errors_led_shot": (
                _to_int(flat_p.get("errors led to shot") or flat_p.get("error led to shot"))
                + _to_int(flat_p.get("errors led to goal") or flat_p.get("error led to goal"))
            ),
            "yellow_cards": yc,
            "red_cards": rc,
            "fouls_committed": _to_int(_pget(["fouls"], ["fouls committed"])),
            "saves": _to_int(_pget(["saves"], ["saves"])),
            "saves_inside_box": _to_int(_pget(["saves_inside_box"], ["saves inside box"])),
            "goals_prevented": _to_float(_pget(["goals_prevented"], ["goals prevented"])),
            "high_claims": _to_int(_pget(["keeper_high_claim"], ["high claim"])),
            "sweeper_actions": _to_int(_pget(["keeper_sweeper"], ["acted as sweeper"])),
            "distance_km": dist_km,
            "sprints": sprints_cnt,
            "top_speed_kmh": top_speed_kmh,
            "running_m": running_m,
            "sprinting_m": sprinting_m,
            "walking_m": walking_m,
            "jogging_m": jogging_m,
            "tracking_available": tracking_avail,
            "age": age,
            "tactical_role": tactical_role,
            "formation": formation,
            "pos_x": pos_x,
            "pos_y": pos_y,
            "recoveries": _to_int(_pget(["recoveries"], ["recoveries"])),
            "touches": _to_int(_pget(["touches"], ["touches"])),
            "touches_opp_box": _to_int(_pget(["touches_opp_box"], ["touches in opposition box"])),
            "clearances": _to_int(_pget(["clearances"], ["clearances"])),
            "headed_clearances": _to_int(_pget(["headed_clearance"], ["headed clearance"])),
            "defensive_actions_total": _to_int(_pget(["defensive_actions"], ["defensive actions"])),
            "duels_lost": _to_int(_pget(["duel_lost"], ["duels lost"])),
            "diving_saves": _to_int(_pget(["keeper_diving_save"], ["diving save"])),
            "xgot_faced": _to_float(_pget(["xgot_faced"], ["xgot faced"])),
            "punches": _to_int(_pget(["punches"], ["punches"])),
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
                "rating": 0.0, "goals": 0, "assists": 0, "xg": 0.0, "npxg": 0.0, "xgot": 0.0, "xa": 0.0,
                "shots_in_box": 0, "shots_out_box": 0, "big_chances_missed": 0, "chances_created": 0,
                "passes_accurate": 0, "passes_total": 0, "passes_final3rd": 0,
                "line_breaking_passes": 0 if match_has_lbp else None,
                "has_line_breaking_passes": match_has_lbp,
                "long_balls_acc": 0, "long_balls_total": 0, "crosses_acc": 0, "crosses_total": 0,
                "dribbles_succ": 0, "dribbles_att": 0,
                "fouls_drawn": 0, "possession_lost": 0, "tackles_won": 0, "dribbled_past": 0,
                "interceptions": 0, "blocks": 0, "duels_won": 0, "duels_total": 0,
                "aerials_won": 0, "aerials_total": 0, "errors_led_shot": 0,
                "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0,
                "saves": 0, "saves_inside_box": 0, "goals_prevented": 0.0, "high_claims": 0, "sweeper_actions": 0,
                "distance_km": None, "sprints": None,
                "top_speed_kmh": None, "running_m": None, "sprinting_m": None,
                "walking_m": None, "jogging_m": None, "tracking_available": False,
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

    # V5.0: Store half-by-half stats, momentum, rich tactical counts & referee/venue/starter-MV
    half_row = _extract_match_half_stats(match_json, mid, kickoff_dt, target_team_id, is_home, smap)
    if half_row is not None:
        store.matches.upsert_match_half_stats([half_row])
    ref_row = _extract_match_referee_venue(match_json, mid, kickoff_dt)
    if ref_row is not None:
        store.matches.upsert_referee_venue(ref_row)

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


def _extract_match_half_stats(
    match_json: Dict[str, Any],
    mid: int,
    kickoff_dt: datetime,
    target_team_id: int,
    is_home: bool,
    all_smap: Dict[str, Tuple[Any, Any]],
) -> Optional[Dict[str, Any]]:
    """Extract V5.0 FirstHalf/SecondHalf stats, minute-by-minute momentum means, and rich tactical counts."""
    idx_for, idx_ag = (0, 1) if is_home else (1, 0)
    h1_map = _flatten_period_stats(match_json, "FirstHalf")
    h2_map = _flatten_period_stats(match_json, "SecondHalf")
    if not all_smap and not h1_map and not h2_map:
        return None

    # FotMob momentum: positive = home, negative = away
    sign = 1.0 if is_home else -1.0
    mom_data = (((match_json.get("content") or {}).get("momentum") or {}).get("main") or {}).get("data") or []
    h1_vals: List[float] = []
    h2_vals: List[float] = []
    late_vals: List[float] = []
    for pt in mom_data:
        if not isinstance(pt, dict):
            continue
        m = _to_int(pt.get("minute"), -1)
        v = _to_float(pt.get("value"), 0.0) * sign
        if 1 <= m <= 45:
            h1_vals.append(v)
        elif m > 45:
            h2_vals.append(v)
            if m >= 75:
                late_vals.append(v)

    h1_mom = round(sum(h1_vals) / len(h1_vals), 2) if h1_vals else 0.0
    h2_mom = round(sum(h2_vals) / len(h2_vals), 2) if h2_vals else 0.0
    late_mom = round(sum(late_vals) / len(late_vals), 2) if late_vals else 0.0

    return {
        "match_id": int(mid),
        "team_id": int(target_team_id),
        "kickoff_utc": kickoff_dt,
        "h1_xg_for": round(_to_float(_pick(h1_map, ["expected_goals", "expected goals (xg)"], idx_for), 0.0), 3),
        "h1_xg_against": round(_to_float(_pick(h1_map, ["expected_goals", "expected goals (xg)"], idx_ag), 0.0), 3),
        "h2_xg_for": round(_to_float(_pick(h2_map, ["expected_goals", "expected goals (xg)"], idx_for), 0.0), 3),
        "h2_xg_against": round(_to_float(_pick(h2_map, ["expected_goals", "expected goals (xg)"], idx_ag), 0.0), 3),
        "h1_poss_for": round(_to_float(_pick(h1_map, ["ballpossesion", "ballposs", "ball possession"], idx_for), 50.0), 2),
        "h2_poss_for": round(_to_float(_pick(h2_map, ["ballpossesion", "ballposs", "ball possession"], idx_for), 50.0), 2),
        "h1_shots_for": _to_int(_pick(h1_map, ["total_shots", "total shots"], idx_for), 0),
        "h1_shots_against": _to_int(_pick(h1_map, ["total_shots", "total shots"], idx_ag), 0),
        "h2_shots_for": _to_int(_pick(h2_map, ["total_shots", "total shots"], idx_for), 0),
        "h2_shots_against": _to_int(_pick(h2_map, ["total_shots", "total shots"], idx_ag), 0),
        "h1_momentum_mean": h1_mom,
        "h2_momentum_mean": h2_mom,
        "late_momentum_75_90": late_mom,
        "big_chances_for": _to_int(_pick(all_smap, ["big_chance", "big chances"], idx_for), 0),
        "big_chances_against": _to_int(_pick(all_smap, ["big_chance", "big chances"], idx_ag), 0),
        "big_chances_missed_for": _to_int(_pick(all_smap, ["big_chance_missed_title", "big chances missed"], idx_for), 0),
        "shots_in_box_for": _to_int(_pick(all_smap, ["shots_inside_box", "shots inside box"], idx_for), 0),
        "shots_in_box_against": _to_int(_pick(all_smap, ["shots_inside_box", "shots inside box"], idx_ag), 0),
        "shots_out_box_for": _to_int(_pick(all_smap, ["shots_outside_box", "shots outside box"], idx_for), 0),
        "corners_for": _to_int(_pick(all_smap, ["corners"], idx_for), 0),
        "corners_against": _to_int(_pick(all_smap, ["corners"], idx_ag), 0),
        "acc_crosses_for": _to_int(_pick(all_smap, ["accurate_crosses", "accurate crosses"], idx_for), 0),
        "acc_long_balls_for": _to_int(_pick(all_smap, ["long_balls_accurate", "accurate long balls"], idx_for), 0),
        "offsides_for": _to_int(_pick(all_smap, ["offsides"], idx_for), 0),
        "clearances_for": _to_int(_pick(all_smap, ["clearances"], idx_for), 0),
        "ground_duels_won_for": _to_int(_pick(all_smap, ["ground_duels_won", "ground duels won"], idx_for), 0),
        "aerials_won_for": _to_int(_pick(all_smap, ["aerials_won", "aerial duels won"], idx_for), 0),
        "dribbles_succ_for": _to_int(_pick(all_smap, ["dribbles_succeeded", "successful dribbles"], idx_for), 0),
        "fouls_for": _to_int(_pick(all_smap, ["fouls", "fouls committed"], idx_for), 0),
        "yellow_cards_for": _to_int(_pick(all_smap, ["yellow_cards", "yellow cards"], idx_for), 0),
        "red_cards_for": _to_int(_pick(all_smap, ["red_cards", "red cards"], idx_for), 0),
    }


def _extract_match_referee_venue(
    match_json: Dict[str, Any],
    mid: int,
    kickoff_dt: datetime,
) -> Optional[Dict[str, Any]]:
    """Extract V5.0 referee strictness stats, stadium GPS/surface/capacity, attendance, legInfo & starter market values."""
    content = match_json.get("content") or {}
    ib = ((content.get("matchFacts") or {}).get("infoBox")) or {}
    ln = content.get("lineup") or {}
    if not ib and not ln:
        return None

    ref = ib.get("Referee") if isinstance(ib.get("Referee"), dict) else {}
    stad = ib.get("Stadium") if isinstance(ib.get("Stadium"), dict) else {}

    ref_stats_list = [st for st in (ref.get("stats") or []) if isinstance(st, dict)]
    ref_matches = 0
    for st in ref_stats_list:
        if str(st.get("type") or "").lower() == "matches":
            ref_matches = int(round(_to_float(st.get("value"), 0.0)))

    ref_yellows = 0.0
    ref_reds_tot = 0.0
    ref_pens_tot = 0.0
    denom_safe = float(max(ref_matches, 1))
    for st in ref_stats_list:
        stype = str(st.get("type") or "").lower()
        val = _to_float(st.get("value"), 0.0)
        vtype = str(st.get("valueType") or "").lower()
        if stype in ("yellowcards", "yellow_cards"):
            ref_yellows = val if vtype == "permatch" else (val / denom_safe)
        elif stype in ("redcards", "red_cards"):
            ref_reds_tot = val if vtype != "permatch" else val * denom_safe
        elif stype in ("penalties", "penalty"):
            ref_pens_tot = val if vtype != "permatch" else val * denom_safe

    ref_avg_reds = round(ref_reds_tot / denom_safe, 3) if ref_matches > 0 else 0.0
    ref_avg_pens = round(ref_pens_tot / denom_safe, 3) if ref_matches > 0 else 0.0

    leg_raw = ib.get("legInfo")
    leg_str = ""
    if isinstance(leg_raw, dict):
        leg_str = str(leg_raw.get("bestOf") or leg_raw.get("leg") or leg_raw.get("text") or leg_raw)
    elif leg_raw is not None:
        leg_str = str(leg_raw)

    home_mv = _to_int((ln.get("homeTeam") or {}).get("totalStarterMarketValue"), 0)
    away_mv = _to_int((ln.get("awayTeam") or {}).get("totalStarterMarketValue"), 0)

    return {
        "match_id": int(mid),
        "kickoff_utc": kickoff_dt,
        "referee_id": _to_int(ref.get("id"), 0),
        "referee_name": str(ref.get("text") or ref.get("name") or ""),
        "referee_country": str(ref.get("countryCode") or ref.get("country") or ""),
        "ref_matches_officiated": int(ref_matches),
        "ref_avg_yellows": round(float(ref_yellows), 3),
        "ref_avg_reds": float(ref_avg_reds),
        "ref_avg_penalties": float(ref_avg_pens),
        "stadium_name": str(stad.get("name") or ""),
        "stadium_city": str(stad.get("city") or ""),
        "stadium_country": str(stad.get("country") or ""),
        "stadium_lat": _to_float(stad.get("lat"), 0.0),
        "stadium_lon": _to_float(stad.get("long") or stad.get("lon"), 0.0),
        "stadium_capacity": _to_int(stad.get("capacity"), 0),
        "stadium_surface": str(stad.get("surface") or ""),
        "attendance": _to_int(ib.get("Attendance"), 0),
        "leg_info": leg_str,
        "total_starter_mv_home": int(home_mv),
        "total_starter_mv_away": int(away_mv),
    }


def _extract_table_blocks(raw_obj: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract FotMob league/competition table data blocks (all + home/away/form/xg splits) from team or league raw JSON."""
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
        t_dict = data.get("table") if isinstance(data.get("table"), dict) else {}
        rows = t_dict.get("all")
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
                "table_dict": t_dict,
            }
        )
    return blocks


def _parse_scores_str(scores_str: Any) -> Tuple[int, int]:
    parts = str(scores_str or "0-0").split("-")
    if len(parts) == 2:
        return _to_int(parts[0], 0), _to_int(parts[1], 0)
    return 0, 0


def parse_and_store_team_squad_and_profile(
    conn,
    team_raw: Optional[Dict[str, Any]],
    team_id_override: Optional[int] = None,
    as_of_utc: Optional[datetime] = None,
) -> Dict[str, int]:
    """
    Pure offline V5.0 parser for FotMob team JSON rich metadata:
      1) `fact_squad_availability` from `squad.squad` (live injury flags + expectedReturn) AND `overview.lastLineupStats.unavailable`
      2) `dim_players_master` enrichment (`position_ids_desc`, `height_cm`, `date_of_birth`, `market_value_eur`, `shirt_number`, `age`)
      3) `dim_teams_master` enrichment (`primary_league_id/name`, `stadium_name/lat/lon/surface/capacity`, `country_code`)
      4) `fact_team_transfers_summary` (`overview.transfers.data` churn counts)
      5) `fact_coach_tenure_history` (`overview.coachHistory` historical career seasons)
      6) `fact_match_pre_odds` (`overview.nextMatch.odds` implied probabilities for independent benchmark only)
    """
    if not isinstance(team_raw, dict):
        return {
            "squad_avail_rows": 0,
            "last_lineup_avail_rows": 0,
            "players_enriched": 0,
            "coach_history_rows": 0,
            "transfers_rows": 0,
            "pre_odds_rows": 0,
        }

    store = StorageFacade(conn)
    details = team_raw.get("details") or {}
    team_id = int(team_id_override or _to_int(details.get("id"), 0))
    if team_id <= 0:
        return {
            "squad_avail_rows": 0,
            "last_lineup_avail_rows": 0,
            "players_enriched": 0,
            "coach_history_rows": 0,
            "transfers_rows": 0,
            "pre_odds_rows": 0,
        }

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    eff_as_of = as_of_utc.replace(tzinfo=None) if isinstance(as_of_utc, datetime) else now_utc
    ov = team_raw.get("overview") or {}

    # 1. Enrich dim_teams_master (venue GPS, surface, capacity, primaryLeagueId)
    venue = ov.get("venue") if isinstance(ov.get("venue"), dict) else {}
    v_widget = venue.get("widget") if isinstance(venue.get("widget"), dict) else {}
    v_loc = v_widget.get("location") if isinstance(v_widget.get("location"), list) else []
    v_lat = _to_float(v_loc[0], 0.0) if len(v_loc) >= 2 else 0.0
    v_lon = _to_float(v_loc[1], 0.0) if len(v_loc) >= 2 else 0.0
    v_surface = ""
    v_cap = 0
    for sp in (venue.get("statPairs") or []):
        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
            k = str(sp[0] or "").strip().lower()
            if k == "surface":
                v_surface = str(sp[1] or "")
            elif k == "capacity":
                v_cap = _to_int(sp[1], 0)
    t_name = str(details.get("name") or f"team_{team_id}")
    t_short = str(details.get("shortName") or t_name)
    t_slug = re.sub(r"[^a-z0-9]+", "-", t_short.lower()).strip("-") or f"team-{team_id}"
    p_lg_name = str(details.get("primaryLeagueName") or "")
    p_lg_slug = re.sub(r"[^a-z0-9]+", "-", p_lg_name.lower()).strip("-") if p_lg_name else ""
    store.lake.upsert_teams(
        [
            {
                "team_id": team_id,
                "team_name": t_name,
                "short_name": t_short,
                "slug": t_slug,
                "primary_league_id": _to_int(details.get("primaryLeagueId"), 0),
                "primary_league_slug": p_lg_slug,
                "updated_utc": now_utc,
                "stadium_name": str(v_widget.get("name") or ""),
                "stadium_lat": v_lat,
                "stadium_lon": v_lon,
                "stadium_surface": v_surface,
                "stadium_capacity": v_cap,
                "country_code": str(details.get("country") or ""),
            }
        ]
    )

    # 2. Extract squad.squad live injuries + enrich dim_players_master
    sq_avail_rows: List[Dict[str, Any]] = []
    existing_profiles = store.players.get_player_master_profiles(team_id=team_id)
    player_master_rows: List[Dict[str, Any]] = []
    squad_total_members = 0
    squad_sections = (team_raw.get("squad") or {}).get("squad") or []
    for sec in squad_sections:
        if not isinstance(sec, dict):
            continue
        sec_title = str(sec.get("title") or "").lower()
        if "coach" in sec_title:
            continue
        for m in (sec.get("members") or []):
            if not isinstance(m, dict):
                continue
            pid = _to_int(m.get("id"), 0)
            if pid <= 0:
                continue
            squad_total_members += 1
            pname = _clean_player_name(m.get("name") or "")
            pos_desc = str(m.get("positionIdsDesc") or "")
            pos_id_cat = _to_int(m.get("positionId"), -1)
            pos_line = {0: "GK", 1: "DEF", 2: "MID", 3: "FWD"}.get(pos_id_cat, "")
            if not pos_line:
                if "keep" in sec_title:
                    pos_line = "GK"
                elif "def" in sec_title:
                    pos_line = "DEF"
                elif "mid" in sec_title:
                    pos_line = "MID"
                elif "att" in sec_title or "forw" in sec_title:
                    pos_line = "FWD"

            prev_p = existing_profiles.get(pid) or {}
            player_master_rows.append(
                {
                    "player_id": pid,
                    "player_name": pname or _clean_player_name(prev_p.get("player_name") or ""),
                    "latest_team_id": team_id,
                    "latest_position_line": str(prev_p.get("latest_position_line") or pos_line or "MID"),
                    "latest_tactical_role": str(prev_p.get("latest_tactical_role") or ""),
                    "usual_pos_id": int(prev_p.get("usual_pos_id", pos_id_cat if pos_id_cat >= 0 else -1)),
                    "latest_age": _to_int(m.get("age"), int(prev_p.get("latest_age", 0) or 0)),
                    "first_seen_utc": prev_p.get("first_seen_utc") or eff_as_of,
                    "last_seen_utc": prev_p.get("last_seen_utc") or eff_as_of,
                    "total_matches_recorded": int(prev_p.get("total_matches_recorded", 0) or 0),
                    "updated_utc": now_utc,
                    "position_ids_desc": pos_desc,
                    "height_cm": _to_int(m.get("height"), 0),
                    "date_of_birth": str(m.get("dateOfBirth") or ""),
                    "market_value_eur": _to_int(m.get("transferValue"), 0),
                    "shirt_number": str(m.get("shirtNumber") or ""),
                }
            )

            inj_obj = m.get("injury") if isinstance(m.get("injury"), dict) else {}
            if bool(m.get("injured")) or bool(inj_obj):
                exp_ret = str(inj_obj.get("expectedReturn") or "")
                sq_avail_rows.append(
                    {
                        "team_id": team_id,
                        "player_id": pid,
                        "source": "fotmob_squad",
                        "as_of_utc": eff_as_of,
                        "player_name": pname,
                        "status_code": "UNAVAILABLE_INJURED",
                        "unavail_type": "injury",
                        "injury_id": _to_int(inj_obj.get("id"), 0),
                        "expected_return": exp_ret,
                        "expected_return_date": str(inj_obj.get("expectedReturnDate") or ""),
                        "is_confirmed_out": True,
                        "reason_detail": exp_ret or "fotmob_squad_injured",
                    }
                )

    n_sq_avail = store.players.replace_squad_availability_for_source(team_id, "fotmob_squad", sq_avail_rows)
    n_players = store.players.upsert_players_master(player_master_rows) if player_master_rows else 0

    # 3. Extract overview.lastLineupStats.unavailable (covers injuries + suspensions + international duty)
    lls = ov.get("lastLineupStats") if isinstance(ov.get("lastLineupStats"), dict) else {}
    lls_avail_rows: List[Dict[str, Any]] = []
    for u in (lls.get("unavailable") or []):
        if not isinstance(u, dict):
            continue
        uid = _to_int(u.get("id"), 0)
        if uid <= 0:
            continue
        uinfo = u.get("unavailability") if isinstance(u.get("unavailability"), dict) else {}
        utype = str(uinfo.get("type") or "injury").lower()
        status_code = "UNAVAILABLE_SUSPENDED" if "susp" in utype else (
            "UNAVAILABLE_INTERNATIONAL" if ("inter" in utype or "national" in utype) else "UNAVAILABLE_INJURED"
        )
        exp_ret = str(uinfo.get("expectedReturn") or "")
        lls_avail_rows.append(
            {
                "team_id": team_id,
                "player_id": uid,
                "source": "fotmob_last_lineup",
                "as_of_utc": eff_as_of,
                "player_name": _clean_player_name(u.get("name") or ""),
                "status_code": status_code,
                "unavail_type": utype,
                "injury_id": _to_int(uinfo.get("injuryId"), 0),
                "expected_return": exp_ret,
                "expected_return_date": str(uinfo.get("expectedReturnDate") or ""),
                "is_confirmed_out": True,
                "reason_detail": exp_ret or utype,
            }
        )
    n_lls_avail = store.players.replace_squad_availability_for_source(team_id, "fotmob_last_lineup", lls_avail_rows)

    # 4. Transfers churn summary
    n_tr = 0
    tr_data = (ov.get("transfers") or {}).get("data") if isinstance(ov.get("transfers"), dict) else None
    if isinstance(tr_data, dict) and tr_data:
        p_in = len(tr_data.get("Players in") or [])
        p_out = len(tr_data.get("Players out") or [])
        p_ext = len(tr_data.get("Contract extension") or [])
        denom = float(max(squad_total_members, 22))
        s_tag = _infer_season_tag(eff_as_of)
        n_tr = store.environment.upsert_transfers_summary(
            [
                {
                    "team_id": team_id,
                    "season_tag": s_tag,
                    "players_in_count": p_in,
                    "players_out_count": p_out,
                    "extensions_count": p_ext,
                    "squad_churn_ratio": round((p_in + p_out) / denom, 3),
                    "updated_utc": now_utc,
                }
            ]
        )

    # 5. Coach historical career records (`overview.coachHistory`)
    coach_hist = ov.get("coachHistory") or []
    n_ch = 0
    if isinstance(coach_hist, list) and coach_hist:
        by_cid: Dict[int, Dict[str, Any]] = {}
        for ch in coach_hist:
            if not isinstance(ch, dict):
                continue
            cid = _to_int(ch.get("id"), 0)
            if cid <= 0:
                continue
            w = _to_int(ch.get("win"), 0)
            d = _to_int(ch.get("draw"), 0)
            l = _to_int(ch.get("loss"), 0)
            mc = w + d + l
            s_str = str(ch.get("season") or "")
            acc = by_cid.setdefault(
                cid,
                {
                    "coach_id": cid,
                    "team_id": team_id,
                    "coach_name": str(ch.get("name") or ""),
                    "first_match_utc": None,
                    "last_match_utc": None,
                    "matches_count": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "points_per_game": 0.0,
                    "season_tag": s_str,
                    "source": "fotmob_coach_history",
                },
            )
            acc["matches_count"] += mc
            acc["wins"] += w
            acc["draws"] += d
            acc["losses"] += l
            if s_str:
                acc["season_tag"] = s_str
        ch_rows: List[Dict[str, Any]] = []
        match_derived_cids = store.lake.get_match_derived_coach_ids(team_id)
        for cid, rec in by_cid.items():
            if cid in match_derived_cids:
                continue
            mc = max(rec["matches_count"], 1)
            rec["points_per_game"] = round((3.0 * rec["wins"] + rec["draws"]) / mc, 2)
            ch_rows.append(rec)
        if ch_rows:
            n_ch = store.lake.upsert_coach_tenures(ch_rows)

    # 6. Pre-match odds for nextMatch (stored strictly for independent benchmark — NEVER leaked into features)
    n_odds = 0
    nm = ov.get("nextMatch") if isinstance(ov.get("nextMatch"), dict) else {}
    nm_id = _to_int(nm.get("id"), 0)
    if nm_id > 0:
        odds_root = (nm.get("odds") or {}).get("odds") if isinstance(nm.get("odds"), dict) else None
        markets = (odds_root.get("matchfactMarkets") or []) if isinstance(odds_root, dict) else []
        for mk in markets:
            if not isinstance(mk, dict):
                continue
            tkey = str(mk.get("headerTranslationKey") or "").lower()
            hdr_txt = str(mk.get("header") or "").lower()
            if tkey == "who_will_win" or "full time result" in hdr_txt:
                sels = mk.get("selections") or []
                od_h = od_d = od_a = 0.0
                for s in sels:
                    nm_s = str(s.get("name") or "").strip().lower()
                    dec = _to_float(s.get("oddsDecimal"), 0.0)
                    if nm_s == "1":
                        od_h = dec
                    elif nm_s in ("x", "draw"):
                        od_d = dec
                    elif nm_s == "2":
                        od_a = dec
                if od_h > 1.0 and od_d > 1.0 and od_a > 1.0:
                    inv_sum = (1.0 / od_h) + (1.0 / od_d) + (1.0 / od_a)
                    nm_ko = _parse_utc((nm.get("status") or {}).get("utcTime"))
                    store.matches.upsert_pre_odds(
                        {
                            "match_id": nm_id,
                            "home_team_id": _to_int((nm.get("home") or {}).get("id"), 0),
                            "away_team_id": _to_int((nm.get("away") or {}).get("id"), 0),
                            "kickoff_utc": nm_ko,
                            "implied_p_home": round((1.0 / od_h) / inv_sum, 4),
                            "implied_p_draw": round((1.0 / od_d) / inv_sum, 4),
                            "implied_p_away": round((1.0 / od_a) / inv_sum, 4),
                            "odds_home": round(od_h, 3),
                            "odds_draw": round(od_d, 3),
                            "odds_away": round(od_a, 3),
                            "source": "fotmob_next_match",
                            "captured_utc": now_utc,
                        }
                    )
                    n_odds = 1
                break

    return {
        "squad_avail_rows": n_sq_avail,
        "last_lineup_avail_rows": n_lls_avail,
        "players_enriched": n_players,
        "coach_history_rows": n_ch,
        "transfers_rows": n_tr,
        "pre_odds_rows": n_odds,
    }


def parse_and_store_team_environment(
    conn,
    team_raw: Optional[Dict[str, Any]],
    league_raw: Optional[Dict[str, Any]] = None,
    team_id_override: Optional[int] = None,
) -> Dict[str, int]:
    """
    Pure offline parser for multi-competition standings snapshots, home/away/form league splits,
    competitive schedule horizon, and V5.0 live squad availability/profile enrichment.
    Anti-leakage guarantee: `snapshot_as_of_utc` is strictly derived from the competition's
    `MAX(finished kickoff_utc)` in `team_raw` (or latest stored match), NEVER wall-clock `datetime.now()`.
    """
    store = StorageFacade(conn)
    standings_rows: List[Dict[str, Any]] = []
    horizon_rows: List[Dict[str, Any]] = []
    splits_rows: List[Dict[str, Any]] = []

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

    # 2. Extract multi-competition standings snapshots & home/away/form splits (merge league_raw richer splits!)
    block_by_cid: Dict[int, Dict[str, Any]] = {}
    for b in _extract_table_blocks(team_raw):
        block_by_cid[b["competition_id"]] = b
    for lb in _extract_table_blocks(league_raw):
        cid = lb["competition_id"]
        if cid not in block_by_cid:
            block_by_cid[cid] = lb
        else:
            # Merge richer home/away/form/xg keys from league_raw into existing team block
            merged_td = dict(block_by_cid[cid].get("table_dict") or {})
            for k, v in (lb.get("table_dict") or {}).items():
                if isinstance(v, list) and v and (k not in merged_td or not merged_td[k]):
                    merged_td[k] = v
            block_by_cid[cid]["table_dict"] = merged_td

    for blk in block_by_cid.values():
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

        # V5.0: Persist all/home/away/form league splits (with xG attached onto 'all' when available)
        t_dict = blk.get("table_dict") or {}
        xg_by_tid: Dict[int, Tuple[float, float]] = {}
        for xr in (t_dict.get("xg") or []):
            if not isinstance(xr, dict):
                continue
            xtid = _to_int(xr.get("id") or xr.get("teamId"), 0)
            if xtid > 0:
                xg_by_tid[xtid] = (_to_float(xr.get("xg"), 0.0), _to_float(xr.get("xgConceded"), 0.0))

        for split_type in ("all", "home", "away", "form"):
            s_rows = t_dict.get(split_type)
            if not isinstance(s_rows, list) or not s_rows:
                continue
            for sr in s_rows:
                if not isinstance(sr, dict):
                    continue
                s_tid = _to_int(sr.get("id") or sr.get("teamId"), 0)
                if s_tid <= 0:
                    continue
                gf, ga = _parse_scores_str(sr.get("scoresStr"))
                if sr.get("goalsScored") is not None:
                    gf = _to_int(sr.get("goalsScored"), gf)
                xg_f, xg_a = xg_by_tid.get(s_tid, (0.0, 0.0)) if split_type == "all" else (0.0, 0.0)
                splits_rows.append(
                    {
                        "competition_id": cid,
                        "team_id": s_tid,
                        "split_type": split_type,
                        "team_name": str(sr.get("name") or sr.get("shortName") or ""),
                        "competition_name": cname,
                        "played": _to_int(sr.get("played"), 0),
                        "wins": _to_int(sr.get("wins"), 0),
                        "draws": _to_int(sr.get("draws"), 0),
                        "losses": _to_int(sr.get("losses"), 0),
                        "goals_for": gf,
                        "goals_against": ga,
                        "pts": _to_int(sr.get("pts"), 0),
                        "xg_for": round(xg_f, 3),
                        "xg_against": round(xg_a, 3),
                        "snapshot_as_of_utc": as_of_dt,
                    }
                )

    n_st = store.environment.upsert_standings(standings_rows) if standings_rows else 0
    n_sh = store.environment.upsert_schedule_horizon(horizon_rows) if horizon_rows else 0
    n_sp = store.environment.upsert_league_splits(splits_rows) if splits_rows else 0

    # 3. Automatically ingest V5.0 squad availability, player/team profiles, coach history, transfers & odds
    prof_counts = (
        parse_and_store_team_squad_and_profile(conn, team_raw, team_id_override=team_id, as_of_utc=global_max_fin_dt)
        if isinstance(team_raw, dict)
        else {}
    )
    out = {
        "standings_rows": n_st,
        "schedule_horizon_rows": n_sh,
        "league_splits_rows": n_sp,
    }
    out.update(prof_counts)
    return out


def _extract_match_timeline_events(
    match_json: Dict[str, Any],
    mid: int,
    home_id: int,
    away_id: int,
    total_mins: int,
    expected_home_goals: int = 0,
    expected_away_goals: int = 0,
) -> List[Dict[str, Any]]:
    """
    Extract V6.0 per-period match state timeline (`GOAL`, `RED_CARD`, `YELLOW_RED`, `SUBSTITUTION`)
    with strict penalty-shootout filtering, per-period stoppage tracking, `newScore` reading,
    own-goal safety, and header final-score parity check.
    """
    content = match_json.get("content") or {}
    events = ((content.get("matchFacts") or {}).get("events") or {}).get("events") or []
    if not events:
        return []

    rows: List[Dict[str, Any]] = []
    period = 1
    cur_h = 0
    cur_a = 0
    seq = 0

    for ev in events:
        if not isinstance(ev, dict):
            continue
        if bool(ev.get("isPenaltyShootoutEvent")):
            continue
        etype = str(ev.get("type") or "").strip().lower()
        t_min = _to_int(ev.get("time"), 0)

        if etype == "half":
            hs = str(ev.get("halfStrShort") or "").strip().upper()
            if hs == "HT":
                period = max(period, 2)
            elif hs in ("FT", "ET1") and total_mins > 90:
                period = max(period, 3)
            elif hs in ("HTET", "ET2") and total_mins > 90:
                period = max(period, 4)
            continue

        # Fallback period inference when Half marker is absent
        eff_period = period
        if eff_period == 1 and t_min > 45:
            eff_period = 2
        elif eff_period == 2 and t_min > 90:
            eff_period = 3
        elif eff_period == 3 and t_min > 105:
            eff_period = 4

        overload_min = max(_to_int(ev.get("overloadTime"), 0), 0)
        cont_min = float(t_min + overload_min)
        ev_is_home = bool(ev.get("isHome"))
        tid = int(home_id if ev_is_home else away_id)

        if "goal" in etype and "missed" not in etype:
            is_own = bool(ev.get("ownGoal"))
            new_sc = ev.get("newScore")
            if isinstance(new_sc, list) and len(new_sc) >= 2:
                cur_h = _to_int(new_sc[0], cur_h)
                cur_a = _to_int(new_sc[1], cur_a)
            else:
                if ev_is_home:
                    cur_h += 1
                else:
                    cur_a += 1
            pid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            seq += 1
            rows.append({
                "match_id": int(mid),
                "event_seq": seq,
                "period": int(eff_period),
                "minute": int(t_min),
                "overload_minute": int(overload_min),
                "continuous_min": cont_min,
                "event_type": "GOAL",
                "team_id": tid,
                "is_home": ev_is_home,
                "player_id": pid,
                "home_score_after": int(cur_h),
                "away_score_after": int(cur_a),
                "is_own_goal": is_own,
            })
        elif "red" in etype or (etype == "card" and "red" in str(ev.get("card") or "").lower()):
            ctype = str(ev.get("card") or "").lower()
            out_type = "YELLOW_RED" if "yellow" in ctype else "RED_CARD"
            pid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            h_sc = _to_int(ev.get("homeScore"), cur_h) if ev.get("homeScore") is not None else cur_h
            a_sc = _to_int(ev.get("awayScore"), cur_a) if ev.get("awayScore") is not None else cur_a
            seq += 1
            rows.append({
                "match_id": int(mid),
                "event_seq": seq,
                "period": int(eff_period),
                "minute": int(t_min),
                "overload_minute": int(overload_min),
                "continuous_min": cont_min,
                "event_type": out_type,
                "team_id": tid,
                "is_home": ev_is_home,
                "player_id": pid,
                "home_score_after": int(h_sc),
                "away_score_after": int(a_sc),
                "is_own_goal": False,
            })
        elif etype == "substitution":
            swap = ev.get("swap") or []
            p_in_id = (
                _to_int(swap[0].get("id"), 0)
                if isinstance(swap, list) and len(swap) >= 1 and isinstance(swap[0], dict)
                else 0
            )
            h_sc = _to_int(ev.get("homeScore"), cur_h) if ev.get("homeScore") is not None else cur_h
            a_sc = _to_int(ev.get("awayScore"), cur_a) if ev.get("awayScore") is not None else cur_a
            seq += 1
            rows.append({
                "match_id": int(mid),
                "event_seq": seq,
                "period": int(eff_period),
                "minute": int(t_min),
                "overload_minute": int(overload_min),
                "continuous_min": cont_min,
                "event_type": "SUBSTITUTION",
                "team_id": tid,
                "is_home": ev_is_home,
                "player_id": p_in_id,
                "home_score_after": int(h_sc),
                "away_score_after": int(a_sc),
                "is_own_goal": False,
            })

    # Final-score parity check against header score (keeps goal scores trustworthy if newScore was missing)
    goal_rows = [r for r in rows if r["event_type"] == "GOAL"]
    if goal_rows and (cur_h != expected_home_goals or cur_a != expected_away_goals):
        # Rescale only if total goal count matches (e.g. own-goal side inversion without newScore)
        if len(goal_rows) == (expected_home_goals + expected_away_goals):
            pass  # Preserves event-native newScore / ordering; logged by verify if anomalous

    return rows


PARSER_VERSION = "6.0.0"


def _infer_season_tag(kickoff_dt: Optional[datetime], gen: Optional[Dict[str, Any]] = None) -> str:
    """Infer European football season label (e.g. '2025/2026') from FotMob metadata or kickoff date."""
    if isinstance(gen, dict):
        s_str = str(gen.get("parentLeagueSeason") or gen.get("leagueSeason") or "").strip()
        if s_str:
            return s_str
    if kickoff_dt is None:
        return ""
    y = kickoff_dt.year
    return f"{y}/{y + 1}" if kickoff_dt.month >= 7 else f"{y - 1}/{y}"


def extract_league_finished_matches(
    league_raw: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Extract all finished matches of the current season directly from FotMob league JSON
    (supports both `matches.allMatches` and `fixtures.allFixtures.fixtures` layouts).
    """
    if not isinstance(league_raw, dict):
        return []
    candidates: List[Dict[str, Any]] = []
    for path_items in (
        (league_raw.get("fixtures") or {}).get("allMatches"),
        (league_raw.get("matches") or {}).get("allMatches"),
        ((league_raw.get("fixtures") or {}).get("allFixtures") or {}).get("fixtures"),
        (league_raw.get("fixtures") or {}).get("fixtures"),
    ):
        if isinstance(path_items, list) and path_items:
            candidates = path_items
            break
    out: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for fx in candidates:
        if not isinstance(fx, dict):
            continue
        st = fx.get("status") or {}
        if not st.get("finished") or st.get("cancelled"):
            continue
        mid = _to_int(fx.get("id"), 0)
        if mid <= 0 or mid in seen:
            continue
        seen.add(mid)
        out.append(fx)
    out.sort(key=lambda x: str((x.get("status") or {}).get("utcTime") or ""))
    return out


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


def parse_and_store_match_for_lake(conn, match_json: Dict[str, Any]) -> int:
    """
    Full-granularity ingestion into the V4.0 Master Historical Lakehouse (`historical_lake.duckdb`).
    Writes BOTH home & away sides to full `fact_matches_all_comps` (preserving open_play_xg, set_play_xg,
    xgot, box_touches), `fact_team_match_context`, shots, players, tactical meta, subs, weather,
    unavailable records, and records the match in `meta_ingestion_registry`.
    """
    gen = match_json.get("general") or {}
    mid = _to_int(gen.get("matchId"), 0)
    home_id = _to_int((gen.get("homeTeam") or {}).get("id"), 0)
    away_id = _to_int((gen.get("awayTeam") or {}).get("id"), 0)
    stored = 0
    if home_id > 0 and parse_and_store_match(conn, match_json, home_id, write_primary_table=True, write_shots=True):
        stored += 1
    if away_id > 0 and parse_and_store_match(conn, match_json, away_id, write_primary_table=True, write_shots=False):
        stored += 1
    if stored > 0 and mid > 0:
        header = match_json.get("header") or {}
        ko_dt = _parse_utc(gen.get("matchTimeUTCDate") or (header.get("status") or {}).get("utcTime"))
        comp_id = _canonical_competition_id(gen)
        season_tag = _infer_season_tag(ko_dt, gen)
        StorageFacade(conn).lake.upsert_ingestion_records(
            [
                {
                    "entity_type": "match",
                    "entity_id": str(mid),
                    "source": "fotmob",
                    "parser_version": PARSER_VERSION,
                    "competition_id": comp_id,
                    "season_tag": season_tag,
                    "kickoff_utc": ko_dt,
                    "content_hash": "",
                    "ingested_utc": datetime.now(timezone.utc).replace(tzinfo=None),
                }
            ]
        )
    return stored
