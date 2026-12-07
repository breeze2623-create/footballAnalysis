import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from src.db import upsert_row

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"-?\d+(\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else default

def _to_int(val: Any, default: int = 0) -> int:
    return int(round(_to_float(val, float(default))))

def _parse_ratio(val: Any) -> Tuple[int, int]:
    """解析类似 '28/34 (82%)' 或 {'value': 28, 'total': 34} 的字段 -> (28, 34)"""
    if val is None:
        return 0, 0
    if isinstance(val, dict):
        if "total" in val and val.get("total") is not None:
            return _to_int(val.get("value"), 0), _to_int(val.get("total"), 0)
        val = val.get("value")
        if val is None:
            return 0, 0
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

class FotMobFetcher:
    """
    2026.12 反爬适配：单一 Playwright 浏览器会话上下文复用，
    通过网络响应拦截 + __NEXT_DATA__ 双通道绕过直接请求 API 触发的 401 x-mas-rejected。
    """
    def __init__(self, headless: bool = True):
        self.headless = headless
        self._pw = None
        self._browser = None
        self._context = None

    def __enter__(self):
        # Imported here so that the match parsers in this module load without a browser driver installed.
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        self._context = self._browser.new_context(
            locale="en-US",
            viewport={"width": 1366, "height": 900},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def _polite_sleep(self):
        time.sleep(random.uniform(1.1, 2.2))

    def _fetch_page_json(self, url: str, api_keywords: List[str], next_data_fn=None) -> Optional[Dict[str, Any]]:
        captured: Dict[str, Any] = {}
        page = self._context.new_page()
        def on_resp(r):
            if r.status == 200 and any(kw in r.url for kw in api_keywords):
                try:
                    j = r.json()
                    if isinstance(j, dict) and len(j) > 2:
                        captured["api"] = j
                except Exception:
                    pass
        page.on("response", on_resp)
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            deadline = time.time() + 15.0
            while "api" not in captured and time.time() < deadline:
                page.wait_for_timeout(300)
            if "api" not in captured:
                nd = page.evaluate("() => window.__NEXT_DATA__?.props?.pageProps || null")
                if nd:
                    captured["api"] = next_data_fn(nd) if next_data_fn else nd
        except Exception as e:
            print(f"[抓取异常] {url} -> {e}")
        finally:
            page.close()
        self._polite_sleep()
        return captured.get("api")

    def fetch_team_overview(self, team_id: int, slug: str = "team") -> Dict[str, Any]:
        url = f"https://www.fotmob.com/teams/{team_id}/fixtures/{slug}"
        raw = self._fetch_page_json(
            url,
            api_keywords=["/api/teams", "/api/data/teams"],
            next_data_fn=lambda nd: nd.get("fallback", {}).get(f"team-{team_id}") or nd,
        )
        if not raw:
            raise RuntimeError(f"熔断触发：无法获取球队 {team_id} 赛程数据。")
        (RAW_DIR / f"team_{team_id}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return raw

    def fetch_league_table(self, league_id: int, slug: str) -> Optional[Dict[str, Any]]:
        url = f"https://www.fotmob.com/leagues/{league_id}/table/{slug}"
        raw = self._fetch_page_json(
            url,
            api_keywords=["/api/leagues", "/api/data/leagues", "/api/tltable"],
            next_data_fn=lambda nd: nd.get("fallback", {}).get(f"league-{league_id}") or nd,
        )
        if raw:
            (RAW_DIR / f"league_{league_id}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return raw

    def fetch_match_details(self, match_id: int, page_url: Optional[str] = None, force: bool = False) -> Optional[Dict[str, Any]]:
        cache = RAW_DIR / f"match_{match_id}.json"
        if cache.exists() and not force:
            return json.loads(cache.read_text(encoding="utf-8"))

        url = f"https://www.fotmob.com{page_url}" if page_url and page_url.startswith("/") else f"https://www.fotmob.com/matches/{match_id}"
        data = self._fetch_page_json(
            url,
            api_keywords=["matchDetails"],
            next_data_fn=lambda nd: nd if nd.get("general") else None,
        )
        # 静默失败熔断器
        if not data or not data.get("general") or not data.get("header"):
            print(f"[熔断跳过] match_id={match_id} 返回空壳或残缺 JSON")
            return None
        cache.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data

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

    # 兼容不同嵌套结构的 table 列表（优先找 xg 表，回退常规表用 goals 近似）
    tables = league_raw.get("table", [])
    rows_found: List[Dict[str, Any]] = []
    if isinstance(tables, list) and tables:
        t0 = tables[0].get("data", {})
        t_dict = t0.get("table", {}) if isinstance(t0, dict) else {}
        rows_found = t_dict.get("xg") or t_dict.get("all") or []

    count = 0
    for r in rows_found:
        tid = _to_int(r.get("id"), 0)
        if tid <= 0:
            continue
        played = max(_to_int(r.get("played"), 0), 0)
        xg_f = _to_float(r.get("xg"), -1.0)
        xg_a = _to_float(r.get("xgConceded"), -1.0)
        if xg_f < 0 or xg_a < 0:
            # 回退：从 scoresStr ('24-12') 取进球近似
            sc = str(r.get("scoresStr", "0-0")).split("-")
            xg_f = _to_float(sc[0], played * p_for) if len(sc) == 2 else played * p_for
            xg_a = _to_float(sc[1], played * p_ag) if len(sc) == 2 else played * p_ag
        sm_for = (xg_f + k * p_for) / (played + k)
        sm_ag = (xg_a + k * p_ag) / (played + k)
        upsert_row(conn, "dim_opponent_baselines", {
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
        count += 1
    return count

def _flatten_team_stats(match_json: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    out: Dict[str, Tuple[Any, Any]] = {}
    periods = match_json.get("content", {}).get("stats", {}).get("Periods", {})
    for group in periods.get("All", {}).get("stats", []):
        for item in group.get("stats", []):
            vals = item.get("stats")
            if isinstance(vals, list) and len(vals) == 2 and (vals[0] is not None or vals[1] is not None):
                for k in (item.get("key"), item.get("title")):
                    if k:
                        out[str(k).strip().lower()] = (vals[0], vals[1])
    return out

def _pick(smap: Dict[str, Tuple[Any, Any]], keys: List[str], idx: int) -> Any:
    for k in keys:
        if k.lower() in smap:
            return smap[k.lower()][idx]
    return None

def _extract_squad_and_subs(match_json: Dict[str, Any], target_team_id: int, is_home: bool, total_mins: int):
    """提取真实大名单（含未出场替补）与精确 sub_on_min / sub_off_min"""
    lineup = match_json.get("content", {}).get("lineup", {}) or {}
    team_side = lineup.get("homeTeam" if is_home else "awayTeam") or {}
    starters_map: Dict[int, Dict[str, Any]] = {}
    subs_map: Dict[int, Dict[str, Any]] = {}

    for p in team_side.get("starters", []) or []:
        pid = _to_int(p.get("id"), 0)
        if pid > 0:
            starters_map[pid] = {
                "name": str(p.get("name", "")),
                "pos_id": _to_int(p.get("positionId"), 0),
                "usual_pos": p.get("usualPlayingPositionId"),
            }
    for p in team_side.get("subs", []) or []:
        pid = _to_int(p.get("id"), 0)
        if pid > 0:
            subs_map[pid] = {
                "name": str(p.get("name", "")),
                "pos_id": _to_int(p.get("positionId"), 0),
                "usual_pos": p.get("usualPlayingPositionId"),
            }

    sub_on: Dict[int, int] = {pid: 0 for pid in starters_map}
    sub_off: Dict[int, int] = {pid: total_mins for pid in starters_map}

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
                    sub_off[p_out] = t_min
    return starters_map, subs_map, sub_on, sub_off

def _map_pos_line(is_gk: bool, pos_id: int, usual_pos: Optional[int] = None) -> str:
    if is_gk or pos_id == 11:
        return "GK"
    if usual_pos is not None:
        u = _to_int(usual_pos, -1)
        if u == 0:
            return "GK"
        if u == 1:
            return "DEF"
        if u == 3:
            return "FWD"
        if u == 2:
            return "MID"
    if pos_id in (32, 33, 34, 35, 36, 37, 38, 51, 59):
        return "DEF"
    if pos_id >= 80:
        return "FWD"
    return "MID"

def _pget(flat_p: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        v = flat_p.get(k.lower())
        if v is not None:
            return v
    return None

def _pstat_val(val: Any) -> Any:
    if isinstance(val, dict):
        return val.get("value")
    return val

def parse_and_store_match(conn, match_json: Dict[str, Any], target_team_id: int) -> bool:
    gen = match_json["general"]
    hdr = match_json["header"]
    mid = int(gen["matchId"])
    home_id = int(gen["homeTeam"]["id"])
    away_id = int(gen["awayTeam"]["id"])
    is_home = (home_id == target_team_id)
    idx_for, idx_ag = (0, 1) if is_home else (1, 0)
    opp_id = away_id if is_home else home_id
    opp_name = str(gen["awayTeam"]["name"] if is_home else gen["homeTeam"]["name"])

    kickoff_dt = _parse_utc(gen.get("matchTimeUTCDate") or hdr.get("status", {}).get("utcTime"))
    if not kickoff_dt:
        return False

    teams_hdr = hdr.get("teams", [{}, {}])
    goals_for = _to_int(teams_hdr[idx_for].get("score"), 0)
    goals_ag = _to_int(teams_hdr[idx_ag].get("score"), 0)
    reason = str(hdr.get("status", {}).get("reason", {}).get("short", "")).upper()
    is_et = ("AET" in reason) or ("PEN" in reason)
    total_mins = 120 if is_et else 90

    # 进球与红黄牌时间轴
    events = match_json.get("content", {}).get("matchFacts", {}).get("events", {}).get("events", []) or []
    red_for, red_ag = 0, 0
    goal_timeline: List[Tuple[int, int]] = []
    red_times: List[int] = []
    player_yellows: Dict[int, int] = {}
    player_reds: Dict[int, int] = {}
    for ev in events:
        etype = str(ev.get("type", "")).lower()
        t_min = _to_int(ev.get("time"), 0)
        ev_for = (bool(ev.get("isHome")) == is_home)
        card_str = str(ev.get("card", "")).lower()
        if "goal" in etype and "missed" not in etype:
            goal_timeline.append((t_min, 1 if ev_for else -1))
        elif etype == "card" or "red" in etype:
            ev_pid = _to_int(ev.get("playerId") or (ev.get("player") or {}).get("id"), 0)
            if "red" in etype or "red" in card_str:
                rem = max(total_mins - t_min, 0)
                if ev_for:
                    red_for += rem
                    if ev_pid > 0:
                        player_reds[ev_pid] = player_reds.get(ev_pid, 0) + 1
                else:
                    red_ag += rem
                red_times.append(t_min)
            elif "yellow" in card_str and ev_for and ev_pid > 0:
                player_yellows[ev_pid] = player_yellows.get(ev_pid, 0) + 1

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

    upsert_row(conn, "fact_matches_all_comps", {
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

    # 射门事件级落盘（同时累计球员禁区内/外射门）
    first_red = min(red_times) if red_times else 999
    shots = match_json.get("content", {}).get("shotmap", {}).get("shots", []) or []
    player_shots_in_box: Dict[int, int] = {}
    player_shots_out_box: Dict[int, int] = {}
    for idx, sh in enumerate(shots):
        s_min = _to_int(sh.get("min"), 0)
        diff_now = sum(d for t, d in goal_timeline if t < s_min)
        sit = str(sh.get("situation", ""))
        sh_tid = _to_int(sh.get("teamId"), 0)
        sh_pid = _to_int(sh.get("playerId"), 0)
        if sh_tid == target_team_id and sh_pid > 0:
            if sh.get("isFromInsideBox"):
                player_shots_in_box[sh_pid] = player_shots_in_box.get(sh_pid, 0) + 1
            else:
                player_shots_out_box[sh_pid] = player_shots_out_box.get(sh_pid, 0) + 1
        upsert_row(conn, "fact_shot_events", {
            "shot_id": f"{mid}_{sh.get('id', idx)}", "match_id": mid,
            "team_id": sh_tid,
            "player_id": sh_pid,
            "player_name": str(sh.get("playerName", "")),
            "minute": s_min, "x": _to_float(sh.get("x")), "y": _to_float(sh.get("y")),
            "xg": _to_float(sh.get("expectedGoals")),
            "xgot": _to_float(sh.get("expectedGoalsOnTarget")),
            "is_goal": str(sh.get("eventType", "")).lower() == "goal",
            "is_penalty": "penalty" in sit.lower(),
            "situation": sit, "shot_type": str(sh.get("shotType", "")),
            "goal_diff_at_shot": diff_now, "is_11v11": s_min < first_red,
        })

    # 球员表（同时记录未出场大名单替补以计算真实出勤可用率）
    starters_map, subs_map, sub_on_map, sub_off_map = _extract_squad_and_subs(match_json, target_team_id, is_home, total_mins)
    pstats = match_json.get("content", {}).get("playerStats", {}) or {}
    stored_pids = set()

    for pid_str, pdata in pstats.items():
        if _to_int(pdata.get("teamId"), 0) != target_team_id:
            continue
        pid = _to_int(pid_str)
        flat_p: Dict[str, Any] = {}
        for sec in pdata.get("stats", []) or []:
            for k, v in (sec.get("stats") or {}).items():
                if isinstance(v, dict):
                    stat_obj = v.get("stat")
                    val = stat_obj if (isinstance(stat_obj, dict) and "total" in stat_obj) else (stat_obj.get("value") if isinstance(stat_obj, dict) else v)
                    flat_p[k.strip().lower()] = val
                    if v.get("key"):
                        flat_p[str(v["key"]).strip().lower()] = val
                else:
                    flat_p[k.strip().lower()] = v

        mins = _to_int(_pstat_val(_pget(flat_p, ["minutes played", "minutes_played"])), 0)
        is_starter = pid in starters_map or bool(pdata.get("isStarter", False))
        s_on = sub_on_map.get(pid, 0 if is_starter else max(total_mins - mins, 0))
        s_off = sub_off_map.get(pid, min(s_on + mins, total_mins))
        if mins == 0 and (s_off > s_on):
            mins = s_off - s_on

        p_acc, p_tot = _parse_ratio(_pget(flat_p, ["accurate passes", "accurate_passes"]))
        d_succ, d_att = _parse_ratio(_pget(flat_p, ["successful dribbles", "dribbles_succeeded"]))
        du_w, du_t = _parse_ratio(_pget(flat_p, ["ground duels won", "ground_duels_won"]))
        ae_w, ae_t = _parse_ratio(_pget(flat_p, ["aerial duels won", "aerials_won"]))
        lb_acc, _ = _parse_ratio(_pget(flat_p, ["accurate long balls", "long_balls_accurate"]))
        cr_acc, _ = _parse_ratio(_pget(flat_p, ["accurate crosses", "accurate_crosses"]))

        usual_pos = pdata.get("usualPosition")
        if usual_pos is None:
            usual_pos = (starters_map.get(pid) or subs_map.get(pid) or {}).get("usual_pos")

        raw_dist = _to_float(_pstat_val(_pget(flat_p, ["distance covered", "physical_metrics_distance_covered", "distance_covered"])), 0.0)
        dist_km = round(raw_dist / 1000.0, 3) if raw_dist > 100.0 else raw_dist

        upsert_row(conn, "fact_player_match", {
            "match_id": mid, "team_id": target_team_id, "player_id": pid,
            "player_name": str(pdata.get("name", "")),
            "position_line": _map_pos_line(bool(pdata.get("isGoalkeeper")), _to_int(pdata.get("positionId"), 0), usual_pos),
            "in_matchday_squad": True, "is_starter": is_starter,
            "minutes_played": mins, "sub_on_min": s_on, "sub_off_min": s_off,
            "rating": _to_float(_pstat_val(_pget(flat_p, ["fotmob rating", "rating_title"])), 0.0),
            "goals": _to_int(_pstat_val(_pget(flat_p, ["goals"]))),
            "assists": _to_int(_pstat_val(_pget(flat_p, ["assists"]))),
            "xg": _to_float(_pstat_val(_pget(flat_p, ["expected goals (xg)", "expected_goals"]))),
            "xgot": _to_float(_pstat_val(_pget(flat_p, ["expected goals on target (xgot)", "expected_goals_on_target_variant", "xg on target (xgot)"]))),
            "xa": _to_float(_pstat_val(_pget(flat_p, ["expected assists (xa)", "expected_assists"]))),
            "shots_in_box": player_shots_in_box.get(pid, _to_int(_pstat_val(_pget(flat_p, ["shots inside box", "shots_inside_box"])))),
            "shots_out_box": player_shots_out_box.get(pid, _to_int(_pstat_val(_pget(flat_p, ["shots outside box", "shots_outside_box"])))),
            "big_chances_missed": _to_int(_pstat_val(_pget(flat_p, ["big chances missed", "big_chance_missed_title"]))),
            "chances_created": _to_int(_pstat_val(_pget(flat_p, ["chances created", "chances_created"]))),
            "passes_accurate": p_acc, "passes_total": p_tot,
            "passes_final3rd": _to_int(_pstat_val(_pget(flat_p, ["passes into final third", "passes_into_final_third"]))),
            "line_breaking_passes": _to_int(_pstat_val(_pget(flat_p, ["line breaking passes", "line_breaking_passes", "line-breaking passes"]))),
            "long_balls_acc": lb_acc, "crosses_acc": cr_acc,
            "dribbles_succ": d_succ, "dribbles_att": d_att,
            "fouls_drawn": _to_int(_pstat_val(_pget(flat_p, ["was fouled", "was_fouled"]))),
            "possession_lost": _to_int(_pstat_val(_pget(flat_p, ["dispossessed"]))) + _to_int(_pstat_val(_pget(flat_p, ["possession lost"]))),
            "tackles_won": _to_int(_pstat_val(_pget(flat_p, ["tackles won", "tackles", "matchstats.headers.tackles"]))),
            "dribbled_past": _to_int(_pstat_val(_pget(flat_p, ["dribbled past", "dribbled_past"]))),
            "interceptions": _to_int(_pstat_val(_pget(flat_p, ["interceptions"]))),
            "blocks": _to_int(_pstat_val(_pget(flat_p, ["blocks", "shot_blocks"]))),
            "duels_won": du_w + ae_w, "duels_total": du_t + ae_t,
            "aerials_won": ae_w, "aerials_total": ae_t,
            "errors_led_shot": (
                _to_int(_pstat_val(_pget(flat_p, ["errors led to shot", "error led to shot", "errors_led_to_shot"])))
                + _to_int(_pstat_val(_pget(flat_p, ["error led to goal", "errors led to goal", "errors_led_to_goal"])))
            ),
            "yellow_cards": player_yellows.get(pid, _to_int(_pstat_val(_pget(flat_p, ["yellow cards", "yellow_cards"])))),
            "red_cards": player_reds.get(pid, _to_int(_pstat_val(_pget(flat_p, ["red cards", "red_cards"])))),
            "fouls_committed": _to_int(_pstat_val(_pget(flat_p, ["fouls committed", "fouls"]))),
            "saves": _to_int(_pstat_val(_pget(flat_p, ["saves"]))),
            "goals_prevented": _to_float(_pstat_val(_pget(flat_p, ["goals prevented", "goals_prevented"]))),
            "high_claims": _to_int(_pstat_val(_pget(flat_p, ["high claim", "keeper_high_claim"]))),
            "sweeper_actions": _to_int(_pstat_val(_pget(flat_p, ["acted as sweeper", "keeper_sweeper"]))),
            "distance_km": dist_km,
            "sprints": _to_int(_pstat_val(_pget(flat_p, ["number of sprints", "physical_metrics_number_of_sprints", "sprints"])), 0),
        })
        stored_pids.add(pid)

    # 补录未出场的替补席球员（用于精确计算健康大名单出勤可用率）
    for pid, info in subs_map.items():
        if pid not in stored_pids:
            upsert_row(conn, "fact_player_match", {
                "match_id": mid, "team_id": target_team_id, "player_id": pid,
                "player_name": info["name"], "position_line": _map_pos_line(False, info["pos_id"], info.get("usual_pos")),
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
            })
    return True
