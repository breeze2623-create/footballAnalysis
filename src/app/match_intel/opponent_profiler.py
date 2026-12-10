from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.math_utils import CHANNEL_KEYS, CHANNEL_ZH_MAP, compute_five_channels_from_shots
from src.storage.repositories import StorageFacade


def _select_best_opponent_source(
    opp_id: Optional[int],
    team_conn,
    corpus_conn=None,
    opponent_conn=None,
    limit: int = 8,
    before_utc: Optional[datetime] = None,
) -> Tuple[Optional[Any], str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Pick the richest available local DuckDB source for opponent recent contexts, players, and unavailable list.
    Strictly filters `kickoff_utc < before_utc` when provided to guarantee zero future leakage.
    """
    if not opp_id or int(opp_id) <= 0:
        return None, "none", pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    oid = int(opp_id)
    candidates: List[Tuple[str, Any]] = []
    if opponent_conn is not None:
        candidates.append(("opponent_db", opponent_conn))
    if corpus_conn is not None:
        candidates.append(("league_corpus_db", corpus_conn))
    if team_conn is not None:
        candidates.append(("team_db", team_conn))

    best = (None, "none", pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    best_score = -1

    for src_name, conn in candidates:
        try:
            st = StorageFacade(conn)
            df_ctx = st.matches.get_team_recent_contexts(oid, limit=limit, before_utc=before_utc)
            if df_ctx.empty:
                continue
            df_pl = st.players.get_recent_team_players(oid, limit_matches=limit, before_utc=before_utc)
            df_un = st.players.get_latest_unavailable(oid, before_utc=before_utc)
            # Prefer more matches, and tie-break by having primary-table richness (open_play/shots) & players
            has_primary_cols = 1 if "open_play_xg_for" in df_ctx.columns else 0
            score = len(df_ctx) * 100 + (30 if not df_pl.empty else 0) + has_primary_cols * 15
            if score > best_score:
                best_score = score
                best = (conn, src_name, df_ctx, df_pl, df_un)
        except Exception:
            continue
    return best


def _derive_opponent_style_tags(metrics: Dict[str, Any], opp_baseline: Optional[Dict[str, Any]]) -> List[str]:
    tags: List[str] = []
    poss = metrics.get("avg_possession_pct")
    tilt = metrics.get("avg_half_pitch_tilt")
    ppda = metrics.get("avg_proxy_ppda")
    npxg_f = metrics.get("avg_npxg_for")
    npxg_a = metrics.get("avg_npxg_against")
    sp_f = metrics.get("avg_set_play_xg_for")

    if poss is not None:
        if poss >= 56.0:
            tags.append("高控球阵地主导")
        elif poss <= 44.0:
            tags.append("让渡球权·快速反击")
    if tilt is not None:
        if tilt >= 0.56:
            tags.append("半场强压制")
        elif tilt <= 0.44:
            tags.append("低位紧凑收口")
    if ppda is not None:
        if ppda <= 9.0 and (tilt is None or tilt >= 0.44):
            tags.append("前场高压逼抢")
        elif ppda <= 9.0 and tilt is not None and tilt < 0.44:
            tags.append("低位落位·局部凶狠围抢")
        elif ppda >= 13.5:
            tags.append("中低位保守落位")
    if npxg_f is not None and npxg_f >= 1.55:
        tags.append("进攻火力凶猛")
    if npxg_a is not None:
        if npxg_a <= 0.95:
            tags.append("防线结构严密")
        elif npxg_a >= 1.45:
            tags.append("防线身后存漏洞")
    if sp_f is not None and sp_f >= 0.40:
        tags.append("定位球强威胁")

    if not tags and isinstance(opp_baseline, dict):
        xgf = float(opp_baseline.get("xg_for", 1.32))
        xga = float(opp_baseline.get("xg_against", 1.32))
        if xgf >= 1.55:
            tags.append("强攻型基准画像")
        elif xgf <= 1.05:
            tags.append("进攻产出偏弱")
        if xga <= 1.05:
            tags.append("稳守型基准画像")
        elif xga >= 1.50:
            tags.append("防守失位偏高")
    return tags or ["均衡务实型打法"]


def _summarize_opponent_players(
    df_pl: pd.DataFrame,
    unavail_pids: Optional[set[int]] = None,
) -> Dict[str, Any]:
    if df_pl.empty:
        return {
            "available": False,
            "primary_formation": None,
            "formations_used": [],
            "top_attackers": [],
            "top_creators": [],
            "defensive_anchors": [],
            "goalkeeper": None,
        }

    excl_pids = set(unavail_pids or set())
    # Formation distribution from starters
    starters = df_pl[df_pl["is_starter"] == True]  # noqa: E712
    f_list = [str(f).strip() for f in starters["formation"].dropna().tolist() if str(f).strip()]
    f_counts = Counter(f_list)
    primary_form = f_counts.most_common(1)[0][0] if f_counts else None
    formations_used = [{"formation": k, "matches": round(v / 11.0, 1)} for k, v in f_counts.most_common(3)]

    played = df_pl[df_pl["minutes_played"] > 0].copy()
    if played.empty:
        return {
            "available": False,
            "primary_formation": primary_form,
            "formations_used": formations_used,
            "top_attackers": [],
            "top_creators": [],
            "defensive_anchors": [],
            "goalkeeper": None,
        }

    records: List[Dict[str, Any]] = []
    for pid, grp in played.groupby("player_id"):
        mins = int(grp["minutes_played"].sum())
        if mins < 45:
            continue
        p90 = mins / 90.0
        name = str(grp["player_name"].iloc[-1])
        line = str(grp["position_line"].mode().iloc[0]) if not grp["position_line"].mode().empty else "MID"
        role_vals = [str(r) for r in grp["tactical_role"].dropna() if str(r).strip()]
        role = Counter(role_vals).most_common(1)[0][0] if role_vals else line
        ratings = grp[grp["rating"] > 0]["rating"]
        avg_r = round(float(ratings.mean()), 2) if not ratings.empty else 0.0
        xg_tot = float(grp["xg"].sum())
        xa_tot = float(grp["xa"].sum())
        goals = int(grp["goals"].sum())
        assists = int(grp["assists"].sum())
        ch_tot = int(grp["chances_created"].sum())
        def_tot = int(grp["tackles_won"].sum() + grp["interceptions"].sum() + grp["blocks"].sum())
        du_w = int(grp["duels_won"].sum())
        du_t = max(int(grp["duels_total"].sum()), 1)
        gp_tot = float(grp["goals_prevented"].sum())
        saves_tot = int(grp["saves"].sum())
        records.append({
            "player_id": int(pid),
            "player_name": name,
            "line": line,
            "tactical_role": role,
            "age": int(grp["age"].max()) if "age" in grp.columns else 0,
            "matches": int(grp["match_id"].nunique()),
            "mins": mins,
            "avg_rating": avg_r,
            "goals": goals,
            "assists": assists,
            "xg_p90": round(xg_tot / p90, 2),
            "xa_p90": round(xa_tot / p90, 2),
            "gi_xg_p90": round((xg_tot + xa_tot) / p90, 2),
            "chances_created_p90": round(ch_tot / p90, 2),
            "def_actions_p90": round(def_tot / p90, 2),
            "duel_win_pct": round(100.0 * du_w / du_t, 1) if int(grp["duels_total"].sum()) > 0 else None,
            "goals_prevented": round(gp_tot, 2),
            "saves": saves_tot,
            "is_unavailable": bool(int(pid) in excl_pids),
        })

    outfield_all = [r for r in records if r["line"] != "GK"]
    gks_all = [r for r in records if r["line"] == "GK"]

    # Prefer available players with >=180m sample (fallback >=90m, then all available, then full pool)
    def _filter_reliable(pool: List[Dict[str, Any]], min_count: int = 2) -> List[Dict[str, Any]]:
        avail_pool = [r for r in pool if not r.get("is_unavailable")]
        base = avail_pool if len(avail_pool) >= min_count else pool
        hi = [r for r in base if int(r["mins"]) >= 180]
        if len(hi) >= min_count:
            return hi
        mid = [r for r in base if int(r["mins"]) >= 90]
        if len(mid) >= min_count:
            return mid
        return base

    outfield = _filter_reliable(outfield_all, min_count=3)
    def_pool = _filter_reliable([r for r in outfield_all if r["line"] in ("DEF", "MID")], min_count=2)
    gks_avail = [r for r in gks_all if not r.get("is_unavailable")]
    gks = gks_avail if gks_avail else gks_all

    att_candidates = [
        r for r in outfield
        if r["line"] != "DEF" and not (r["def_actions_p90"] >= 4.0 and r["goals"] == 0 and r["xg_p90"] < 0.15)
    ]
    att_pool = att_candidates if len(att_candidates) >= 2 else outfield
    top_attackers = sorted(att_pool, key=lambda x: (-x["xg_p90"], -x["goals"], -x["avg_rating"]))[:4]
    top_creators = sorted(outfield, key=lambda x: (-(x["xa_p90"] + 0.15 * x["chances_created_p90"]), -x["assists"], -x["avg_rating"]))[:4]
    defensive_anchors = sorted(def_pool, key=lambda x: (-(x["def_actions_p90"] + 0.3 * x["avg_rating"]), -x["mins"]))[:3]
    main_gk = sorted(gks, key=lambda x: (-x["mins"], -x["avg_rating"]))[0] if gks else None

    return {
        "available": True,
        "primary_formation": primary_form,
        "formations_used": formations_used,
        "top_attackers": top_attackers,
        "top_creators": top_creators,
        "defensive_anchors": defensive_anchors,
        "goalkeeper": main_gk,
    }


def build_opponent_profile(
    opp_id: Optional[int],
    opp_name: str,
    opp_baseline: Optional[Dict[str, Any]],
    team_conn,
    our_team_id: int,
    corpus_conn=None,
    opponent_conn=None,
    cutoff_utc: Optional[datetime] = None,
    limit: int = 8,
    auto_fetch_meta: Optional[Dict[str, Any]] = None,
    is_live_preview: bool = False,
    ref_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Build bidirectional Opponent Tactical & Personnel Profile.
    - Tier FULL_BIDIRECTIONAL (>=3 recent matches with player stats)
    - Tier PARTIAL_LOCAL (1-2 recent matches locally)
    - Tier BASELINE_FALLBACK (0 fine-grained matches -> explicit baseline-only notice, ZERO fabrication)
    """
    src_conn, src_name, df_ctx, df_pl, df_un = _select_best_opponent_source(
        opp_id,
        team_conn=team_conn,
        corpus_conn=corpus_conn,
        opponent_conn=opponent_conn,
        limit=limit,
        before_utc=cutoff_utc,
    )

    # Resolve opponent live / causal unavailable players BEFORE picking key threats
    unavailable_list: List[Dict[str, Any]] = []
    seen_un_pids: set[int] = set()
    include_live_opp_squad = bool(is_live_preview or cutoff_utc is None)
    eff_ref_utc = ref_utc or cutoff_utc
    if src_conn is not None and opp_id and int(opp_id) > 0:
        try:
            eff_avail = StorageFacade(src_conn).players.get_effective_availability(
                int(opp_id),
                before_utc=None if include_live_opp_squad else cutoff_utc,
                include_live_squad=include_live_opp_squad,
                ref_utc=eff_ref_utc,
            )
            for pid_k, info in sorted(eff_avail.items(), key=lambda kv: str(kv[1].get("player_name") or "")):
                if not info.get("is_hard_excluded"):
                    continue
                seen_un_pids.add(int(pid_k))
                unavailable_list.append({
                    "player_id": int(pid_k),
                    "player_name": str(info.get("player_name") or f"player_{pid_k}"),
                    "age": 0,
                    "type": str(info.get("status") or "UNAVAILABLE_INJURED"),
                    "expected_return": str(info.get("expected_return") or ""),
                    "sources": list(info.get("sources") or []),
                })
        except Exception:
            pass
    if not df_un.empty:
        for _, u in df_un.iterrows():
            upid = int(u["player_id"])
            if upid in seen_un_pids:
                continue
            seen_un_pids.add(upid)
            unavailable_list.append({
                "player_id": upid,
                "player_name": str(u["player_name"]),
                "age": int(u["age"]) if pd.notna(u["age"]) else 0,
                "type": str(u["unavail_type"] or "injury"),
                "expected_return": str(u["expected_return"] or ""),
            })

    # Head-to-head history from main team DB (strictly before cutoff_utc)
    h2h_rows: List[Dict[str, Any]] = []
    if opp_id and int(opp_id) > 0:
        try:
            df_h2h = StorageFacade(team_conn).matches.get_head_to_head(our_team_id, int(opp_id), before_utc=cutoff_utc)
            for _, r in df_h2h.iterrows():
                ko = r["kickoff_utc"].to_pydatetime().strftime("%Y-%m-%d") if pd.notna(r["kickoff_utc"]) else ""
                h2h_rows.append({
                    "match_id": int(r["match_id"]),
                    "date": ko,
                    "competition": str(r["competition"]),
                    "venue": "主场" if bool(r["is_home"]) else "客场",
                    "score": f"{int(r['goals_for'])}-{int(r['goals_against'])}",
                    "npxg_for": round(float(r["npxg_for"]), 2),
                    "npxg_against": round(float(r["npxg_against"]), 2),
                })
        except Exception:
            pass

    n_matches = int(len(df_ctx))
    player_summary = _summarize_opponent_players(df_pl, unavail_pids=seen_un_pids)

    if n_matches >= 3 and player_summary["available"]:
        tier = "FULL_BIDIRECTIONAL"
        tier_label = f"结合对手近 {n_matches} 场实测比赛数据"
    elif n_matches >= 1:
        tier = "PARTIAL_LOCAL"
        tier_label = f"参考对手近 {n_matches} 场有限实测样本"
    else:
        tier = "BASELINE_FALLBACK"
        tier_label = "暂缺对手近期细粒度实测数据，仅依据联赛攻防基准推演（不编造阵型与球员）"

    metrics: Dict[str, Any] = {}
    recent_matches: List[Dict[str, Any]] = []
    record = {"wins": 0, "draws": 0, "losses": 0, "goals_for": 0, "goals_against": 0, "form_string": ""}
    opp_channels: Optional[Dict[str, Any]] = None

    if n_matches > 0:
        valid_ctx = df_ctx[df_ctx["imputed_flag"] == 0] if "imputed_flag" in df_ctx.columns else df_ctx
        if valid_ctx.empty:
            valid_ctx = df_ctx

        tilts = valid_ctx["opp_half_passes_for"] / (valid_ctx["opp_half_passes_for"] + valid_ctx["opp_half_passes_against"]).clip(lower=1)
        ppdas = valid_ctx["own_half_passes_against"] / valid_ctx["def_actions_for"].clip(lower=1)
        metrics = {
            "sample_matches": int(len(df_ctx)),
            "valid_xg_matches": int(len(valid_ctx)),
            "avg_npxg_for": round(float(valid_ctx["npxg_for"].mean()), 2),
            "avg_npxg_against": round(float(valid_ctx["npxg_against"].mean()), 2),
            "avg_net_npxg": round(float((valid_ctx["npxg_for"] - valid_ctx["npxg_against"]).mean()), 2),
            "avg_possession_pct": round(float(valid_ctx["possession_pct"].mean()), 1),
            "avg_half_pitch_tilt": round(float(tilts.mean()), 3),
            "avg_proxy_ppda": round(float(ppdas.mean()), 2),
            "avg_duels_density": round(float(valid_ctx["total_duels_density"].mean()), 1),
        }
        if "open_play_xg_for" in valid_ctx.columns:
            metrics["avg_open_play_xg_for"] = round(float(valid_ctx["open_play_xg_for"].mean()), 2)
            metrics["avg_set_play_xg_for"] = round(float(valid_ctx["set_play_xg_for"].mean()), 2)
            metrics["avg_set_play_xg_against"] = round(float(valid_ctx["set_play_xg_against"].mean()), 2)
            metrics["avg_finishing_edge"] = round(float((valid_ctx["xgot_for"] - valid_ctx["xg_for"]).mean()), 2)
            metrics["avg_gk_goals_prevented"] = round(float((valid_ctx["xgot_against"] - valid_ctx["goals_against"]).mean()), 2)

        form_chars: List[str] = []
        for _, r in df_ctx.iterrows():
            gf, ga = int(r["goals_for"]), int(r["goals_against"])
            record["goals_for"] += gf
            record["goals_against"] += ga
            if gf > ga:
                record["wins"] += 1
                res_c = "W"
            elif gf == ga:
                record["draws"] += 1
                res_c = "D"
            else:
                record["losses"] += 1
                res_c = "L"
            form_chars.append(res_c)
            ko_str = r["kickoff_utc"].to_pydatetime().strftime("%Y-%m-%d") if pd.notna(r["kickoff_utc"]) else ""
            recent_matches.append({
                "match_id": int(r["match_id"]),
                "date": ko_str,
                "competition": str(r["competition"]),
                "opponent": str(r["opponent_name"]),
                "venue": "主" if bool(r["is_home"]) else "客",
                "score": f"{gf}-{ga}",
                "result": res_c,
                "npxg_for": round(float(r["npxg_for"]), 2),
                "npxg_against": round(float(r["npxg_against"]), 2),
                "possession_pct": round(float(r["possession_pct"]), 1),
            })
        record["form_string"] = "".join(form_chars[-5:])

        # Opponent 5-channel spatial profile if shot events exist in src_conn
        if src_conn is not None and opp_id:
            try:
                st_src = StorageFacade(src_conn)
                df_opp_shots = (
                    st_src.matches.get_team_shots_before(int(opp_id), cutoff_utc)
                    if cutoff_utc is not None
                    else st_src.matches.get_team_shots(int(opp_id))
                )
                if not df_opp_shots.empty:
                    ch_raw = compute_five_channels_from_shots(df_opp_shots, int(opp_id), only_11v11=True)
                    best_att = max(CHANNEL_KEYS, key=lambda k: ch_raw[k]["npxg_for"])
                    worst_def = max(CHANNEL_KEYS, key=lambda k: ch_raw[k]["npxg_against"])
                    opp_channels = {
                        "channels": ch_raw,
                        "strongest_attack_channel": best_att,
                        "strongest_attack_zh": CHANNEL_ZH_MAP[best_att],
                        "leakiest_defense_channel": worst_def,
                        "leakiest_defense_zh": CHANNEL_ZH_MAP[worst_def],
                    }
            except Exception:
                opp_channels = None

    style_tags = _derive_opponent_style_tags(metrics, opp_baseline)

    return {
        "opponent_id": int(opp_id) if opp_id else None,
        "opponent_name": opp_name,
        "data_tier": tier,
        "data_tier_label": tier_label,
        "matches_analyzed": n_matches,
        "source_db": src_name,
        "auto_fetch_meta": auto_fetch_meta,
        "baseline": opp_baseline,
        "primary_formation": player_summary["primary_formation"],
        "formations_used": player_summary["formations_used"],
        "style_tags": style_tags,
        "recent_record": record,
        "recent_matches": recent_matches,
        "tactical_metrics": metrics,
        "five_channels": opp_channels,
        "key_players": {
            "available": player_summary["available"],
            "top_attackers": player_summary["top_attackers"],
            "top_creators": player_summary["top_creators"],
            "defensive_anchors": player_summary["defensive_anchors"],
            "goalkeeper": player_summary["goalkeeper"],
        },
        "unavailable_players": unavailable_list,
        "head_to_head": h2h_rows,
    }
