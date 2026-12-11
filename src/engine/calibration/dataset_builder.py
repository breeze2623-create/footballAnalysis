from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging_setup import get_logger
from src.common.math_utils import clamp
from src.contracts.param_protocol import DatasetScopeSpec
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.engine.tactical.coach_profiler import formation_family
from src.storage.cache_store import FeatureCacheStore, TrainingSetCacheStore
from src.storage.repositories import StorageFacade

logger = get_logger("engine.calibration.dataset_builder")


def _extract_prior_gk_p90(
    gk_df: pd.DataFrame,
    team_id: int,
    cutoff_utc: pd.Timestamp,
) -> Optional[float]:
    if gk_df.empty:
        return None
    sub = gk_df[(gk_df["team_id"] == team_id) & (gk_df["kickoff_utc"] < cutoff_utc)]
    if sub.empty:
        return None
    # Use most recent starting GK's causal goals_prevented_p90
    last_pid = int(sub.iloc[-1]["player_id"])
    p_sub = sub[sub["player_id"] == last_pid]
    tot_mins = float(p_sub["minutes_played"].sum())
    if tot_mins < 90.0:
        return None
    return round(float(p_sub["goals_prevented"].sum()) / (tot_mins / 90.0), 4)


def build_causal_match_training_panel(
    conn,
    cfg: Dict[str, Any],
    scope: DatasetScopeSpec,
    training_cache: Optional[TrainingSetCacheStore] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build a strictly causal, zero-future-leakage match-level training panel from the persistent
    Master Historical Lakehouse (or corpus DB) for Engine 4 Stage A / B / C calibration.

    Every row represents a unique match from the home team's perspective with:
      - Strictly prior (< kickoff_utc) raw sums & counts for both home and away teams
        (allowing instant O(1) evaluation of different Bayesian `k` and `league_prior_npxg` inside Optuna!)
      - Strictly prior schedule fatigue features (rest_hours, rest_diff, prev_et, prev_red, prev_low_poss)
      - Strictly prior tactical 1D formation-family residual stats (raw_res_att, raw_res_def, n_fam)
      - Strictly prior finishing edge & starting GK goals_prevented_p90 for both sides
      - Ground-truth match outcomes (goals_for, goals_against, npxg_for, npxg_against, outcome W/D/L)

    Persisted to L3 Gold Parquet (`database/features/training_sets/`) keyed by DB content fingerprint
    so repeated Optuna trials and future re-runs reuse the exact causal panel with zero recomputation.
    """
    from src.engine.registry import get_default_engine_registry

    store = StorageFacade(conn)
    db_fp = store.fingerprint()
    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    panel_cache_name = f"match_causal_panel_v51_{ver_tag}"
    scope_tag = f"{scope.league_slug}_comp{int(scope.competition_only)}_season{int(scope.season_only)}"

    if training_cache is not None:
        cached = training_cache.load_dataframe(scope_tag, db_fp, panel_cache_name)
        if cached is not None and not cached.empty:
            return cached, {
                "cache_hit": True,
                "db_fingerprint": db_fp,
                "rows": int(len(cached)),
                "unique_matches": int(cached["match_id"].nunique()),
                "unique_teams": int(pd.concat([cached["home_team_id"], cached["away_team_id"]]).nunique()),
            }

    since_dt = datetime.fromisoformat(scope.season_start_utc) if scope.season_start_utc else None
    comp_name_hint = scope.league_slug.replace("-", " ") if scope.competition_only else None
    all_ctx = store.matches.get_all_valid_contexts(
        fallback_team_id=int(cfg.get("fotmob_team_id", 0)) or None,
        competition_id=scope.league_id if scope.competition_only else None,
        competition_name_like=comp_name_hint,
        since_utc=since_dt,
    )
    if all_ctx.empty:
        return pd.DataFrame(), {"cache_hit": False, "db_fingerprint": db_fp, "rows": 0, "unique_matches": 0}

    all_ctx["kickoff_utc"] = pd.to_datetime(all_ctx["kickoff_utc"]).dt.tz_localize(None)
    all_ctx = all_ctx.sort_values(["kickoff_utc", "match_id", "team_id"]).reset_index(drop=True)

    # Ensure full columns exist even on lightweight corpus DBs
    if "xgot_for" not in all_ctx.columns:
        all_ctx["xgot_for"] = all_ctx["xg_for"]
    if "xgot_against" not in all_ctx.columns:
        all_ctx["xgot_against"] = all_ctx["xg_against"]
    if "open_play_xg_for" not in all_ctx.columns:
        all_ctx["open_play_xg_for"] = all_ctx["npxg_for"] * 0.78
    if "set_play_xg_for" not in all_ctx.columns:
        all_ctx["set_play_xg_for"] = all_ctx["npxg_for"] * 0.22
    if "set_play_xg_against" not in all_ctx.columns:
        all_ctx["set_play_xg_against"] = all_ctx["npxg_against"] * 0.22

    # If season_only=True and multiple seasons exist in the lake, filter to the latest season_tag present
    if scope.season_only and "season_tag" in all_ctx.columns:
        non_empty_seasons = [str(s) for s in all_ctx["season_tag"].dropna().unique() if str(s).strip()]
        if len(non_empty_seasons) > 1:
            latest_season = sorted(non_empty_seasons)[-1]
            all_ctx = all_ctx[all_ctx["season_tag"].astype(str) == latest_season].copy()

    # Load all V5.0 domain tables via bulk StorageFacade queries (zero raw SQL, no N+1 loops)
    team_ids = sorted(int(t) for t in all_ctx["team_id"].dropna().unique())
    gk_frames: List[pd.DataFrame] = []
    for tid in team_ids:
        tp = store.players.get_team_appearances(tid, only_played=True)
        if not tp.empty:
            gks = tp[(tp["position_line"].astype(str).str.upper() == "GK") & (tp["is_starter"].astype(bool))]
            if not gks.empty:
                gk_frames.append(gks[["match_id", "team_id", "player_id", "minutes_played", "goals_prevented"]])

    # Bulk chronological tactical metadata (strictly sorted ASC to prevent DESC iloc[-1] bugs!)
    tact_all = store.tactical.get_all_tactical_meta()
    if not tact_all.empty:
        tact_all["kickoff_utc"] = pd.to_datetime(tact_all["kickoff_utc"]).dt.tz_localize(None)
        tact_all = tact_all.sort_values(["kickoff_utc", "match_id", "team_id"]).reset_index(drop=True)
        tact_all["opp_family"] = tact_all["opp_formation"].apply(formation_family)

    half_all = store.matches.get_all_half_stats()
    if not half_all.empty:
        half_all["kickoff_utc"] = pd.to_datetime(half_all["kickoff_utc"]).dt.tz_localize(None)
    half_by_team: Dict[int, pd.DataFrame] = (
        {int(t): g.sort_values("kickoff_utc").reset_index(drop=True) for t, g in half_all.groupby("team_id")}
        if not half_all.empty
        else {}
    )
    yellows_by_mid: Dict[int, float] = (
        {int(m): float(g["yellow_cards_for"].fillna(0).sum()) for m, g in half_all.groupby("match_id")}
        if (not half_all.empty and "yellow_cards_for" in half_all.columns)
        else {}
    )

    ref_venue_map = store.matches.get_referee_venue_map()
    pre_odds_map = store.matches.get_pre_odds_map()
    weather_map = store.matches.get_weather_map()

    # Build strictly causal per-team starter market value history & per-match referee history
    team_mv_hist: Dict[int, List[Tuple[pd.Timestamp, float]]] = {}
    ref_match_history: List[Tuple[pd.Timestamp, int, float, float]] = []
    seen_ref_mids: set[int] = set()
    for _, r_ctx in all_ctx.iterrows():
        c_mid = int(r_ctx["match_id"])
        c_tid = int(r_ctx["team_id"])
        c_ko = pd.Timestamp(r_ctx["kickoff_utc"])
        rv = ref_venue_map.get(c_mid)
        if rv:
            raw_mv = rv.get("total_starter_mv_home") if bool(r_ctx["is_home"]) else rv.get("total_starter_mv_away")
            mv_val = float(raw_mv or 0.0)
            if mv_val > 0.0:
                team_mv_hist.setdefault(c_tid, []).append((c_ko, mv_val))
            if c_mid not in seen_ref_mids:
                seen_ref_mids.add(c_mid)
                rid = int(rv.get("referee_id") or 0)
                pen_xg = max(float(r_ctx.get("xg_for", 0.0) or 0.0) - float(r_ctx.get("npxg_for", 0.0) or 0.0), 0.0) + max(
                    float(r_ctx.get("xg_against", 0.0) or 0.0) - float(r_ctx.get("npxg_against", 0.0) or 0.0), 0.0
                )
                est_pens = float(round(pen_xg / 0.78))
                est_yels = float(yellows_by_mid.get(c_mid, 4.0))
                if rid > 0:
                    ref_match_history.append((c_ko, rid, est_pens, est_yels))

    ref_hist_df = (
        pd.DataFrame(ref_match_history, columns=["kickoff_utc", "referee_id", "pens", "yellows"]).sort_values("kickoff_utc")
        if ref_match_history
        else pd.DataFrame(columns=["kickoff_utc", "referee_id", "pens", "yellows"])
    )

    # Build strictly causal unavailable counts per (match_id, team_id) from fact_player_unavailable
    _, df_unav_all, _ = store.players.get_unified_panel_tables()
    unav_counts_by_mt: Dict[Tuple[int, int], int] = {}
    if df_unav_all is not None and not df_unav_all.empty:
        for (u_mid, u_tid), grp in df_unav_all.groupby(["match_id", "team_id"]):
            unav_counts_by_mt[(int(u_mid), int(u_tid))] = int(grp["player_id"].nunique())

    gk_all = pd.concat(gk_frames, ignore_index=True) if gk_frames else pd.DataFrame()
    if not gk_all.empty:
        ko_map = all_ctx[["match_id", "team_id", "kickoff_utc"]].drop_duplicates()
        gk_all = gk_all.merge(ko_map, on=["match_id", "team_id"], how="inner").sort_values("kickoff_utc")

    # Pre-index per-team chronological match histories (strictly causal)
    team_hist: Dict[int, pd.DataFrame] = {
        int(tid): grp.sort_values("kickoff_utc").reset_index(drop=True)
        for tid, grp in all_ctx.groupby("team_id")
    }

    home_rows = all_ctx[all_ctx["is_home"].astype(bool)].copy()
    if home_rows.empty:
        home_rows = all_ctx.copy()

    def _ewma_mean(series: pd.Series, decay: float = 0.85) -> float:
        vals = series.to_numpy(dtype=float)
        if len(vals) == 0:
            return 1.32
        weights = np.array([decay ** (len(vals) - 1 - i) for i in range(len(vals))], dtype=float)
        return float(np.sum(vals * weights) / max(float(np.sum(weights)), 1e-6))

    def _prior_half_agg(q_tid: int, cutoff: pd.Timestamp) -> Tuple[float, float, float, float, float, float]:
        hdf = half_by_team.get(q_tid)
        if hdf is None or hdf.empty:
            return 0.0, 0.0, 0.5, 0.0, 0.0, 0.0
        sub = hdf[hdf["kickoff_utc"] < cutoff]
        if sub.empty:
            return 0.0, 0.0, 0.5, 0.0, 0.0, 0.0
        bc_for = float(sub["big_chances_for"].mean())
        bc_ag = float(sub["big_chances_against"].mean()) if "big_chances_against" in sub.columns else 0.0
        sib = float(sub["shots_in_box_for"].sum())
        sob = float(sub["shots_out_box_for"].sum())
        bshare = sib / max(sib + sob, 1.0)
        h2_sh_for = float((sub["h2_xg_for"] - sub["h1_xg_for"]).mean())
        h2_sh_ag = float((sub["h2_xg_against"] - sub["h1_xg_against"]).mean()) if "h2_xg_against" in sub.columns else 0.0
        late_m = float(sub["late_momentum_75_90"].mean())
        return (
            round(bc_for, 3),
            round(bc_ag, 3),
            round(bshare, 3),
            round(h2_sh_for, 3),
            round(h2_sh_ag, 3),
            round(late_m, 2),
        )

    def _prior_mv_mean(q_tid: int, cutoff: pd.Timestamp) -> float:
        items = [v for dt, v in team_mv_hist.get(q_tid, []) if dt < cutoff]
        return float(np.mean(items)) if items else 0.0

    def _causal_referee_rates(ref_id: int, cutoff: pd.Timestamp, k_r: float = 10.0) -> Tuple[float, float]:
        """Strictly causal expanding EB-shrunk referee penalty & yellow-card rates using ONLY matches < cutoff."""
        if ref_hist_df.empty:
            return 0.25, 4.20
        prior_all = ref_hist_df[ref_hist_df["kickoff_utc"] < cutoff]
        if prior_all.empty:
            return 0.25, 4.20
        lg_p = float(prior_all["pens"].mean())
        lg_y = float(prior_all["yellows"].mean())
        if ref_id <= 0:
            return round(lg_p, 3), round(lg_y, 3)
        sub_r = prior_all[prior_all["referee_id"] == int(ref_id)]
        n_r = float(len(sub_r))
        if n_r <= 0.0:
            return round(lg_p, 3), round(lg_y, 3)
        eb_p = (float(sub_r["pens"].sum()) + k_r * lg_p) / (n_r + k_r)
        eb_y = (float(sub_r["yellows"].sum()) + k_r * lg_y) / (n_r + k_r)
        return round(eb_p, 3), round(eb_y, 3)

    records: List[Dict[str, Any]] = []
    for _, row in home_rows.iterrows():
        mid = int(row["match_id"])
        hid = int(row["team_id"])
        aid = int(row["opponent_id"])
        ko_dt = pd.Timestamp(row["kickoff_utc"])

        h_prior = team_hist.get(hid, pd.DataFrame())
        h_prior = h_prior[h_prior["kickoff_utc"] < ko_dt] if not h_prior.empty else pd.DataFrame()
        a_prior = team_hist.get(aid, pd.DataFrame())
        a_prior = a_prior[a_prior["kickoff_utc"] < ko_dt] if not a_prior.empty else pd.DataFrame()

        n_h = int(len(h_prior))
        n_a = int(len(a_prior))
        if n_h < 2 or n_a < 2:
            continue

        # Schedule fatigue features strictly from prior match
        h_last = h_prior.iloc[-1]
        a_last = a_prior.iloc[-1]
        h_rest_h = float((ko_dt - pd.Timestamp(h_last["kickoff_utc"])).total_seconds() / 3600.0)
        a_rest_h = float((ko_dt - pd.Timestamp(a_last["kickoff_utc"])).total_seconds() / 3600.0)
        rest_diff_h = round(h_rest_h - a_rest_h, 2)

        h_prev_et = bool(h_last.get("is_extra_time", False))
        h_prev_red = int(h_last.get("red_card_mins_for", 0) or 0)
        h_prev_lposs = bool(float(h_last.get("possession_pct", 50.0) or 50.0) < 38.0)

        # Tier 1: Strictly causal EB-shrunk home-only vs away-only venue split deltas
        h_all_f = float(h_prior["npxg_for"].mean())
        h_all_a = float(h_prior["npxg_against"].mean())
        a_all_f = float(a_prior["npxg_for"].mean())
        a_all_a = float(a_prior["npxg_against"].mean())
        h_home_sub = h_prior[h_prior["is_home"].astype(bool)]
        a_away_sub = a_prior[~a_prior["is_home"].astype(bool)]
        hv_w = float(len(h_home_sub)) / (float(len(h_home_sub)) + 5.0) if not h_home_sub.empty else 0.0
        av_w = float(len(a_away_sub)) / (float(len(a_away_sub)) + 5.0) if not a_away_sub.empty else 0.0
        h_venue_f_delta = round(hv_w * (float(h_home_sub["npxg_for"].mean()) - h_all_f), 4) if not h_home_sub.empty else 0.0
        h_venue_a_delta = round(hv_w * (float(h_home_sub["npxg_against"].mean()) - h_all_a), 4) if not h_home_sub.empty else 0.0
        a_venue_f_delta = round(av_w * (float(a_away_sub["npxg_for"].mean()) - a_all_f), 4) if not a_away_sub.empty else 0.0
        a_venue_a_delta = round(av_w * (float(a_away_sub["npxg_against"].mean()) - a_all_a), 4) if not a_away_sub.empty else 0.0

        # Tier 1: Strictly causal prior unavailable count (from previous match strictly < ko_dt)
        h_unav_cnt = int(unav_counts_by_mt.get((int(h_last["match_id"]), hid), 0))
        a_unav_cnt = int(unav_counts_by_mt.get((int(a_last["match_id"]), aid), 0))

        # Prior finishing & GK stats
        h_fin_edge = float((h_prior["xgot_for"] - h_prior["xg_for"]).mean())
        a_fin_edge = float((a_prior["xgot_for"] - a_prior["xg_for"]).mean())
        h_gk_p90 = _extract_prior_gk_p90(gk_all, hid, ko_dt)
        a_gk_p90 = _extract_prior_gk_p90(gk_all, aid, ko_dt)
        h_gk_team_prev = float((h_prior["xgot_against"] - h_prior["goals_against"]).mean())
        a_gk_team_prev = float((a_prior["xgot_against"] - a_prior["goals_against"]).mean())

        # Tier 2: Half/momentum offensive & defensive chance quality strictly from prior matches
        h_bc, h_bc_ag, h_bsh, h_h2sh, h_h2sh_ag, h_lmom = _prior_half_agg(hid, ko_dt)
        a_bc, a_bc_ag, a_bsh, a_h2sh, a_h2sh_ag, a_lmom = _prior_half_agg(aid, ko_dt)

        # Tier 2: Strictly causal expanding EB-shrunk referee rates (< ko_dt) + prior starting-XI MV gap
        rv = ref_venue_map.get(mid) or {}
        ref_id_m = int(rv.get("referee_id") or 0)
        ref_pens, ref_yels = _causal_referee_rates(ref_id_m, ko_dt, k_r=10.0)
        h_mv_prior = _prior_mv_mean(hid, ko_dt)
        a_mv_prior = _prior_mv_mean(aid, ko_dt)
        mv_log_ratio = (
            round(float(np.log(max(h_mv_prior, 1e6) / max(a_mv_prior, 1e6))), 4)
            if (h_mv_prior > 0.0 and a_mv_prior > 0.0)
            else 0.0
        )

        # Tier 3: Pre-match weather (bulk map lookup, zero N+1)
        w_rec = weather_map.get(mid) or {}
        m_temp = float(w_rec.get("temperature") if w_rec.get("temperature") is not None else 15.0)
        m_prec = float(w_rec.get("precipitation") if w_rec.get("precipitation") is not None else 0.0)
        m_wind = float(w_rec.get("wind_speed") if w_rec.get("wind_speed") is not None else 0.0)

        # Independent benchmark-only pre-match implied odds (NEVER used as ML feature)
        od_rec = pre_odds_map.get(mid) or {}

        # Strictly causal 1D tactical residual stats: predict opponent formation family ONLY from opponent's prior 5 matches (< ko_dt)
        opp_fam = "unknown"
        if not tact_all.empty:
            a_t_prev = tact_all[(tact_all["team_id"] == aid) & (tact_all["kickoff_utc"] < ko_dt)].tail(5)
            if not a_t_prev.empty:
                fams = [formation_family(str(f or "")) for f in a_t_prev["formation"].tolist()]
                valid_fams = [f for f in fams if f in ("3-back", "4-back", "5-back")]
                if valid_fams:
                    counts: Dict[str, int] = {}
                    for fm in valid_fams:
                        counts[fm] = counts.get(fm, 0) + 1
                    latest_fm = valid_fams[-1]
                    opp_fam = max(counts.keys(), key=lambda k: (counts[k], k == latest_fm))

        fam_n = 0
        fam_raw_att = 0.0
        fam_raw_def = 0.0
        fam_home_share = 0.5
        if opp_fam in ("3-back", "4-back", "5-back") and not tact_all.empty:
            h_t_prev = tact_all[(tact_all["team_id"] == hid) & (tact_all["kickoff_utc"] < ko_dt)]
            if not h_t_prev.empty:
                m_prev = h_t_prev[["match_id", "opp_family"]].merge(
                    h_prior[["match_id", "is_home", "npxg_for", "npxg_against"]],
                    on="match_id",
                    how="inner",
                )
                sub_f = m_prev[m_prev["opp_family"] == opp_fam]
                fam_n = int(len(sub_f))
                if fam_n >= 3:
                    h_mean_f = max(h_all_f, 0.5)
                    h_mean_a = max(h_all_a, 0.5)
                    fam_raw_att = float((sub_f["npxg_for"].mean() - h_mean_f) / h_mean_f)
                    fam_raw_def = float((sub_f["npxg_against"].mean() - h_mean_a) / h_mean_a)
                    fam_home_share = float(sub_f["is_home"].astype(bool).mean())

        gf = int(row["goals_for"])
        ga = int(row["goals_against"])
        outcome = "W" if gf > ga else ("D" if gf == ga else "L")

        records.append(
            {
                "match_id": mid,
                "kickoff_utc": ko_dt,
                "matchday_block": ko_dt.strftime("%Y-%m-%d"),
                "home_team_id": hid,
                "away_team_id": aid,
                "competition_id": int(row.get("competition_id", scope.league_id) or scope.league_id),
                "season_tag": str(row.get("season_tag", "") or ""),
                "n_home_prior": n_h,
                "n_away_prior": n_a,
                "home_sum_npxg_for": round(float(h_prior["npxg_for"].sum()), 5),
                "home_sum_npxg_ag": round(float(h_prior["npxg_against"].sum()), 5),
                "away_sum_npxg_for": round(float(a_prior["npxg_for"].sum()), 5),
                "away_sum_npxg_ag": round(float(a_prior["npxg_against"].sum()), 5),
                "home_prior_npxg_for": round(h_all_f, 4),
                "home_prior_npxg_ag": round(h_all_a, 4),
                "away_prior_npxg_for": round(a_all_f, 4),
                "away_prior_npxg_ag": round(a_all_a, 4),
                "home_ewma_npxg_for": round(_ewma_mean(h_prior["npxg_for"]), 4),
                "home_ewma_npxg_ag": round(_ewma_mean(h_prior["npxg_against"]), 4),
                "away_ewma_npxg_for": round(_ewma_mean(a_prior["npxg_for"]), 4),
                "away_ewma_npxg_ag": round(_ewma_mean(a_prior["npxg_against"]), 4),
                "home_rest_hours": round(clamp(h_rest_h, 24.0, 480.0), 2),
                "away_rest_hours": round(clamp(a_rest_h, 24.0, 480.0), 2),
                "rest_diff_hours": round(clamp(rest_diff_h, -240.0, 240.0), 2),
                "home_prev_et": h_prev_et,
                "home_prev_et_num": 1.0 if h_prev_et else 0.0,
                "home_prev_red_mins": h_prev_red,
                "home_prev_low_poss": h_prev_lposs,
                "home_prev_low_poss_num": 1.0 if h_prev_lposs else 0.0,
                "home_unavail_count": h_unav_cnt,
                "away_unavail_count": a_unav_cnt,
                "unavail_diff": h_unav_cnt - a_unav_cnt,
                "home_venue_npxg_for_delta": h_venue_f_delta,
                "home_venue_npxg_ag_delta": h_venue_a_delta,
                "away_venue_npxg_for_delta": a_venue_f_delta,
                "away_venue_npxg_ag_delta": a_venue_a_delta,
                "home_finishing_edge": round(h_fin_edge, 4),
                "away_finishing_edge": round(a_fin_edge, 4),
                "home_gk_p90": h_gk_p90 if h_gk_p90 is not None else np.nan,
                "away_gk_p90": a_gk_p90 if a_gk_p90 is not None else np.nan,
                "home_gk_team_prev": round(h_gk_team_prev, 4),
                "away_gk_team_prev": round(a_gk_team_prev, 4),
                "tact_fam_n": fam_n,
                "tact_fam_raw_att": round(fam_raw_att, 5),
                "tact_fam_raw_def": round(fam_raw_def, 5),
                "tact_fam_home_share": round(fam_home_share, 4),
                "home_prior_big_chances_pm": h_bc,
                "away_prior_big_chances_pm": a_bc,
                "home_prior_big_chances_against_pm": h_bc_ag,
                "away_prior_big_chances_against_pm": a_bc_ag,
                "home_prior_box_shot_share": h_bsh,
                "away_prior_box_shot_share": a_bsh,
                "home_prior_h2_xg_shift": h_h2sh,
                "away_prior_h2_xg_shift": a_h2sh,
                "home_prior_h2_xg_against_shift": h_h2sh_ag,
                "away_prior_h2_xg_against_shift": a_h2sh_ag,
                "home_prior_late_momentum": h_lmom,
                "away_prior_late_momentum": a_lmom,
                "ref_avg_penalties": round(ref_pens, 3),
                "ref_avg_yellows": round(ref_yels, 3),
                "prior_starter_mv_log_ratio": mv_log_ratio,
                "match_temperature": round(m_temp, 2),
                "match_precipitation": round(m_prec, 2),
                "match_wind_speed": round(m_wind, 2),
                "odds_implied_p_home": float(od_rec.get("implied_p_home") or 0.0),
                "odds_implied_p_draw": float(od_rec.get("implied_p_draw") or 0.0),
                "odds_implied_p_away": float(od_rec.get("implied_p_away") or 0.0),
                "actual_goals_for": gf,
                "actual_goals_against": ga,
                "actual_npxg_for": round(float(row["npxg_for"]), 4),
                "actual_npxg_against": round(float(row["npxg_against"]), 4),
                "actual_outcome": outcome,
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
        if training_cache is not None:
            training_cache.save_dataframe(scope_tag, db_fp, panel_cache_name, df)

    meta = {
        "cache_hit": False,
        "db_fingerprint": db_fp,
        "rows": int(len(df)),
        "unique_matches": int(df["match_id"].nunique()) if not df.empty else 0,
        "unique_teams": int(pd.concat([df["home_team_id"], df["away_team_id"]]).nunique()) if not df.empty else 0,
        "feature_groups_populated": 10,
    }
    logger.info("Built V5.1 causal match training panel: %s", meta)
    return df, meta


def build_causal_player_training_panel(
    conn,
    cfg: Dict[str, Any],
    scope: DatasetScopeSpec,
    feature_cache: Optional[FeatureCacheStore] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Reuse Engine 2.5 causal feature panel builder + L3 Parquet cache for Stage A player ML calibration."""
    from src.engine.registry import get_default_engine_registry

    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    panel, _, _ = build_causal_feature_panel_bundle(
        conn,
        cfg,
        cutoff_utc=None,
        feature_cache=feature_cache,
        cache_scope=f"lake_player_{scope.league_slug}_{ver_tag}",
    )
    if panel.empty:
        return panel, {"rows": 0, "unique_matches": 0, "unique_players": 0}
    out_panel = panel[(~panel["is_gk"]) & (panel["minutes_played"] >= 30) & (panel["n_prior_matches"] >= 2)].copy()
    return out_panel, {
        "rows": int(len(out_panel)),
        "unique_matches": int(out_panel["match_id"].nunique()),
        "unique_players": int(out_panel["player_id"].nunique()),
    }


# ---------------------------------------------------------------------------
# V6.0 L3 Parameter-Free Raw Causal Panels (Stage D & Stage E Offline RL)
# ---------------------------------------------------------------------------
from src.engine.context.effort_features import (  # noqa: E402
    _OPTICAL_DIST_PRIORS,
    _OPTICAL_HSR_PRIORS,
    _PROXY_LOCOMOTOR_PRIORS,
    compute_optical_effort_z,
    compute_pure_locomotor_proxy_raw,
)


def classify_coaching_intent_action(
    is_starter: bool,
    minutes_played: int,
    sub_off_min: int,
    injured_sub_out: bool,
    red_cards: int,
) -> str:
    """
    Survival-truncation-free coaching-intent action space (eliminates injured-at-60m inversion):
      - A0_REST: minutes == 0 (healthy available player rested)
      - A1_BENCH_SUB: non-starter with 1 <= minutes <= 45
      - A2_STARTER_TACTICAL_CAP: (starter with sub_off <= 68 and NOT injured_sub_out and red_cards == 0)
                                 OR (non-starter with 46 <= minutes <= 68)
      - A3_STARTER_FULL: (starter with sub_off >= 69 OR injured_sub_out OR red_cards > 0)
                         OR (non-starter with minutes >= 69)
    """
    m = int(minutes_played or 0)
    if m <= 0:
        return "A0_REST"
    st = bool(is_starter)
    inj = bool(injured_sub_out)
    rc = int(red_cards or 0)
    soff = int(sub_off_min or m)
    if st:
        if inj or rc > 0 or soff >= 69:
            return "A3_STARTER_FULL"
        return "A2_STARTER_TACTICAL_CAP"
    if m <= 45:
        return "A1_BENCH_SUB"
    if m <= 68:
        return "A2_STARTER_TACTICAL_CAP"
    return "A3_STARTER_FULL"


def build_player_context_raw_panel(
    conn,
    cfg: Dict[str, Any],
    scope: DatasetScopeSpec,
    training_cache: Optional[TrainingSetCacheStore] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build L3 Gold parameter-free raw causal player-appearance panel for Engine 4 Stage D
    (`player_context_raw_panel_v60`).

    Zero parameter values are baked into the cached Parquet — only raw strictly-causal (< ko_t)
    baselines, Leave-Player-Goal-Out timeline occupancy weights, exogenous entry_gd,
    raw schedule horizon fields (H_next, u_curr, u_next, is_dead_rubber, player_elasticity),
    Leave-Player-Out duels_density, causal pre-match expected tempo/possession, and objective
    actual counts/ratings/locomotor observations.
    """
    from src.engine.context.schedule_conservation import (
        compute_fixture_importance,
        compute_injury_excluded_start_share,
        compute_player_conservation_elasticity,
        rebuild_causal_standings_and_strength,
    )
    from src.engine.context.timeline import integrate_player_timeline
    from src.engine.registry import get_default_engine_registry

    store = StorageFacade(conn)
    db_fp = store.fingerprint()
    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    panel_cache_name = f"player_context_raw_panel_v60_{ver_tag}"
    scope_tag = f"{scope.league_slug}_comp{int(scope.competition_only)}_season{int(scope.season_only)}"

    if training_cache is not None:
        cached = training_cache.load_dataframe(scope_tag, db_fp, panel_cache_name)
        if cached is not None and not cached.empty:
            return cached, {
                "cache_hit": True,
                "db_fingerprint": db_fp,
                "rows": int(len(cached)),
                "unique_matches": int(cached["match_id"].nunique()),
                "unique_players": int(cached["player_id"].nunique()),
            }

    df_p_all, df_unavail_all, _ = store.players.get_unified_panel_tables()
    if df_p_all is None or df_p_all.empty:
        return pd.DataFrame(), {"cache_hit": False, "db_fingerprint": db_fp, "rows": 0, "unique_matches": 0}

    df_p_all["kickoff_utc"] = pd.to_datetime(df_p_all["kickoff_utc"]).dt.tz_localize(None)
    df_p_all = df_p_all.sort_values(["kickoff_utc", "match_id", "team_id", "player_id"]).reset_index(drop=True)

    # All-competition contexts for strictly causal standings, strength, tempo, possession & history
    all_ctx = store.matches.get_all_valid_contexts(
        fallback_team_id=int(cfg.get("fotmob_team_id", 0)) or None,
        competition_id=None,
    )
    if not all_ctx.empty:
        all_ctx["kickoff_utc"] = pd.to_datetime(all_ctx["kickoff_utc"]).dt.tz_localize(None)

    # Filter target rows by scope (still computing history & H_next across ALL competitions!)
    df_target = df_p_all[df_p_all["minutes_played"].fillna(0).astype(int) > 0].copy()
    if scope.competition_only and int(scope.league_id) > 0:
        slug_tok = scope.league_slug.replace("-", " ").lower()
        comp_mask = (df_target["competition_id"].fillna(0).astype(int) == int(scope.league_id)) | (
            df_target["competition"].fillna("").astype(str).str.lower().str.contains(slug_tok, regex=False)
        )
        if int(comp_mask.sum()) >= 40:
            df_target = df_target[comp_mask].copy()

    if df_target.empty:
        return pd.DataFrame(), {"cache_hit": False, "db_fingerprint": db_fp, "rows": 0, "unique_matches": 0}

    # Bulk load timeline events & all-comp schedule horizon (zero N+1 SQL)
    target_mids = sorted(int(m) for m in df_target["match_id"].dropna().unique().tolist())
    tl_all = store.matches.get_all_timeline_events(match_ids=target_mids)
    tl_by_mid: Dict[int, List[Dict[str, Any]]] = {}
    if tl_all is not None and not tl_all.empty:
        for mid_k, grp in tl_all.groupby("match_id"):
            tl_by_mid[int(mid_k)] = grp.to_dict("records")

    hz_all = store.environment.get_all_schedule_horizon()
    hz_by_team: Dict[int, List[Dict[str, Any]]] = {}
    if hz_all is not None and not hz_all.empty:
        hz_all["kickoff_utc"] = pd.to_datetime(hz_all["kickoff_utc"]).dt.tz_localize(None)
        for tid_k, grp in hz_all.sort_values("kickoff_utc").groupby("team_id"):
            hz_by_team[int(tid_k)] = grp.to_dict("records")

    # Pre-index per-team chronological contexts for causal pre-match expected tempo & possession
    team_ctx_by_tid: Dict[int, pd.DataFrame] = (
        {int(t): g.sort_values("kickoff_utc").reset_index(drop=True) for t, g in all_ctx.groupby("team_id")}
        if not all_ctx.empty
        else {}
    )
    # Cache causal standings/strength by (date_str, comp_id) for speed
    standings_cache: Dict[Tuple[str, int], Tuple[Dict[int, Dict[str, Any]], Dict[int, float]]] = {}

    def _get_causal_env(ko_dt: pd.Timestamp, comp_id: int) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, float]]:
        key = (ko_dt.strftime("%Y-%m-%d"), int(comp_id))
        if key not in standings_cache:
            standings_cache[key] = rebuild_causal_standings_and_strength(
                all_ctx,
                before_utc=ko_dt.to_pydatetime(),
                competition_id=comp_id if comp_id > 0 else None,
                bayesian_k=float(cfg.get("bayesian_k", 5.0)),
                prior_npxg=float(cfg.get("league_prior_npxg", 1.32)),
                prior_npxga=float(cfg.get("league_prior_npxga", 1.32)),
            )
        return standings_cache[key]

    # Pre-index injury-excluded start share cache by (team_id, date_str, comp_id)
    start_share_cache: Dict[Tuple[int, str, int], Dict[int, float]] = {}

    def _get_start_shares(tid: int, ko_dt: pd.Timestamp, comp_id: int) -> Dict[int, float]:
        key = (int(tid), ko_dt.strftime("%Y-%m-%d"), int(comp_id))
        if key not in start_share_cache:
            start_share_cache[key] = compute_injury_excluded_start_share(
                df_p_all,
                df_unavail_all,
                team_id=tid,
                before_utc=ko_dt.to_pydatetime(),
                competition_id=comp_id if comp_id > 0 else None,
            )
        return start_share_cache[key]

    # Track strictly causal running per-player sums across ALL competitions (< ko_t)
    # Also track per-player recent 28d minutes & prior injury dates for load_pressure & RTP risk
    player_hist_state: Dict[int, Dict[str, Any]] = {}
    role_priors_count: Dict[str, Dict[str, float]] = {
        "CB": {"npxg": 0.06, "xa": 0.04, "chances": 0.35, "prog": 4.2, "def": 6.5, "aerial": 2.4, "rating": 6.85},
        "WB_FB": {"npxg": 0.08, "xa": 0.14, "chances": 1.15, "prog": 5.0, "def": 5.5, "aerial": 1.2, "rating": 6.88},
        "CM_DM": {"npxg": 0.11, "xa": 0.13, "chances": 1.15, "prog": 6.8, "def": 5.2, "aerial": 1.2, "rating": 6.92},
        "AM_W": {"npxg": 0.28, "xa": 0.22, "chances": 1.95, "prog": 4.5, "def": 2.8, "aerial": 0.7, "rating": 6.95},
        "ST": {"npxg": 0.48, "xa": 0.12, "chances": 1.10, "prog": 2.2, "def": 1.6, "aerial": 1.8, "rating": 6.90},
        "GK": {"npxg": 0.01, "xa": 0.01, "chances": 0.05, "prog": 2.5, "def": 0.5, "aerial": 0.2, "rating": 6.85},
    }

    # Build lookup of injury dates per player strictly from fact_player_unavailable
    unav_injury_dates: Dict[int, List[pd.Timestamp]] = {}
    if df_unavail_all is not None and not df_unavail_all.empty:
        u_inj = df_unavail_all[
            df_unavail_all["unavail_type"].fillna("").astype(str).str.lower().str.contains("inj", regex=False)
        ].copy()
        if not u_inj.empty:
            u_inj["kickoff_utc"] = pd.to_datetime(u_inj["kickoff_utc"]).dt.tz_localize(None)
            for pid_u, grp in u_inj.groupby("player_id"):
                unav_injury_dates[int(pid_u)] = sorted(pd.Timestamp(x) for x in grp["kickoff_utc"].dropna().tolist())

    target_mid_set = set(target_mids)
    # Iterate ALL played appearances chronologically so player priors incorporate cross-comp matches before each target row
    played_all = df_p_all[df_p_all["minutes_played"].fillna(0).astype(int) > 0].copy()

    # Pre-compute global league mean/std for duels_density (strictly causal expanding)
    density_running: List[float] = []
    seen_density_mids: set[int] = set()

    records: List[Dict[str, Any]] = []
    for _, row in played_all.iterrows():
        pid = int(row["player_id"])
        mid = int(row["match_id"])
        tid = int(row["team_id"])
        oid = int(row["opponent_id"]) if pd.notna(row.get("opponent_id")) else 0
        ko_dt = pd.Timestamp(row["kickoff_utc"])
        mins = int(row["minutes_played"])
        role = str(row.get("tactical_role") or "CM_DM")
        if role not in role_priors_count:
            role = "GK" if str(row.get("position_line") or "").upper() == "GK" else "CM_DM"
        is_home = bool(row.get("is_home", True))
        is_starter = bool(row.get("is_starter", False))
        comp_id = int(row.get("competition_id") or 0)
        comp_name = str(row.get("competition") or "")

        # Compute pure locomotor observations (Channel A & Channel B)
        proxy_raw_p90, proxy_z = compute_pure_locomotor_proxy_raw(row)
        opt_z = compute_optical_effort_z(row)
        eff_channel = "OPTICAL_DIRECT" if opt_z is not None else "EVENT_LOCOMOTOR_PROXY"
        eff_obs_z = float(opt_z) if opt_z is not None else float(proxy_z)

        # Read STRICTLY PRIOR state (< ko_dt) BEFORE updating state with current row
        st = player_hist_state.setdefault(
            pid,
            {
                "mins": 0.0,
                "apps": 0,
                "apps_30m": 0,
                "npxg": 0.0,
                "xa": 0.0,
                "chances": 0.0,
                "prog": 0.0,
                "prog_mins": 0.0,
                "def": 0.0,
                "aerial": 0.0,
                "rating_wsum": 0.0,
                "rating_w": 0.0,
                "eff_z_sum": 0.0,
                "eff_z_n": 0,
                "recent_mins": [],  # list[(ko_dt, mins)]
                "last_inj_sub_ko": None,
            },
        )

        # Causal prior baselines (Empirical-Bayes shrunk toward role prior with k_mins = 270)
        rp = role_priors_count[role]
        k_m = 270.0
        p_m = float(st["mins"])
        base_npxg_p90 = (st["npxg"] + (k_m / 90.0) * rp["npxg"]) / ((p_m + k_m) / 90.0)
        base_xa_p90 = (st["xa"] + (k_m / 90.0) * rp["xa"]) / ((p_m + k_m) / 90.0)
        base_chances_p90 = (st["chances"] + (k_m / 90.0) * rp["chances"]) / ((p_m + k_m) / 90.0)
        pm_prog = float(st["prog_mins"])
        base_prog_p90 = (st["prog"] + (k_m / 90.0) * rp["prog"]) / ((pm_prog + k_m) / 90.0)
        base_def_p90 = (st["def"] + (k_m / 90.0) * rp["def"]) / ((p_m + k_m) / 90.0)
        base_aerial_p90 = (st["aerial"] + (k_m / 90.0) * rp["aerial"]) / ((p_m + k_m) / 90.0)
        base_rating = (st["rating_wsum"] + 3.0 * rp["rating"]) / (st["rating_w"] + 3.0)
        base_eff_z = (st["eff_z_sum"] / float(st["eff_z_n"] + 3.0)) if st["eff_z_n"] > 0 else 0.0

        # Emit row if match is in target scope
        if mid in target_mid_set:
            # 1. Leave-Player-Goal-Out per-period timeline integration
            tl_ctx = integrate_player_timeline(
                tl_by_mid.get(mid),
                is_home=is_home,
                sub_on_min=int(row.get("sub_on_min") or 0),
                sub_off_min=int(row.get("sub_off_min") or mins),
                minutes_played=mins,
                total_mins=int(row.get("total_mins") or 90),
                is_starter=is_starter,
                player_id=pid,
                exclude_player_goal_id=pid,
                fallback_goals_for=int(row.get("goals_for") or 0) if pd.notna(row.get("goals_for")) else None,
                fallback_goals_against=int(row.get("goals_against") or 0) if pd.notna(row.get("goals_against")) else None,
            )

            # 2. Strictly causal standings, opponent strength & bidirectional schedule lookahead
            st_map, str_map = _get_causal_env(ko_dt, comp_id)
            our_st = st_map.get(tid, {})
            stakes_curr = float(our_st.get("stakes_score", 0.50))
            is_dead = bool(our_st.get("is_dead_rubber", False))
            opp_str_curr = float(str_map.get(oid, 0.50))
            u_curr = compute_fixture_importance(
                competition_id=comp_id,
                competition_name=comp_name,
                opp_strength_pct=opp_str_curr,
                is_home=is_home,
                stakes_score=stakes_curr,
            )

            hours_to_next: Optional[float] = None
            u_next = 0.50
            upcoming_10d = 0
            for fx in hz_by_team.get(tid, []):
                f_ko = pd.Timestamp(fx["kickoff_utc"])
                if f_ko <= ko_dt or int(fx["match_id"]) == mid:
                    continue
                dh = (f_ko - ko_dt).total_seconds() / 3600.0
                if dh <= 240.0:
                    upcoming_10d += 1
                if hours_to_next is None:
                    hours_to_next = round(dh, 2)
                    n_oid = int(fx.get("opponent_id") or 0)
                    n_cid = int(fx.get("competition_id") or 0)
                    n_cname = str(fx.get("competition_name") or "")
                    n_home = bool(fx.get("is_home", True))
                    n_st_map, n_str_map = _get_causal_env(ko_dt, n_cid)
                    u_next = compute_fixture_importance(
                        competition_id=n_cid,
                        competition_name=n_cname,
                        opp_strength_pct=float(n_str_map.get(n_oid, 0.50)),
                        is_home=n_home,
                        stakes_score=float((n_st_map.get(tid) or {}).get("stakes_score", stakes_curr)),
                    )

            # 3. Causal load pressure (28d mins), injury-return risk (21d), start share & elasticity e_i
            recent_28d_mins = sum(
                m_prev for dt_prev, m_prev in st["recent_mins"] if 0.0 < (ko_dt - dt_prev).total_seconds() / 86400.0 <= 28.0
            )
            load_pressure = clamp(recent_28d_mins / 450.0, 0.0, 1.4)
            rtp_risk = 0.0
            if st["last_inj_sub_ko"] is not None:
                d_since_sub = (ko_dt - st["last_inj_sub_ko"]).total_seconds() / 86400.0
                if 0.0 < d_since_sub <= 21.0:
                    rtp_risk = max(rtp_risk, clamp(1.0 - d_since_sub / 21.0, 0.0, 1.0))
            for u_dt in unav_injury_dates.get(pid, []):
                if u_dt < ko_dt:
                    d_u = (ko_dt - u_dt).total_seconds() / 86400.0
                    if 0.0 < d_u <= 21.0:
                        rtp_risk = max(rtp_risk, clamp(1.0 - d_u / 21.0, 0.0, 1.0))

            start_shares = _get_start_shares(tid, ko_dt, comp_id)
            lg_start_share = float(start_shares.get(pid, 0.50 if is_starter else 0.15))
            age_v = float(row.get("age") or 26.0)
            if age_v <= 10.0:
                age_v = 26.0
            e_i = compute_player_conservation_elasticity(
                role,
                lg_start_share,
                load_pressure=load_pressure,
                age=age_v,
                injury_return_risk=rtp_risk,
            )

            # 4. Causal pre-match team net edge (without env discount), expected possession & tempo
            our_c = team_ctx_by_tid.get(tid, pd.DataFrame())
            our_c_pre = our_c[our_c["kickoff_utc"] < ko_dt] if not our_c.empty else pd.DataFrame()
            opp_c = team_ctx_by_tid.get(oid, pd.DataFrame())
            opp_c_pre = opp_c[opp_c["kickoff_utc"] < ko_dt] if not opp_c.empty else pd.DataFrame()

            our_net_pre = (
                float((our_c_pre["npxg_for"] - our_c_pre["npxg_against"]).mean()) if not our_c_pre.empty else 0.0
            )
            opp_net_pre = (
                float((opp_c_pre["npxg_for"] - opp_c_pre["npxg_against"]).mean()) if not opp_c_pre.empty else 0.0
            )
            team_net_edge = clamp((our_net_pre - opp_net_pre) + (0.16 if is_home else -0.16), -1.8, 1.8)

            our_poss_pre = float(our_c_pre["possession_pct"].mean()) if not our_c_pre.empty else 50.0
            opp_poss_pre = float(opp_c_pre["possession_pct"].mean()) if not opp_c_pre.empty else 50.0
            exp_poss = clamp(50.0 + 0.5 * (our_poss_pre - opp_poss_pre), 32.0, 68.0)

            our_dens_pre = float(our_c_pre["total_duels_density"].mean()) if not our_c_pre.empty else 155.0
            opp_dens_pre = float(opp_c_pre["total_duels_density"].mean()) if not opp_c_pre.empty else 155.0
            exp_dens = 0.5 * (our_dens_pre + opp_dens_pre)

            # Leave-Player-Out duels_density (R2-P1-2)
            raw_dens = float(row.get("total_duels_density") or 155.0)
            p_duels_def = float(row.get("duels_total") or 0.0) + float(row.get("defensive_actions_total") or 0.0)
            dens_lpo = max(raw_dens - p_duels_def, 40.0)
            dens_mu = float(np.mean(density_running)) if len(density_running) >= 10 else 155.0
            dens_sd = max(float(np.std(density_running)) if len(density_running) >= 10 else 25.0, 10.0)
            z_dens_lpo = clamp((dens_lpo - dens_mu) / dens_sd, -2.5, 2.5)
            z_dens_exp = clamp((exp_dens - dens_mu) / dens_sd, -2.5, 2.5)

            # Actual unshrunk match outputs
            actual_npxg = float(row.get("npxg") or 0.0)
            actual_xa = float(row.get("xa") or 0.0)
            actual_chances = float(row.get("chances_created") or 0.0)
            has_lbp = bool(row.get("has_line_breaking_passes", True))
            lbp_v = row.get("line_breaking_passes")
            lbp_num = 0.0 if (lbp_v is None or pd.isna(lbp_v)) else float(lbp_v)
            actual_prog = float(row.get("passes_final3rd") or 0.0) + (lbp_num if has_lbp else 0.0)
            actual_def = (
                float(row.get("tackles_won") or 0.0)
                + float(row.get("interceptions") or 0.0)
                + float(row.get("blocks") or 0.0)
                + 0.5 * float(row.get("clearances") or 0.0)
            )
            actual_aerial = float(row.get("aerials_won") or 0.0)
            actual_rating = float(row.get("rating") or 0.0)
            poss_act = float(row.get("possession_pct") or 50.0)

            records.append(
                {
                    "match_id": mid,
                    "team_id": tid,
                    "opponent_id": oid,
                    "player_id": pid,
                    "player_name": str(row.get("player_name") or ""),
                    "kickoff_utc": ko_dt,
                    "matchday_block": ko_dt.strftime("%Y-%m-%d"),
                    "is_home": is_home,
                    "is_starter": is_starter,
                    "is_gk": role == "GK",
                    "tactical_role": role,
                    "minutes_played": mins,
                    "sub_on_min": int(row.get("sub_on_min") or 0),
                    "sub_off_min": int(row.get("sub_off_min") or mins),
                    "red_cards": int(row.get("red_cards") or 0),
                    "injured_sub_out": bool(row.get("injured_sub_out", False)),
                    "prior_mins": round(p_m, 1),
                    "prior_apps": int(st["apps"]),
                    "prior_apps_30m": int(st["apps_30m"]),
                    "league_start_share": lg_start_share,
                    "player_elasticity": e_i,
                    "load_pressure": round(load_pressure, 4),
                    "injury_return_risk": round(rtp_risk, 4),
                    "age": age_v,
                    # Raw schedule context (parameter-free so Optuna can tune window_h/alpha/theta_base!)
                    "u_curr": u_curr,
                    "u_next": u_next,
                    "hours_to_next": hours_to_next if hours_to_next is not None else np.nan,
                    "upcoming_matches_10d": int(upcoming_10d),
                    "is_dead_rubber": is_dead,
                    # Timeline occupancy (Leave-Player-Goal-Out + exogenous entry_gd)
                    "w_lead2_plus": float(tl_ctx["w_lead2_plus"]),
                    "w_lead1": float(tl_ctx["w_lead1"]),
                    "w_draw": float(tl_ctx["w_draw"]),
                    "w_trail1": float(tl_ctx["w_trail1"]),
                    "w_trail2_plus": float(tl_ctx["w_trail2_plus"]),
                    "w_trail": float(tl_ctx["w_trail"]),
                    "w_early": float(tl_ctx["w_early"]),
                    "w_mid": float(tl_ctx["w_mid"]),
                    "w_late": float(tl_ctx["w_late"]),
                    "w_lead1_late": float(tl_ctx["w_lead1_late"]),
                    "w_man_down": float(tl_ctx["w_man_down"]),
                    "w_man_up": float(tl_ctx["w_man_up"]),
                    "entry_gd": int(tl_ctx["entry_gd"]),
                    "leverage_weight": float(tl_ctx["leverage_weight"]),
                    # Causal team & tempo covariates
                    "team_net_edge": round(team_net_edge, 4),
                    "poss_actual": round(poss_act, 2),
                    "poss_expected": round(exp_poss, 2),
                    "z_duels_density_lpo": round(z_dens_lpo, 4),
                    "z_duels_density_exp": round(z_dens_exp, 4),
                    "opp_strength_pct": round(opp_str_curr, 4),
                    # Strictly causal prior baselines (< ko_dt)
                    "base_npxg_p90": round(base_npxg_p90, 4),
                    "base_xa_p90": round(base_xa_p90, 4),
                    "base_chances_p90": round(base_chances_p90, 4),
                    "base_prog_p90": round(base_prog_p90, 4),
                    "base_def_p90": round(base_def_p90, 4),
                    "base_aerial_p90": round(base_aerial_p90, 4),
                    "base_rating": round(base_rating, 4),
                    "base_effort_z": round(base_eff_z, 4),
                    # Objective FotMob actual observations
                    "has_line_breaking_passes": has_lbp,
                    "actual_npxg": round(actual_npxg, 4),
                    "actual_xa": round(actual_xa, 4),
                    "actual_chances": actual_chances,
                    "actual_prog": actual_prog,
                    "actual_def": actual_def,
                    "actual_aerial": actual_aerial,
                    "actual_rating": round(actual_rating, 3),
                    "effort_obs_z": round(eff_obs_z, 4),
                    "effort_proxy_raw_p90": proxy_raw_p90,
                    "effort_channel": eff_channel,
                }
            )

        # Update running causal player state AFTER emitting current row
        if mid not in seen_density_mids and pd.notna(row.get("total_duels_density")):
            seen_density_mids.add(mid)
            density_running.append(float(row["total_duels_density"]))

        st["mins"] += float(mins)
        st["apps"] += 1
        if mins >= 30:
            st["apps_30m"] += 1
        st["npxg"] += float(row.get("npxg") or 0.0)
        st["xa"] += float(row.get("xa") or 0.0)
        st["chances"] += float(row.get("chances_created") or 0.0)
        if bool(row.get("has_line_breaking_passes", True)):
            lbp_v2 = row.get("line_breaking_passes")
            st["prog"] += float(row.get("passes_final3rd") or 0.0) + (0.0 if (lbp_v2 is None or pd.isna(lbp_v2)) else float(lbp_v2))
            st["prog_mins"] += float(mins)
        st["def"] += (
            float(row.get("tackles_won") or 0.0)
            + float(row.get("interceptions") or 0.0)
            + float(row.get("blocks") or 0.0)
            + 0.5 * float(row.get("clearances") or 0.0)
        )
        st["aerial"] += float(row.get("aerials_won") or 0.0)
        r_v = float(row.get("rating") or 0.0)
        if r_v > 0.1 and mins >= 15:
            rw = min(mins / 90.0, 1.0)
            st["rating_wsum"] += r_v * rw
            st["rating_w"] += rw
        if mins >= 20:
            st["eff_z_sum"] += eff_obs_z
            st["eff_z_n"] += 1
        st["recent_mins"].append((ko_dt, float(mins)))
        if bool(row.get("injured_sub_out", False)):
            st["last_inj_sub_ko"] = ko_dt

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["kickoff_utc", "match_id", "team_id", "player_id"]).reset_index(drop=True)
        if training_cache is not None:
            training_cache.save_dataframe(scope_tag, db_fp, panel_cache_name, df)

    meta = {
        "cache_hit": False,
        "db_fingerprint": db_fp,
        "rows": int(len(df)),
        "unique_matches": int(df["match_id"].nunique()) if not df.empty else 0,
        "unique_players": int(df["player_id"].nunique()) if not df.empty else 0,
    }
    logger.info("Built V6.0 Stage-D player context raw panel: %s", meta)
    return df, meta


def build_player_mdp_raw_panel(
    conn,
    cfg: Dict[str, Any],
    scope: DatasetScopeSpec,
    *,
    feature_cache: Optional[FeatureCacheStore] = None,
    training_cache: Optional[TrainingSetCacheStore] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build L3 Gold parameter-free raw causal MDP transition panel for Engine 4 Stage E Offline RL
    (`player_mdp_raw_panel_v60`):
      - Active healthy outfield rotation cohort strictly filtered using `< ko_t` history only (R2-P1-3).
      - Reconstructs true healthy rest `A0_REST` via team-fixture left join excluding official unavailable/post-injury windows.
      - Uses survival-truncation-free coaching-intent action space (`A0_REST..A3_STARTER_FULL`).
      - Decouples injury right-censoring from `ko_next is NaT` so season-ending injuries keep `done_t = 1` (R2-P0-1).
      - Detects & flags unobserved midweek European/Cup intervening matches (`has_unobserved_intervening_match`).
      - Separates pure locomotor Channel B `effort_obs_z` from orthogonal `y_duel_motor` (R2-P1-3).
    """
    from src.engine.ml_readiness.physiology import compute_physiological_freshness
    from src.engine.registry import get_default_engine_registry

    store = StorageFacade(conn)
    db_fp = store.fingerprint()
    ver_tag = get_default_engine_registry().version_fingerprint()[:6]
    panel_cache_name = f"player_mdp_raw_panel_v60r2_{ver_tag}"
    scope_tag = f"{scope.league_slug}_comp{int(scope.competition_only)}_season{int(scope.season_only)}"

    if training_cache is not None:
        cached = training_cache.load_dataframe(scope_tag, db_fp, panel_cache_name)
        if cached is not None and not cached.empty:
            return cached, {
                "cache_hit": True,
                "db_fingerprint": db_fp,
                "rows": int(len(cached)),
                "unique_matches": int(cached["match_id"].nunique()),
                "unique_players": int(cached["player_id"].nunique()),
                "action_counts": {str(k): int(v) for k, v in cached["action"].value_counts().to_dict().items()},
            }

    ctx_df, _ = build_player_context_raw_panel(conn, cfg, scope, training_cache=training_cache)
    phys_panel, _, df_unavail = build_causal_feature_panel_bundle(
        conn,
        cfg,
        cutoff_utc=None,
        feature_cache=feature_cache,
        cache_scope=f"lake_mdp_phys_{scope.league_slug}_{ver_tag}",
    )
    if ctx_df.empty or phys_panel.empty:
        return pd.DataFrame(), {"cache_hit": False, "db_fingerprint": db_fp, "rows": 0}

    # Index Engine 2.5 causal physiology + orthogonal duel/motor outcome by (match_id, player_id)
    phys_panel = phys_panel.copy()
    phys_panel["kickoff_utc"] = pd.to_datetime(phys_panel["kickoff_utc"]).dt.tz_localize(None)
    phys_by_mp: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for _, pr in phys_panel.iterrows():
        phys_by_mp[(int(pr["match_id"]), int(pr["player_id"]))] = pr.to_dict()

    # Load all-comp schedule horizon & observed (team_id, match_id) sets to detect midweek European gaps
    hz_all = store.environment.get_all_schedule_horizon()
    hz_by_team: Dict[int, List[Dict[str, Any]]] = {}
    if hz_all is not None and not hz_all.empty:
        hz_all["kickoff_utc"] = pd.to_datetime(hz_all["kickoff_utc"]).dt.tz_localize(None)
        for tid_k, grp in hz_all.sort_values("kickoff_utc").groupby("team_id"):
            hz_by_team[int(tid_k)] = grp.to_dict("records")

    df_p_all, _, _ = store.players.get_unified_panel_tables()
    observed_team_mids: Dict[int, set[int]] = {}
    if df_p_all is not None and not df_p_all.empty:
        for tid_k, grp in df_p_all.groupby("team_id"):
            observed_team_mids[int(tid_k)] = set(int(m) for m in grp["match_id"].dropna().unique().tolist())

    # Index unavailable records by (match_id, team_id) & injury events per player_id
    unavail_by_mt: Dict[Tuple[int, int], set[int]] = {}
    inj_events_by_pid: Dict[int, List[pd.Timestamp]] = {}
    if df_unavail is not None and not df_unavail.empty:
        df_u = df_unavail.copy()
        df_u["kickoff_utc"] = pd.to_datetime(df_u["kickoff_utc"]).dt.tz_localize(None)
        for _, ur in df_u.iterrows():
            mid_u, tid_u, pid_u = int(ur["match_id"]), int(ur["team_id"]), int(ur["player_id"])
            unavail_by_mt.setdefault((mid_u, tid_u), set()).add(pid_u)
            if "inj" in str(ur.get("unavail_type") or "").lower():
                inj_events_by_pid.setdefault(pid_u, []).append(pd.Timestamp(ur["kickoff_utc"]))
        for pid_u in inj_events_by_pid:
            inj_events_by_pid[pid_u].sort()

    # Build chronological team-match list from ctx_df (outfield matches in scope)
    team_matches = (
        ctx_df[["match_id", "team_id", "kickoff_utc", "is_home", "u_curr", "u_next", "hours_to_next", "upcoming_matches_10d", "is_dead_rubber", "opp_strength_pct", "poss_expected", "z_duels_density_exp"]]
        .drop_duplicates(subset=["match_id", "team_id"])
        .sort_values(["kickoff_utc", "match_id", "team_id"])
        .reset_index(drop=True)
    )
    horizon_cutoff = pd.Timestamp(team_matches["kickoff_utc"].max())

    # Index played outfield rows in scope by (match_id, team_id, player_id) and (match_id, team_id) -> set[player_id]
    played_map: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    played_pids_by_mt: Dict[Tuple[int, int], set[int]] = {}
    for cr in ctx_df[~ctx_df["is_gk"]].to_dict("records"):
        m_k = int(cr["match_id"])
        t_k = int(cr["team_id"])
        p_k = int(cr["player_id"])
        played_map[(m_k, t_k, p_k)] = cr
        played_pids_by_mt.setdefault((m_k, t_k), set()).add(p_k)

    # Pre-index team kickoff timestamps in scope to avoid DataFrame filtering per match
    scope_ko_by_team: Dict[int, List[pd.Timestamp]] = {}
    for tm_r in team_matches[["team_id", "kickoff_utc"]].to_dict("records"):
        scope_ko_by_team.setdefault(int(tm_r["team_id"]), []).append(pd.Timestamp(tm_r["kickoff_utc"]))

    # Maintain strictly causal (< ko_t) per-player state across ALL chronological team appearances
    # Ensures active cohort membership & A0_REST reconstruction NEVER peek at future matches (R2-P1-3)!
    all_played_chron = phys_panel[~phys_panel["is_gk"]].sort_values(["kickoff_utc", "match_id", "player_id"])
    played_by_ko_idx = 0
    all_played_rows = all_played_chron.to_dict("records")
    # causal_roster[pid] = {team_id, last_ko, prior_mins, prior_apps_30m, role, age, atl, ctl, acwr, fresh, last_inj_sub_ko, base_rating, start_share}
    causal_roster: Dict[int, Dict[str, Any]] = {}

    def _advance_causal_roster_before(cut_ko: pd.Timestamp) -> None:
        nonlocal played_by_ko_idx
        while played_by_ko_idx < len(all_played_rows):
            r = all_played_rows[played_by_ko_idx]
            r_ko = pd.Timestamp(r["kickoff_utc"])
            if r_ko >= cut_ko:
                break
            pid_r = int(r["player_id"])
            m_r = int(r.get("minutes_played") or 0)
            st = causal_roster.setdefault(
                pid_r,
                {
                    "player_id": pid_r,
                    "player_name": str(r.get("player_name") or ""),
                    "team_id": int(r["team_id"]),
                    "last_ko": r_ko,
                    "prior_mins": 0,
                    "prior_apps_30m": 0,
                    "role": str(r.get("tactical_role") or "CM_DM"),
                    "age": float(r.get("age") or 26.0),
                    "atl_post": 0.0,
                    "ctl_post": 15.0,
                    "last_inj_sub_ko": None,
                    "rating_sum": 0.0,
                    "rating_n": 0,
                    "starts": 0,
                    "apps": 0,
                    "eff_mu": 0.0,
                    "eff_var": 0.80,
                    "eff_base_sum": 0.0,
                    "eff_base_n": 0,
                },
            )
            st["team_id"] = int(r["team_id"])
            st["last_ko"] = r_ko
            st["prior_mins"] += m_r
            st["apps"] += 1
            if bool(r.get("is_starter", False)):
                st["starts"] += 1
            if m_r >= 30:
                st["prior_apps_30m"] += 1
            if str(r.get("tactical_role") or ""):
                st["role"] = str(r["tactical_role"])
            if float(r.get("age") or 0.0) > 10.0:
                st["age"] = float(r["age"])
            # Advance Banister post-match ATL/CTL state causally using exact causal_panel column
            atl_pre = float(r.get("atl_eq") or 0.0)
            ctl_pre = float(r.get("ctl_eq") or 15.0)
            eq_l = float(r.get("eq_load_this_match") or r.get("eq_load") or (m_r * 0.95))
            st["atl_post"] = atl_pre + eq_l
            st["ctl_post"] = ctl_pre + eq_l / 4.0
            if bool(r.get("injured_sub_out", False)):
                st["last_inj_sub_ko"] = r_ko
            rv = float(r.get("rating") or 0.0)
            if rv > 0.1 and m_r >= 15:
                st["rating_sum"] += rv
                st["rating_n"] += 1
            # Strictly causal (< ko_t) scalar Kalman update for running effort belief effort_mu_pre
            pm_r = played_map.get((int(r["match_id"]), int(r["team_id"]), pid_r))
            if pm_r is not None and m_r >= 15:
                obs_z_r = float(pm_r.get("effort_obs_z") or 0.0)
                base_z_r = (st["eff_base_sum"] / float(st["eff_base_n"] + 3.0)) if st["eff_base_n"] > 0 else 0.0
                ch_r = str(pm_r.get("effort_channel") or "EVENT_LOCOMOTOR_PROXY")
                sig_r = (0.72 if ch_r == "OPTICAL_DIRECT" else 0.98) * math.sqrt(90.0 / max(float(m_r), 15.0))
                def_z_r = clamp((obs_z_r - base_z_r) / max(sig_r, 0.35), -3.5, 3.5)
                r_obs_r = (0.45 if ch_r == "OPTICAL_DIRECT" else 1.15) * (90.0 / max(float(m_r), 15.0))
                p_pred_r = st["eff_var"] + 0.14
                k_gain_r = p_pred_r / max(p_pred_r + r_obs_r, 1e-6)
                st["eff_mu"] = float(clamp(0.88 * st["eff_mu"] + k_gain_r * (def_z_r - 0.88 * st["eff_mu"]), -2.5, 2.0))
                st["eff_var"] = float(max((1.0 - k_gain_r) * p_pred_r, 0.08))
                st["eff_base_sum"] += obs_z_r
                st["eff_base_n"] += 1
            elif m_r >= 15:
                st["eff_mu"] = float(st["eff_mu"] * 0.92)
            played_by_ko_idx += 1

    # Helper to find team's next official fixture & unobserved intervening matches
    def _team_next_fixture_info(tid: int, mid: int, ko_dt: pd.Timestamp) -> Tuple[Optional[pd.Timestamp], bool]:
        fx_list = hz_by_team.get(tid, [])
        # Next fixture in scope for this team from pre-indexed scope_ko_by_team
        next_scope_ko: Optional[pd.Timestamp] = None
        for sk in scope_ko_by_team.get(tid, []):
            if sk > ko_dt:
                next_scope_ko = sk
                break

        team_next_ko: Optional[pd.Timestamp] = None
        has_unobs_gap = False
        obs_mids = observed_team_mids.get(tid, set())
        for fx in fx_list:
            f_ko = pd.Timestamp(fx["kickoff_utc"])
            f_mid = int(fx["match_id"])
            if f_ko <= ko_dt or f_mid == mid:
                continue
            if team_next_ko is None:
                team_next_ko = f_ko
            # Check for finished official fixture between ko_dt and next_scope_ko missing from fact_player_match
            if next_scope_ko is not None and f_ko < next_scope_ko:
                if bool(fx.get("finished", False)) and f_mid not in obs_mids:
                    has_unobs_gap = True
        if team_next_ko is None:
            team_next_ko = next_scope_ko
        return team_next_ko, has_unobs_gap

    # Build raw state-action rows per (team_id, match_id)
    raw_rows: List[Dict[str, Any]] = []
    for tm in team_matches.to_dict("records"):
        mid = int(tm["match_id"])
        tid = int(tm["team_id"])
        ko_dt = pd.Timestamp(tm["kickoff_utc"])
        _advance_causal_roster_before(ko_dt)

        unav_set = unavail_by_mt.get((mid, tid), set())
        team_next_ko, has_gap = _team_next_fixture_info(tid, mid, ko_dt)

        # Gather all active healthy outfield candidates strictly from < ko_dt history + actual played outfielders
        candidate_pids: set[int] = set(played_pids_by_mt.get((mid, tid), set()))
        for pid_c, st_c in causal_roster.items():
            if int(st_c["team_id"]) != tid:
                continue
            if pid_c in unav_set:
                continue
            days_since_last = (ko_dt - st_c["last_ko"]).total_seconds() / 86400.0
            if days_since_last <= 0.0 or days_since_last > 35.0:
                continue
            if int(st_c["prior_apps_30m"]) < 2 and int(st_c["prior_mins"]) < 180:
                continue
            # Exclude 14-day post-injured_sub_out recovery window from A0_REST
            if st_c["last_inj_sub_ko"] is not None:
                if 0.0 < (ko_dt - st_c["last_inj_sub_ko"]).total_seconds() / 86400.0 <= 14.0:
                    continue
            candidate_pids.add(pid_c)

        for pid in sorted(candidate_pids):
            played_rec = played_map.get((mid, tid, pid))
            phys_rec = phys_by_mp.get((mid, pid))
            st_c = causal_roster.get(pid)
            eff_mu_pre = float(st_c["eff_mu"]) if st_c is not None else 0.0

            if played_rec is not None:
                # Filter out players without minimum prior history for clean causal RL states
                if int(played_rec.get("prior_apps_30m") or 0) < 2 and float(played_rec.get("prior_mins") or 0.0) < 180.0:
                    continue
                mins = int(played_rec["minutes_played"])
                is_st = bool(played_rec["is_starter"])
                soff = int(played_rec["sub_off_min"])
                inj_sub = bool(played_rec["injured_sub_out"])
                rc = int(played_rec["red_cards"])
                action = classify_coaching_intent_action(is_st, mins, soff, inj_sub, rc)

                atl_eq = float((phys_rec or {}).get("atl_eq", 45.0))
                ctl_eq = float((phys_rec or {}).get("ctl_eq", 45.0))
                acwr = float((phys_rec or {}).get("acwr", 1.0))
                rest_h = float((phys_rec or {}).get("rest_hours", 120.0))
                if phys_rec is not None and "atl_eq" in phys_rec and "eq_mins_28d" in phys_rec:
                    fresh_pre = float(compute_physiological_freshness(phys_rec, is_gk=False))
                else:
                    fresh_pre = float((phys_rec or {}).get("freshness_pre", clamp(100.0 - 0.35 * atl_eq, 10.0, 100.0)))
                age_v = float(played_rec["age"])
                role = str(played_rec["tactical_role"])
                lg_share = float(played_rec["league_start_share"])
                eb_rat = float(played_rec["base_rating"])
                # Strictly orthogonal non-locomotor duel/motor execution outcome (exact causal_panel columns!)
                duel_exec = float(
                    (phys_rec or {}).get("duel_exec_z_obs", (phys_rec or {}).get("duel_exec_z", 0.0))
                )
                motor_dec = float(
                    (phys_rec or {}).get("motor_decay_z_obs", (phys_rec or {}).get("motor_decay_z", 0.0))
                )
                y_duel_motor = round(clamp(0.70 * duel_exec - 0.30 * motor_dec, -3.0, 3.0), 4)
                eff_obs_z = float(played_rec["effort_obs_z"])
                base_eff_z = float(played_rec["base_effort_z"])
                eff_ch = str(played_rec["effort_channel"])
                u_curr = float(played_rec["u_curr"])
                u_next = float(played_rec["u_next"])
                h_next = float(played_rec["hours_to_next"]) if pd.notna(played_rec["hours_to_next"]) else 168.0
                up10 = int(played_rec["upcoming_matches_10d"])
                is_dead = bool(played_rec["is_dead_rubber"])
                e_i = float(played_rec["player_elasticity"])
                w_l2 = float(played_rec["w_lead2_plus"])
                w_l1 = float(played_rec["w_lead1"])
                w_t1 = float(played_rec["w_trail1"])
                w_t2 = float(played_rec["w_trail2_plus"])
                w_tr = float(played_rec["w_trail"])
                w_md = float(played_rec["w_man_down"])
                w_mu = float(played_rec["w_man_up"])
                z_dens_lpo = float(played_rec["z_duels_density_lpo"])
                z_dens_exp = float(played_rec["z_duels_density_exp"])
                poss_act = float(played_rec["poss_actual"])
                poss_exp = float(played_rec["poss_expected"])
                pname = str(played_rec["player_name"])
            else:
                # Reconstructed healthy A0_REST transition
                if st_c is None:
                    continue
                mins = 0
                is_st = False
                soff = 0
                inj_sub = False
                rc = 0
                action = "A0_REST"
                rest_h = clamp((ko_dt - st_c["last_ko"]).total_seconds() / 3600.0, 24.0, 480.0)
                d_days = rest_h / 24.0
                # Exact Banister decay to ko_dt
                atl_eq = float(st_c["atl_post"]) * math.exp(-d_days / 7.0)
                ctl_eq = max(float(st_c["ctl_post"]) * math.exp(-d_days / 28.0), 10.0)
                acwr = clamp(atl_eq / max(ctl_eq, 10.0), 0.2, 2.8)
                fresh_pre = clamp(100.0 - 0.35 * atl_eq - 14.0 * max(acwr - 1.25, 0.0), 10.0, 100.0)
                age_v = float(st_c["age"])
                role = str(st_c["role"])
                lg_share = clamp(float(st_c["starts"]) / max(float(st_c["apps"]), 1.0), 0.0, 1.0)
                eb_rat = (float(st_c["rating_sum"]) + 3.0 * 6.85) / (float(st_c["rating_n"]) + 3.0)
                y_duel_motor = 0.0
                eff_obs_z = 0.0
                base_eff_z = 0.0
                eff_ch = "REST_NO_PLAY"
                u_curr = float(tm["u_curr"])
                u_next = float(tm["u_next"])
                h_next = float(tm["hours_to_next"]) if pd.notna(tm["hours_to_next"]) else 168.0
                up10 = int(tm["upcoming_matches_10d"])
                is_dead = bool(tm["is_dead_rubber"])
                e_i = clamp(lg_share ** 0.8 * (0.65 + 0.30 * max(0.0, (age_v - 29.0) / 10.0)), 0.0, 1.35)
                w_l2 = w_l1 = w_t1 = w_t2 = w_tr = w_md = w_mu = 0.0
                z_dens_lpo = float(tm["z_duels_density_exp"])
                z_dens_exp = float(tm["z_duels_density_exp"])
                poss_act = float(tm["poss_expected"])
                poss_exp = float(tm["poss_expected"])
                pname = str(st_c["player_name"])

            # Strictly NEW injury onset detection (never double-penalizes an ongoing injury)
            inj_unav_10_5 = False
            inj_obs_utc: Optional[pd.Timestamp] = ko_dt if inj_sub else None
            if not inj_sub:
                for u_dt in inj_events_by_pid.get(pid, []):
                    d_gap = (u_dt - ko_dt).total_seconds() / 86400.0
                    if 0.0 < d_gap <= 10.5:
                        inj_unav_10_5 = True
                        inj_obs_utc = u_dt
                        break
            new_inj_onset = bool(inj_sub or inj_unav_10_5)
            # Decoupled right-censoring (R2-P0-1): NEVER checks `ko_next is NaT`!
            horizon_gap_days = (horizon_cutoff - ko_dt).total_seconds() / 86400.0
            inj_censored = (not inj_sub) and (not inj_unav_10_5) and (horizon_gap_days < 10.5)

            raw_rows.append(
                {
                    "match_id": mid,
                    "team_id": tid,
                    "player_id": pid,
                    "player_name": pname,
                    "kickoff_utc": ko_dt,
                    "matchday_block": ko_dt.strftime("%Y-%m-%d"),
                    "team_next_ko": team_next_ko,
                    "has_unobserved_intervening_match": bool(has_gap),
                    "is_home": bool(tm["is_home"]),
                    "opp_strength_pct": float(tm["opp_strength_pct"]),
                    "tactical_role": role,
                    "age": age_v,
                    "league_start_share": lg_share,
                    "eb_rating": round(eb_rat, 3),
                    # State s_t (pre-match strictly causal)
                    "atl_eq": round(atl_eq, 3),
                    "ctl_eq": round(ctl_eq, 3),
                    "acwr": round(acwr, 4),
                    "rest_hours": round(rest_h, 2),
                    "freshness_pre": round(fresh_pre, 2),
                    "effort_mu_pre": round(eff_mu_pre, 4),
                    # Action & exposure
                    "action": action,
                    "minutes_played": mins,
                    "is_starter": is_st,
                    "injured_sub_out": inj_sub,
                    "inj_unavail_within_10_5d": inj_unav_10_5,
                    "injury_obs_utc": inj_obs_utc,
                    "new_injury_onset": new_inj_onset,
                    "done_t": 1 if new_inj_onset else 0,
                    "injury_label_censored": inj_censored,
                    # Observations & tactical context
                    "y_duel_motor": y_duel_motor,
                    "effort_obs_z": round(eff_obs_z, 4),
                    "base_effort_z": round(base_eff_z, 4),
                    "effort_channel": eff_ch,
                    "u_curr": u_curr,
                    "u_next": u_next,
                    "hours_to_next": h_next,
                    "upcoming_matches_10d": up10,
                    "is_dead_rubber": is_dead,
                    "player_elasticity": e_i,
                    "w_lead2_plus": w_l2,
                    "w_lead1": w_l1,
                    "w_trail1": w_t1,
                    "w_trail2_plus": w_t2,
                    "w_trail": w_tr,
                    "w_man_down": w_md,
                    "w_man_up": w_mu,
                    "z_duels_density_lpo": z_dens_lpo,
                    "z_duels_density_exp": z_dens_exp,
                    "poss_actual": poss_act,
                    "poss_expected": poss_exp,
                }
            )

    df = pd.DataFrame(raw_rows)
    if df.empty:
        return df, {"cache_hit": False, "db_fingerprint": db_fp, "rows": 0}

    df = df.sort_values(["player_id", "kickoff_utc", "match_id"]).reset_index(drop=True)

    # Link next-step state s_{t+1} per player (analytical Banister propagation if player next row is missing,
    # exact observed s_{t+1} when consecutive healthy transition exists!)
    next_cols = {
        "next_ko": [],
        "delta_days": [],
        "next_atl_eq": [],
        "next_ctl_eq": [],
        "next_acwr": [],
        "next_rest_hours": [],
        "next_freshness_pre": [],
        "next_effort_mu_pre": [],
        "next_effort_obs_z": [],
        "next_minutes_played": [],
        "next_u_curr": [],
        "next_u_next": [],
        "next_hours_to_next": [],
        "next_z_duels_density_exp": [],
        "next_poss_expected": [],
    }
    records = df.to_dict("records")
    n_df = len(records)
    for i in range(n_df):
        r = records[i]
        has_next_same = (i + 1 < n_df) and (int(records[i + 1]["player_id"]) == int(r["player_id"]))
        if has_next_same and int(r["done_t"]) == 0:
            rn = records[i + 1]
            dd = max((pd.Timestamp(rn["kickoff_utc"]) - pd.Timestamp(r["kickoff_utc"])).total_seconds() / 86400.0, 1.0)
            next_cols["next_ko"].append(rn["kickoff_utc"])
            next_cols["delta_days"].append(round(dd, 2))
            next_cols["next_atl_eq"].append(float(rn["atl_eq"]))
            next_cols["next_ctl_eq"].append(float(rn["ctl_eq"]))
            next_cols["next_acwr"].append(float(rn["acwr"]))
            next_cols["next_rest_hours"].append(float(rn["rest_hours"]))
            next_cols["next_freshness_pre"].append(float(rn["freshness_pre"]))
            next_cols["next_effort_mu_pre"].append(float(rn["effort_mu_pre"]))
            next_cols["next_effort_obs_z"].append(float(rn["effort_obs_z"]) if int(rn["minutes_played"]) >= 20 else np.nan)
            next_cols["next_minutes_played"].append(int(rn["minutes_played"]))
            next_cols["next_u_curr"].append(float(rn["u_curr"]))
            next_cols["next_u_next"].append(float(rn["u_next"]))
            next_cols["next_hours_to_next"].append(float(rn["hours_to_next"]))
            next_cols["next_z_duels_density_exp"].append(float(rn["z_duels_density_exp"]))
            next_cols["next_poss_expected"].append(float(rn["poss_expected"]))
        else:
            # Analytical Banister propagation to team_next_ko (terminal when done_t == 1)
            dd = 5.0
            if pd.notna(r["team_next_ko"]):
                dd = max((pd.Timestamp(r["team_next_ko"]) - pd.Timestamp(r["kickoff_utc"])).total_seconds() / 86400.0, 1.5)
            eq_l = float(r["minutes_played"]) * 0.95
            n_atl = (float(r["atl_eq"]) + eq_l) * math.exp(-dd / 7.0)
            n_ctl = max((float(r["ctl_eq"]) + eq_l / 4.0) * math.exp(-dd / 28.0), 10.0)
            n_acwr = clamp(n_atl / max(n_ctl, 10.0), 0.2, 2.8)
            n_fresh = clamp(100.0 - 0.35 * n_atl - 14.0 * max(n_acwr - 1.25, 0.0), 10.0, 100.0)
            next_cols["next_ko"].append(r["team_next_ko"])
            next_cols["delta_days"].append(round(dd, 2))
            next_cols["next_atl_eq"].append(round(n_atl, 3))
            next_cols["next_ctl_eq"].append(round(n_ctl, 3))
            next_cols["next_acwr"].append(round(n_acwr, 4))
            next_cols["next_rest_hours"].append(round(dd * 24.0, 2))
            next_cols["next_freshness_pre"].append(round(n_fresh, 2))
            next_cols["next_effort_mu_pre"].append(round(float(r["effort_mu_pre"]) * 0.88, 4))
            next_cols["next_effort_obs_z"].append(np.nan)
            next_cols["next_minutes_played"].append(0)
            next_cols["next_u_curr"].append(float(r["u_next"]))
            next_cols["next_u_next"].append(0.50)
            next_cols["next_hours_to_next"].append(168.0)
            next_cols["next_z_duels_density_exp"].append(0.0)
            next_cols["next_poss_expected"].append(float(r["poss_expected"]))

    for k, vals in next_cols.items():
        df[k] = vals

    df = df.sort_values(["kickoff_utc", "match_id", "team_id", "player_id"]).reset_index(drop=True)
    if training_cache is not None:
        training_cache.save_dataframe(scope_tag, db_fp, panel_cache_name, df)

    meta = {
        "cache_hit": False,
        "db_fingerprint": db_fp,
        "rows": int(len(df)),
        "unique_matches": int(df["match_id"].nunique()),
        "unique_players": int(df["player_id"].nunique()),
        "action_counts": {str(k): int(v) for k, v in df["action"].value_counts().to_dict().items()},
        "new_injury_onsets": int(df["new_injury_onset"].sum()),
        "unobserved_gap_rows": int(df["has_unobserved_intervening_match"].sum()),
    }
    logger.info("Built V6.0 Stage-E player MDP raw panel: %s", meta)
    return df, meta

