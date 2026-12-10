from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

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
