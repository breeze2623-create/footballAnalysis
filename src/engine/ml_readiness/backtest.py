from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.engine.ml_readiness.bridge import _map_readiness_and_quadrant
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel
from src.engine.ml_readiness.constants import (
    GK_FEATURES,
    GK_MONOTONE_CST,
    GK_PRIOR_W,
    OUTFIELD_FEATURES,
    OUTFIELD_MONOTONE_CST,
    OUTFIELD_PRIOR_W,
)
from src.engine.ml_readiness.models import (
    MonotoneHistGBMReadiness,
    SignConstrainedHierarchicalRidge,
)
from src.engine.ml_readiness.physiology import (
    compute_athletic_trend_score,
    compute_physiological_freshness,
)


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 5 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    val = spearmanr(y_true, y_pred).statistic
    return round(float(val), 4) if (val is not None and not math.isnan(val)) else 0.0


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> Optional[float]:
    if len(y_bin) < 10 or len(np.unique(y_bin)) < 2:
        return None
    return round(float(roc_auc_score(y_bin, score)), 4)


def run_walk_forward_backtest(
    panel: pd.DataFrame,
    min_train_rows: int = 250,
    n_folds: int = 8,
    ml_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Strict chronological expanding-window walk-forward validation across outfield appearances (>=30m).
    Compares B0, B1, M1 (SignConstrainedHierarchicalRidge), M2 (MonotoneHistGBM), and M3 (Blend),
    plus public injury-onset external validity.
    """
    mp = ml_params or {}
    alpha_out = float(mp.get("ridge_alpha_outfield", 30.0))
    eb_int_k = float(mp.get("eb_intercept_k", 20.0))
    eb_slp_k = float(mp.get("eb_slope_k", 16.0))
    gbm_depth = int(mp.get("gbm_max_depth", 3))
    gbm_leaf = int(mp.get("gbm_min_samples_leaf", 30))
    gbm_l2 = float(mp.get("gbm_l2_reg", 6.0))
    gbm_iter = int(mp.get("gbm_max_iter", 80))
    gbm_lr = float(mp.get("gbm_learning_rate", 0.04))
    m3_w = float(mp.get("m3_ridge_weight", 0.5))

    out_df = panel[(~panel["is_gk"]) & (panel["minutes_played"] >= 30) & (panel["n_prior_matches"] >= 2)].copy()
    out_df = out_df.sort_values(["kickoff_utc", "match_id", "player_id"]).reset_index(drop=True)
    if len(out_df) < 40:
        return {
            "available": False,
            "reason": f"有效外场样本不足 ({len(out_df)} < 40)，使用贝叶斯生理先验模式。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    unique_dates = sorted(out_df["kickoff_utc"].dt.normalize().unique())
    if len(unique_dates) < 4:
        return {
            "available": False,
            "reason": "时间跨度不足 4 个比赛日，跳过滚动回测。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    eff_min_train = min(min_train_rows, max(int(len(out_df) * 0.35), 25))
    start_idx = 0
    for i, d in enumerate(unique_dates):
        if int((out_df["kickoff_utc"].dt.normalize() < d).sum()) >= eff_min_train:
            start_idx = i
            break
    if start_idx == 0 or start_idx >= len(unique_dates) - 1:
        start_idx = max(1, len(unique_dates) // 2)

    test_dates = unique_dates[start_idx:]
    chunk_size = max(1, math.ceil(len(test_dates) / max(n_folds, 1)))
    date_chunks = [test_dates[i:i + chunk_size] for i in range(0, len(test_dates), chunk_size)]

    eval_records: List[pd.DataFrame] = []
    for chunk in date_chunks:
        c_start = chunk[0]
        c_end = chunk[-1]
        tr = out_df[out_df["kickoff_utc"].dt.normalize() < c_start]
        te = out_df[
            (out_df["kickoff_utc"].dt.normalize() >= c_start)
            & (out_df["kickoff_utc"].dt.normalize() <= c_end)
        ].copy()
        if tr.empty or te.empty:
            continue

        m14_std = max(float(tr["raw_mins_14d"].std()), 1.0)
        m14_mean = float(tr["raw_mins_14d"].mean())
        te["pred_B0"] = -0.35 * ((te["raw_mins_14d"] - m14_mean) / m14_std)

        tr_fresh = np.array([compute_physiological_freshness(row, False) for _, row in tr.iterrows()])
        te_fresh = np.array([compute_physiological_freshness(row, False) for _, row in te.iterrows()])
        f_std = max(float(tr_fresh.std()), 1.0)
        f_mean = float(tr_fresh.mean())
        te["freshness_eval"] = te_fresh
        te["pred_B1"] = 0.25 * ((te_fresh - f_mean) / f_std)

        m1 = SignConstrainedHierarchicalRidge(
            OUTFIELD_FEATURES,
            OUTFIELD_MONOTONE_CST,
            OUTFIELD_PRIOR_W,
            alpha=alpha_out,
            eb_intercept_k=eb_int_k,
            eb_slope_k=eb_slp_k,
        )
        m1.fit(tr)
        p_m1 = m1.predict(te)
        te["pred_M1"] = p_m1

        m2 = MonotoneHistGBMReadiness(
            OUTFIELD_FEATURES,
            OUTFIELD_MONOTONE_CST,
            max_depth=gbm_depth,
            min_samples_leaf=gbm_leaf,
            l2_regularization=gbm_l2,
            max_iter=gbm_iter,
            learning_rate=gbm_lr,
        )
        m2.fit(tr)
        p_m2 = m2.predict(te) if m2.model is not None else p_m1
        te["pred_M2"] = p_m2
        te["pred_M3"] = m3_w * p_m1 + (1.0 - m3_w) * p_m2
        eval_records.append(te)

    if not eval_records:
        return {
            "available": False,
            "reason": "回测切分后无测试样本。",
            "champion": "M1_Hierarchical_Ridge",
            "conformal_q80_sigma": 0.90,
        }

    ev = pd.concat(eval_records, ignore_index=True)
    y_true = ev["y_ath"].to_numpy(dtype=float)
    y_drop = (y_true <= -0.75).astype(int)
    y_inj = ev["injury_onset_event"].astype(int).to_numpy()

    models_meta = [
        ("B0_V21_RawMins14d", "pred_B0"),
        ("B1_PosBanister_Only", "pred_B1"),
        ("M1_Hierarchical_Ridge", "pred_M1"),
        ("M2_Monotone_HistGBM", "pred_M2"),
        ("M3_Ridge_HistGBM_Blend", "pred_M3"),
    ]
    benchmark: Dict[str, Dict[str, Any]] = {}
    for mname, col in models_meta:
        yp = ev[col].to_numpy(dtype=float)
        mae = round(float(np.mean(np.abs(y_true - yp))), 4)
        rmse = round(float(np.sqrt(np.mean((y_true - yp) ** 2))), 4)
        ic = _safe_spearman(y_true, yp)
        drop_auc = _safe_auc(y_drop, -yp)
        inj_auc = _safe_auc(y_inj, -yp)

        q20 = float(np.quantile(yp, 0.20))
        hi_risk = yp <= q20
        drop_rate_hi = float(y_drop[hi_risk].mean()) if hi_risk.any() else 0.0
        drop_rate_all = max(float(y_drop.mean()), 1e-6)
        drop_lift = round(drop_rate_hi / drop_rate_all, 2)

        inj_rate_hi = float(y_inj[hi_risk].mean()) if hi_risk.any() else 0.0
        inj_rate_all = float(y_inj.mean())
        inj_lift = round(inj_rate_hi / inj_rate_all, 2) if inj_rate_all > 0 else None

        benchmark[mname] = {
            "mae": mae,
            "rmse": rmse,
            "spearman_ic": ic,
            "drop_auroc": drop_auc,
            "top20_drop_lift": drop_lift,
            "injury_onset_auroc": inj_auc,
            "top20_injury_lift": inj_lift,
        }

    cand_names = ["M1_Hierarchical_Ridge", "M2_Monotone_HistGBM", "M3_Ridge_HistGBM_Blend"]
    if len(out_df) < 400:
        champion = "M1_Hierarchical_Ridge"
    else:
        champion = min(
            cand_names,
            key=lambda n: (benchmark[n]["mae"], -(benchmark[n]["drop_auroc"] or 0.5)),
        )

    champ_col = dict(models_meta)[champion]
    champ_pred = ev[champ_col].to_numpy(dtype=float)
    abs_res = np.abs(y_true - champ_pred)
    q80 = round(float(np.quantile(abs_res, 0.80)), 4)

    comp_scores = np.array([
        _map_readiness_and_quadrant(
            y_hat=float(champ_pred[idx]),
            freshness=float(ev["freshness_eval"].iloc[idx]),
            trend_score=compute_athletic_trend_score(ev.iloc[idx], is_gk=False),
            last_inj_out=bool(ev["last_match_injured_out"].iloc[idx]),
            ci_half_sigma=q80,
            ml_params=ml_params,
        )[0]
        for idx in range(len(ev))
    ], dtype=float)
    comp_q20 = float(np.quantile(comp_scores, 0.20))
    comp_hi = comp_scores <= comp_q20
    comp_drop_lift = round(float(y_drop[comp_hi].mean()) / max(float(y_drop.mean()), 1e-6), 2) if comp_hi.any() else 0.0
    comp_inj_lift = (
        round(float(y_inj[comp_hi].mean()) / float(y_inj.mean()), 2)
        if (comp_hi.any() and float(y_inj.mean()) > 0)
        else None
    )

    return {
        "available": True,
        "oof_samples": int(len(ev)),
        "oof_folds": int(len(eval_records)),
        "drop_events_count": int(y_drop.sum()),
        "public_injury_events_count": int(y_inj.sum()),
        "champion": champion,
        "conformal_q80_sigma": q80,
        "models": benchmark,
        "composite_readiness_oof": {
            "spearman_ic": _safe_spearman(y_true, comp_scores),
            "drop_auroc": _safe_auc(y_drop, -comp_scores),
            "top20_drop_lift": comp_drop_lift,
            "injury_onset_auroc": _safe_auc(y_inj, -comp_scores),
            "top20_injury_lift": comp_inj_lift,
        },
        "oof_df": ev,
    }


def replay_team_player_trajectories(
    conn,
    cfg: Dict[str, Any],
    player_names: Optional[List[str]] = None,
    corpus_conn=None,
    precomputed_team_panel: Optional[pd.DataFrame] = None,
    precomputed_corpus_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Chronological pre-match replay for selected players using strictly causal pre-match features at every fixture.
    When `player_names` is omitted, dynamically selects top 4 outfield minute leaders + primary GK (team-agnostic).
    """
    tid = int(cfg["fotmob_team_id"])
    team_panel = (
        precomputed_team_panel
        if precomputed_team_panel is not None
        else build_causal_feature_panel(conn, cfg)[0]
    )
    if team_panel.empty:
        return {}

    train_panel = team_panel
    if precomputed_corpus_panel is not None and len(precomputed_corpus_panel) > len(team_panel):
        train_panel = precomputed_corpus_panel
    elif corpus_conn is not None:
        cp, _ = build_causal_feature_panel(corpus_conn, cfg)
        if len(cp) > len(team_panel):
            train_panel = cp

    selected_names = list(player_names or [])
    if not selected_names:
        sub_t = team_panel[team_panel["team_id"] == tid]
        if not sub_t.empty:
            by_p = sub_t.groupby(["player_name", "is_gk"], as_index=False)["minutes_played"].sum()
            top_out = by_p[~by_p["is_gk"]].sort_values("minutes_played", ascending=False)["player_name"].head(4).tolist()
            top_gk = by_p[by_p["is_gk"]].sort_values("minutes_played", ascending=False)["player_name"].head(1).tolist()
            selected_names = top_out + top_gk

    out_tr = train_panel[~train_panel["is_gk"]]
    gk_tr = train_panel[train_panel["is_gk"]]

    target_rows = team_panel[
        (team_panel["team_id"] == tid) & (team_panel["player_name"].isin(selected_names))
    ].sort_values("kickoff_utc")

    replays: Dict[str, List[Dict[str, Any]]] = {n: [] for n in selected_names}
    for ko_ts, grp in target_rows.groupby("kickoff_utc", sort=True):
        tr_o = out_tr[out_tr["kickoff_utc"] < ko_ts]
        tr_g = gk_tr[gk_tr["kickoff_utc"] < ko_ts]
        m_o = SignConstrainedHierarchicalRidge(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST, OUTFIELD_PRIOR_W, alpha=30.0).fit(tr_o)
        m2_o = MonotoneHistGBMReadiness(OUTFIELD_FEATURES, OUTFIELD_MONOTONE_CST).fit(tr_o)
        m_g = SignConstrainedHierarchicalRidge(GK_FEATURES, GK_MONOTONE_CST, GK_PRIOR_W, alpha=20.0).fit(tr_g)

        for _, row in grp.iterrows():
            r = row.to_dict()
            is_gk = bool(r["is_gk"])
            rdf = pd.DataFrame([r])
            if is_gk:
                y_hat = float(m_g.predict(rdf)[0])
            else:
                p1 = float(m_o.predict(rdf)[0])
                y_hat = 0.5 * p1 + 0.5 * float(m2_o.predict(rdf)[0]) if m2_o.model is not None else p1
            fresh = compute_physiological_freshness(r, is_gk=is_gk)
            trend = compute_athletic_trend_score(r, is_gk=is_gk)
            readiness, _, _, tier, quad, _ = _map_readiness_and_quadrant(
                y_hat=y_hat,
                freshness=fresh,
                trend_score=trend,
                last_inj_out=bool(r["last_match_injured_out"]),
                ci_half_sigma=0.85,
            )
            replays[str(r["player_name"])].append({
                "date": str(r["kickoff_utc"])[:10],
                "opponent": str(r["opponent_name"]),
                "role": str(r["tactical_role"]),
                "mins": int(r["minutes_played"]),
                "raw_mins_14d": int(r["raw_mins_14d"]),
                "eq_mins_14d": float(r["eq_mins_14d"]),
                "atl_eq": float(r["atl_eq"]),
                "acwr": float(r["acwr"]),
                "freshness": fresh,
                "trend_score": trend,
                "pre_match_readiness": readiness,
                "risk_tier": tier,
                "quadrant": quad,
                "observed_y_ath": float(r["y_ath"]),
                "injured_sub_out_in_match": bool(r["injured_sub_out"]),
            })
    return replays
