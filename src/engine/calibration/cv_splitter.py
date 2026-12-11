from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from typing import List, Sequence

import pandas as pd


@dataclass(frozen=True)
class PurgedFold:
    """Single chronologically ordered expanding-window CV fold with purge embargo."""

    fold_index: int
    train_cutoff_utc: pd.Timestamp
    val_start_utc: pd.Timestamp
    val_end_utc: pd.Timestamp
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]


def build_purged_expanding_folds(
    kickoff_series: pd.Series,
    n_folds: int = 5,
    min_train_fraction: float = 0.35,
    min_train_rows: int = 20,
    embargo_days: int = 3,
) -> List[PurgedFold]:
    """
    Build strictly chronological purged expanding-window walk-forward folds.
    Guarantees:
      1) Every training row satisfies `kickoff_utc < val_start_utc - embargo_days` (when feasible)
         or strictly `< val_start_utc` when date density is very tight.
      2) Validation windows are strictly disjoint and ordered in time.
      3) Zero future data can ever enter training or in-fold scaling.
    """
    if kickoff_series is None or len(kickoff_series) == 0:
        return []

    ts = pd.to_datetime(kickoff_series).dt.tz_localize(None)
    norm_dates = ts.dt.normalize()
    unique_dates = sorted(norm_dates.unique())
    if len(unique_dates) < 3:
        return []

    n_total = len(ts)
    eff_min_train = max(int(n_total * float(min_train_fraction)), int(min_train_rows))
    eff_min_train = min(eff_min_train, max(n_total - 2, 1))

    start_idx = 0
    for i, d in enumerate(unique_dates):
        if int((norm_dates < d).sum()) >= eff_min_train:
            start_idx = i
            break
    if start_idx == 0 or start_idx >= len(unique_dates):
        start_idx = max(1, len(unique_dates) // 2)

    val_dates = unique_dates[start_idx:]
    if not val_dates:
        return []

    k_folds = max(1, min(int(n_folds), len(val_dates)))
    chunk_size = max(1, math.ceil(len(val_dates) / k_folds))
    chunks: Sequence[List[pd.Timestamp]] = [
        list(val_dates[i : i + chunk_size]) for i in range(0, len(val_dates), chunk_size)
    ]

    embargo_td = timedelta(days=max(int(embargo_days), 0))
    folds: List[PurgedFold] = []
    for f_idx, ch in enumerate(chunks):
        v_start = pd.Timestamp(ch[0])
        v_end = pd.Timestamp(ch[-1]) + timedelta(hours=23, minutes=59, seconds=59)
        purged_cut = v_start - embargo_td

        tr_mask = ts < purged_cut
        if int(tr_mask.sum()) < max(10, min_train_rows // 2):
            # Fallback to strict zero-overlap cutoff when calendar spacing is dense
            purged_cut = v_start
            tr_mask = ts < purged_cut
        val_mask = (ts >= v_start) & (ts <= v_end)

        tr_idx = tuple(int(i) for i in ts.index[tr_mask].tolist())
        val_idx = tuple(int(i) for i in ts.index[val_mask].tolist())
        if tr_idx and val_idx:
            folds.append(
                PurgedFold(
                    fold_index=f_idx,
                    train_cutoff_utc=purged_cut,
                    val_start_utc=v_start,
                    val_end_utc=v_end,
                    train_indices=tr_idx,
                    val_indices=val_idx,
                )
            )
    return folds


def purge_mdp_transitions(
    df: pd.DataFrame,
    val_start_utc: pd.Timestamp,
    *,
    injury_window_days: float = 10.5,
) -> pd.DataFrame:
    """
    Strictly causal Stage-E MDP transition purging (R2-P0-1):
      - NEVER silently falls back to embargo=0.
      - Retains absorbing terminal injury transitions (`new_injury_onset_t == True`, `done_t == 1`)
        whenever `injury_obs_utc < val_start_utc` — EVEN WHEN `ko_next is NaT` (season-ending injuries!).
      - Retains healthy transitions (`done_t == 0`) iff:
          1) `ko_t < val_start_utc`
          2) `not injury_label_censored_t` (recomputed dynamically against `val_start_utc`)
          3) `team_next_ko < val_start_utc` (strictly using team's next official fixture timestamp)
          4) `not has_unobserved_intervening_match`
    """
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    cut = pd.Timestamp(val_start_utc).tz_localize(None)
    ko_t = pd.to_datetime(df["kickoff_utc"]).dt.tz_localize(None)
    team_next_ko = pd.to_datetime(df["team_next_ko"], errors="coerce").dt.tz_localize(None)

    inj_sub = df["injured_sub_out"].fillna(False).astype(bool) if "injured_sub_out" in df.columns else pd.Series(False, index=df.index)
    inj_unav = df["inj_unavail_within_10_5d"].fillna(False).astype(bool) if "inj_unavail_within_10_5d" in df.columns else pd.Series(False, index=df.index)
    inj_obs_ts = pd.to_datetime(df["injury_obs_utc"], errors="coerce").dt.tz_localize(None) if "injury_obs_utc" in df.columns else ko_t

    # Strictly causal new injury observation strictly before cutoff
    inj_unav_before_cut = inj_unav & inj_obs_ts.notna() & (inj_obs_ts < cut)
    new_inj_before_cut = (inj_sub & (ko_t < cut)) | inj_unav_before_cut

    # Decoupled right-censoring (never requires ko_next to be non-null)
    horizon_gap_days = (cut - ko_t).dt.total_seconds() / 86400.0
    inj_censored = (~inj_sub) & (~inj_unav_before_cut) & (horizon_gap_days < float(injury_window_days))

    has_gap = (
        df["has_unobserved_intervening_match"].fillna(False).astype(bool)
        if "has_unobserved_intervening_match" in df.columns
        else pd.Series(False, index=df.index)
    )

    keep_terminal_injury = new_inj_before_cut & (ko_t < cut)
    keep_healthy = (
        (~new_inj_before_cut)
        & (ko_t < cut)
        & (~inj_censored)
        & team_next_ko.notna()
        & (team_next_ko < cut)
        & (~has_gap)
    )

    out = df[keep_terminal_injury | keep_healthy].copy()
    if not out.empty:
        out["new_injury_onset"] = keep_terminal_injury.loc[out.index].astype(bool)
        out["done_t"] = out["new_injury_onset"].astype(int)
        out["injury_label_censored"] = False
    return out

