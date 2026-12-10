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
