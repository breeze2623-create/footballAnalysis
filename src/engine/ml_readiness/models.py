from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor

from src.common.math_utils import clamp as _clamp


class SignConstrainedHierarchicalRidge:
    """
    Bayesian Prior-Centered, Physiologically Sign-Constrained Ridge Regression
    with Empirical-Bayes player random intercepts & fatigue sensitivity slopes.
    Never violates monotone sports-science signs even in cold-start regimes.
    """

    def __init__(
        self,
        feature_names: List[str],
        monotone_cst: List[int],
        prior_w: np.ndarray,
        alpha: float = 25.0,
    ):
        self.feature_names = feature_names
        self.monotone_cst = monotone_cst
        self.prior_w = np.asarray(prior_w, dtype=float)
        self.alpha = float(alpha)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.coef_: np.ndarray = self.prior_w.copy()
        self.intercept_: float = 0.0
        self.player_intercepts_: Dict[int, float] = {}
        self.player_atl_slopes_: Dict[int, float] = {}
        self.fitted_n_: int = 0

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return (X - self.mean_) / self.std_

    def fit(self, df: pd.DataFrame, target_col: str = "y_ath") -> "SignConstrainedHierarchicalRidge":
        sub = df[df["minutes_played"] >= 30].copy()
        self.fitted_n_ = len(sub)
        if self.fitted_n_ < 15:
            self.mean_ = np.zeros(len(self.feature_names), dtype=float)
            self.std_ = np.ones(len(self.feature_names), dtype=float)
            self.coef_ = self.prior_w.copy()
            self.intercept_ = 0.0
            return self

        X_raw = sub[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        y = sub[target_col].fillna(0.0).to_numpy(dtype=float)
        self.mean_ = X_raw.mean(axis=0)
        std = X_raw.std(axis=0)
        self.std_ = np.where(std < 1e-6, 1.0, std)
        Xs = self._standardize(X_raw)

        n_f = len(self.feature_names)
        sqrt_a = math.sqrt(self.alpha)
        A_top = np.hstack([Xs, np.ones((len(Xs), 1), dtype=float)])
        A_reg = np.hstack([sqrt_a * np.eye(n_f, dtype=float), np.zeros((n_f, 1), dtype=float)])
        A = np.vstack([A_top, A_reg])
        b_vec = np.concatenate([y, sqrt_a * self.prior_w])

        lb = np.array([0.0 if c > 0 else -np.inf for c in self.monotone_cst] + [-1.0], dtype=float)
        ub = np.array([0.0 if c < 0 else np.inf for c in self.monotone_cst] + [1.0], dtype=float)
        res = lsq_linear(A, b_vec, bounds=(lb, ub), method="trf")
        self.coef_ = res.x[:n_f]
        self.intercept_ = float(res.x[n_f])

        preds_global = Xs @ self.coef_ + self.intercept_
        resid = y - preds_global
        atl_idx = self.feature_names.index("atl_eq_scaled") if "atl_eq_scaled" in self.feature_names else 0
        atl_z = Xs[:, atl_idx]

        self.player_intercepts_ = {}
        self.player_atl_slopes_ = {}
        pids = sub["player_id"].to_numpy()
        for pid in np.unique(pids):
            mask = pids == pid
            n_p = int(mask.sum())
            if n_p < 3:
                continue
            r_p = resid[mask]
            self.player_intercepts_[int(pid)] = float(_clamp(r_p.sum() / (n_p + 20.0), -0.20, 0.20))
            az_p = atl_z[mask]
            denom = float(np.dot(az_p, az_p)) + 16.0
            slope_p = float(np.dot(az_p, r_p) / denom)
            self.player_atl_slopes_[int(pid)] = float(_clamp(slope_p, -0.15, 0.0))

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.array([], dtype=float)
        X_raw = df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        Xs = self._standardize(X_raw)
        base = Xs @ self.coef_ + self.intercept_
        atl_idx = self.feature_names.index("atl_eq_scaled") if "atl_eq_scaled" in self.feature_names else 0
        atl_z = Xs[:, atl_idx]
        adj = np.zeros(len(df), dtype=float)
        if "player_id" in df.columns:
            for i, pid in enumerate(df["player_id"].to_numpy()):
                p_int = self.player_intercepts_.get(int(pid), 0.0)
                p_slp = self.player_atl_slopes_.get(int(pid), 0.0)
                adj[i] = p_int + p_slp * atl_z[i]
        return np.clip(base + adj, -2.5, 2.5)

    def explain_row(self, row_df: pd.DataFrame) -> Dict[str, float]:
        """Exact additive feature contributions on standardized scale for transparent interpretability."""
        X_raw = row_df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        Xs = self._standardize(X_raw)[0]
        return {name: round(float(Xs[i] * self.coef_[i]), 4) for i, name in enumerate(self.feature_names)}


class MonotoneHistGBMReadiness:
    """Physiologically monotone-constrained HistGradientBoostingRegressor for nonlinear thresholds."""

    def __init__(self, feature_names: List[str], monotone_cst: List[int]):
        self.feature_names = feature_names
        self.monotone_cst = monotone_cst
        self.model: Optional[HistGradientBoostingRegressor] = None
        self.fitted_n_: int = 0

    def fit(self, df: pd.DataFrame, target_col: str = "y_ath") -> "MonotoneHistGBMReadiness":
        sub = df[df["minutes_played"] >= 30].copy()
        self.fitted_n_ = len(sub)
        if self.fitted_n_ < 200:
            self.model = None
            return self
        X = sub[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        y = sub[target_col].fillna(0.0).to_numpy(dtype=float)
        self.model = HistGradientBoostingRegressor(
            monotonic_cst=self.monotone_cst,
            max_depth=3,
            min_samples_leaf=30,
            l2_regularization=6.0,
            max_iter=80,
            learning_rate=0.04,
            random_state=42,
        )
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty or self.model is None:
            return np.zeros(len(df), dtype=float)
        X = df[self.feature_names].fillna(0.0).to_numpy(dtype=float)
        return np.clip(self.model.predict(X), -2.5, 2.5)
