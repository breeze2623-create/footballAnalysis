from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from src.common.logging_setup import get_logger
from src.common.paths import get_features_dir, get_models_dir

logger = get_logger("storage.cache_store")

FEATURE_PANEL_VERSION = "2.5.2"
MODEL_CACHE_VERSION = "2.5.2"


def _safe_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(text)).strip("_") or "default"


def _cutoff_tag(cutoff_utc: Optional[datetime]) -> str:
    if cutoff_utc is None:
        return "full"
    return cutoff_utc.replace(tzinfo=None).strftime("%Y%m%dT%H%M%S")


def _write_df_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame to Parquet via DuckDB's built-in C++ Parquet writer (zero extra Python deps)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    export_df = df.copy()
    # Ensure nullable numeric/datetime columns have concrete types for Parquet
    if "rest_hours" in export_df.columns:
        export_df["rest_hours"] = pd.to_numeric(export_df["rest_hours"], errors="coerce")
    if "kickoff_utc" in export_df.columns:
        export_df["kickoff_utc"] = pd.to_datetime(export_df["kickoff_utc"]).dt.tz_localize(None)
    if "kickoff_dt" in export_df.columns:
        export_df["kickoff_dt"] = pd.to_datetime(export_df["kickoff_dt"]).dt.tz_localize(None)

    escaped = str(path).replace("'", "''")
    conn = duckdb.connect(":memory:")
    try:
        conn.register("_pq_out", export_df)
        conn.execute(f"COPY _pq_out TO '{escaped}' (FORMAT PARQUET)")
    finally:
        conn.close()


def _read_df_parquet(path: Path) -> pd.DataFrame:
    escaped = str(path).replace("'", "''")
    conn = duckdb.connect(":memory:")
    try:
        df = conn.execute(f"SELECT * FROM read_parquet('{escaped}')").df()
    finally:
        conn.close()
    if "kickoff_utc" in df.columns:
        df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"]).dt.tz_localize(None)
    if "kickoff_dt" in df.columns:
        df["kickoff_dt"] = pd.to_datetime(df["kickoff_dt"]).dt.tz_localize(None)
    return df


def _serialize_pstate(pstate: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pid, st in pstate.items():
        rec = dict(st)
        rec["last_ko"] = st["last_ko"].isoformat() if st.get("last_ko") is not None else None
        rec["k_x"] = np.asarray(st["k_x"], dtype=float).tolist()
        rec["k_P"] = np.asarray(st["k_P"], dtype=float).tolist()
        rec["load_hist"] = [
            {**lh, "ko_dt": lh["ko_dt"].isoformat()}
            for lh in st.get("load_hist", [])
        ]
        out[str(int(pid))] = rec
    return out


def _deserialize_pstate(raw: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for pid_str, st in raw.items():
        rec = dict(st)
        rec["last_ko"] = datetime.fromisoformat(st["last_ko"]) if st.get("last_ko") else None
        rec["k_x"] = np.asarray(st["k_x"], dtype=float)
        rec["k_P"] = np.asarray(st["k_P"], dtype=float)
        rec["load_hist"] = [
            {**lh, "ko_dt": datetime.fromisoformat(lh["ko_dt"])}
            for lh in st.get("load_hist", [])
        ]
        out[int(pid_str)] = rec
    return out


class FeatureCacheStore:
    """
    L3 Gold Reusable Feature Store (DuckDB-native Parquet + serialized causal Kalman state).
    Strictly keyed by `(scope, db_fingerprint_upto_cutoff, feature_version, cutoff_tag)` so
    any upstream mutation invalidates automatically and future matches can NEVER leak.
    """

    def __init__(self, features_dir: Optional[Path] = None):
        self.features_dir = Path(features_dir) if features_dir is not None else get_features_dir()
        self.features_dir.mkdir(parents=True, exist_ok=True)

    def _stem(self, scope: str, fingerprint: str, cutoff_utc: Optional[datetime]) -> Path:
        name = f"{_safe_key(scope)}_{_safe_key(fingerprint)}_v{FEATURE_PANEL_VERSION}_{_cutoff_tag(cutoff_utc)}"
        return self.features_dir / name

    def load_causal_panel(
        self,
        scope: str,
        fingerprint: str,
        cutoff_utc: Optional[datetime] = None,
    ) -> Optional[Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], pd.DataFrame]]:
        stem = self._stem(scope, fingerprint, cutoff_utc)
        pq_path = stem.with_suffix(".parquet")
        state_path = stem.with_suffix(".state.json")
        meta_path = stem.with_suffix(".meta.json")
        unavail_path = stem.with_suffix(".unavail.parquet")

        if not (meta_path.exists() and state_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") != fingerprint or meta.get("feature_version") != FEATURE_PANEL_VERSION:
                return None
            if meta.get("is_empty"):
                panel_df = pd.DataFrame()
            else:
                if not pq_path.exists():
                    return None
                panel_df = _read_df_parquet(pq_path)
            pstate = _deserialize_pstate(json.loads(state_path.read_text(encoding="utf-8")))
            df_unavail = _read_df_parquet(unavail_path) if unavail_path.exists() else pd.DataFrame()
            logger.info("FeatureCache HIT: %s (rows=%d)", stem.name, len(panel_df))
            return panel_df, pstate, df_unavail
        except Exception as e:
            logger.warning("FeatureCache read error (%s), recomputing: %s", stem.name, e)
            return None

    def save_causal_panel(
        self,
        scope: str,
        fingerprint: str,
        panel_df: pd.DataFrame,
        pstate: Dict[int, Dict[str, Any]],
        df_unavail: Optional[pd.DataFrame] = None,
        cutoff_utc: Optional[datetime] = None,
    ) -> Path:
        stem = self._stem(scope, fingerprint, cutoff_utc)
        pq_path = stem.with_suffix(".parquet")
        state_path = stem.with_suffix(".state.json")
        meta_path = stem.with_suffix(".meta.json")
        unavail_path = stem.with_suffix(".unavail.parquet")

        is_empty = panel_df.empty
        if not is_empty:
            _write_df_parquet(panel_df, pq_path)
        if df_unavail is not None and not df_unavail.empty:
            _write_df_parquet(df_unavail, unavail_path)
        state_path.write_text(
            json.dumps(_serialize_pstate(pstate), ensure_ascii=False),
            encoding="utf-8",
        )
        meta = {
            "scope": scope,
            "fingerprint": fingerprint,
            "feature_version": FEATURE_PANEL_VERSION,
            "cutoff_tag": _cutoff_tag(cutoff_utc),
            "is_empty": is_empty,
            "rows": int(len(panel_df)),
            "players": int(len(pstate)),
            "saved_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("FeatureCache SAVED: %s (rows=%d, players=%d)", stem.name, len(panel_df), len(pstate))
        return pq_path if not is_empty else meta_path


class ModelCacheStore:
    """
    L4 Reusable ML Backtest & Conformal Calibration Cache.
    Keyed strictly by `(scope, fingerprint, model_version, cutoff_tag)`.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir) if models_dir is not None else get_models_dir()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, scope: str, fingerprint: str, cutoff_utc: Optional[datetime]) -> Path:
        name = f"bt_{_safe_key(scope)}_{_safe_key(fingerprint)}_v{MODEL_CACHE_VERSION}_{_cutoff_tag(cutoff_utc)}.json"
        return self.models_dir / name

    def load_backtest(
        self,
        scope: str,
        fingerprint: str,
        cutoff_utc: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        p = self._path(scope, fingerprint, cutoff_utc)
        if not p.exists():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if doc.get("fingerprint") != fingerprint or doc.get("model_version") != MODEL_CACHE_VERSION:
                return None
            logger.info("ModelCache HIT: %s (champion=%s)", p.name, doc.get("payload", {}).get("champion"))
            return doc.get("payload")
        except Exception as e:
            logger.warning("ModelCache read error (%s), recomputing: %s", p.name, e)
            return None

    def save_backtest(
        self,
        scope: str,
        fingerprint: str,
        backtest_clean: Dict[str, Any],
        cutoff_utc: Optional[datetime] = None,
    ) -> Path:
        p = self._path(scope, fingerprint, cutoff_utc)
        payload = {k: v for k, v in backtest_clean.items() if k != "oof_df"}
        doc = {
            "scope": scope,
            "fingerprint": fingerprint,
            "model_version": MODEL_CACHE_VERSION,
            "cutoff_tag": _cutoff_tag(cutoff_utc),
            "saved_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "payload": payload,
        }
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("ModelCache SAVED: %s (champion=%s)", p.name, payload.get("champion"))
        return p

    def _artifact_path(self, scope: str, fingerprint: str, cutoff_utc: Optional[datetime]) -> Path:
        name = f"art_{_safe_key(scope)}_{_safe_key(fingerprint)}_v{MODEL_CACHE_VERSION}_{_cutoff_tag(cutoff_utc)}.json"
        return self.models_dir / name

    def load_json_artifact(
        self,
        scope: str,
        fingerprint: str,
        cutoff_utc: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        p = self._artifact_path(scope, fingerprint, cutoff_utc)
        if not p.exists():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if doc.get("fingerprint") != fingerprint or doc.get("model_version") != MODEL_CACHE_VERSION:
                return None
            logger.debug("ModelCache artifact HIT: %s", p.name)
            payload = doc.get("payload")
            return payload if isinstance(payload, dict) else None
        except Exception as e:
            logger.warning("ModelCache artifact read error (%s), recomputing: %s", p.name, e)
            return None

    def save_json_artifact(
        self,
        scope: str,
        fingerprint: str,
        payload: Dict[str, Any],
        cutoff_utc: Optional[datetime] = None,
    ) -> Path:
        p = self._artifact_path(scope, fingerprint, cutoff_utc)
        doc = {
            "scope": scope,
            "fingerprint": fingerprint,
            "model_version": MODEL_CACHE_VERSION,
            "cutoff_tag": _cutoff_tag(cutoff_utc),
            "saved_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "payload": payload,
        }
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        logger.debug("ModelCache artifact SAVED: %s", p.name)
        return p


class TrainingSetCacheStore:
    """
    L3 Gold Reusable ML Training Dataset Store (Parquet).
    Persists causal match & player training panels keyed by `(scope, dataset_fingerprint, version)`
    so Engine 4 Optuna experiments & re-runs reuse precomputed causal features across runs.
    """

    TRAINING_SET_VERSION = "4.0.0"

    def __init__(self, training_sets_dir: Optional[Path] = None):
        from src.common.paths import get_training_sets_dir

        self.training_sets_dir = (
            Path(training_sets_dir) if training_sets_dir is not None else get_training_sets_dir()
        )
        self.training_sets_dir.mkdir(parents=True, exist_ok=True)

    def _stem(self, scope: str, fingerprint: str, panel_name: str) -> Path:
        fname = f"ts_{_safe_key(scope)}_{_safe_key(panel_name)}_{_safe_key(fingerprint)}_v{self.TRAINING_SET_VERSION}"
        return self.training_sets_dir / fname

    def load_dataframe(self, scope: str, fingerprint: str, panel_name: str) -> Optional[pd.DataFrame]:
        stem = self._stem(scope, fingerprint, panel_name)
        pq_path = stem.with_suffix(".parquet")
        meta_path = stem.with_suffix(".meta.json")
        if not (pq_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") != fingerprint or meta.get("version") != self.TRAINING_SET_VERSION:
                return None
            df = _read_df_parquet(pq_path)
            logger.info("TrainingSetCache HIT: %s (rows=%d)", stem.name, len(df))
            return df
        except Exception as e:
            logger.warning("TrainingSetCache read error (%s): %s", stem.name, e)
            return None

    def save_dataframe(self, scope: str, fingerprint: str, panel_name: str, df: pd.DataFrame) -> Path:
        stem = self._stem(scope, fingerprint, panel_name)
        pq_path = stem.with_suffix(".parquet")
        meta_path = stem.with_suffix(".meta.json")
        if not df.empty:
            _write_df_parquet(df, pq_path)
        meta = {
            "scope": scope,
            "panel_name": panel_name,
            "fingerprint": fingerprint,
            "version": self.TRAINING_SET_VERSION,
            "rows": int(len(df)),
            "saved_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("TrainingSetCache SAVED: %s (rows=%d)", stem.name, len(df))
        return pq_path if not df.empty else meta_path


class CacheManager:
    """Safely inspect or clear ONLY L3/L4 derived caches (never touches reference/raw/duckdb/experiments/snapshots)."""

    def __init__(self, features_dir: Optional[Path] = None, models_dir: Optional[Path] = None):
        self.features_dir = Path(features_dir) if features_dir is not None else get_features_dir()
        self.models_dir = Path(models_dir) if models_dir is not None else get_models_dir()

    def status(self) -> Dict[str, Any]:
        f_files = [p for p in self.features_dir.rglob("*") if p.is_file()] if self.features_dir.exists() else []
        m_files = [p for p in self.models_dir.rglob("*") if p.is_file()] if self.models_dir.exists() else []
        return {
            "features_dir": str(self.features_dir),
            "feature_cache_files": len(f_files),
            "feature_cache_bytes": sum(p.stat().st_size for p in f_files),
            "models_dir": str(self.models_dir),
            "model_cache_files": len(m_files),
            "model_cache_bytes": sum(p.stat().st_size for p in m_files),
        }

    def clear(self) -> Dict[str, int]:
        removed_f = 0
        removed_m = 0
        if self.features_dir.exists():
            for p in list(self.features_dir.rglob("*")):
                if p.is_file():
                    p.unlink()
                    removed_f += 1
        if self.models_dir.exists():
            for p in list(self.models_dir.rglob("*")):
                if p.is_file():
                    p.unlink()
                    removed_m += 1
        logger.info("Cleared derived caches: features=%d, models=%d", removed_f, removed_m)
        return {"features_removed": removed_f, "models_removed": removed_m}
