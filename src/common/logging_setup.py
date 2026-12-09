from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional
import uuid

from src.common.paths import get_log_dir, get_log_root

RUN_ID_VAR: ContextVar[str] = ContextVar("fq_run_id", default="-")
_LOG_CATEGORIES = ("app", "engine", "ingestion", "storage")
_CONFIGURED_ROOT: Optional[Path] = None


class _RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = RUN_ID_VAR.get("-")
        return True


def get_run_id() -> str:
    return RUN_ID_VAR.get("-")


def set_run_id(run_id: Optional[str] = None) -> str:
    rid = run_id or uuid.uuid4().hex[:10]
    RUN_ID_VAR.set(rid)
    return rid


def get_logger(name: str) -> logging.Logger:
    """Return a logger strictly under the `fq.*` namespace so layer handlers capture it cleanly."""
    if name.startswith("fq.") or name == "fq":
        return logging.getLogger(name)
    cleaned = name.removeprefix("src.")
    return logging.getLogger(f"fq.{cleaned}")


def _close_logger_handlers(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass


def reset_logging() -> None:
    """Close and detach all `fq` logging handlers cleanly (useful between runs or isolated tests)."""
    global _CONFIGURED_ROOT
    for lname in ["fq"] + [f"fq.{c}" for c in _LOG_CATEGORIES]:
        _close_logger_handlers(logging.getLogger(lname))
    _CONFIGURED_ROOT = None


def setup_logging(
    log_level: str = "INFO",
    log_root: Optional[Path] = None,
    console: bool = True,
    console_stream: Any = None,
    run_id: Optional[str] = None,
) -> str:
    """
    Configure decoupled file logging under `<log_root>/{app,engine,ingestion,storage}/<layer>.log`
    and console progress logging strictly to `stderr` (never polluting `stdout` JSON output).
    """
    global _CONFIGURED_ROOT
    rid = set_run_id(run_id)
    target_root = Path(log_root).expanduser().resolve() if log_root is not None else get_log_root()
    target_root.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, str(log_level or "INFO").upper(), logging.INFO)
    reset_logging()

    fmt = logging.Formatter(
        fmt="%(asctime)sZ | %(levelname)-7s | run=%(run_id)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    fmt.converter = time.gmtime
    rid_filter = _RunIdFilter()

    root_fq = logging.getLogger("fq")
    root_fq.setLevel(logging.DEBUG)
    root_fq.propagate = False

    if console:
        sh = logging.StreamHandler(console_stream if console_stream is not None else sys.stderr)
        sh.setLevel(level)
        sh.setFormatter(fmt)
        sh.addFilter(rid_filter)
        root_fq.addHandler(sh)

    # Layer-specific rotating log files under independent logs/ root
    for cat in _LOG_CATEGORIES:
        cat_dir = target_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            cat_dir / f"{cat}.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        fh.addFilter(rid_filter)
        cat_logger = logging.getLogger(f"fq.{cat}")
        cat_logger.setLevel(logging.DEBUG)
        cat_logger.propagate = True  # bubble to `fq` stderr console handler too
        cat_logger.addHandler(fh)

    _CONFIGURED_ROOT = target_root
    return rid


class RunAuditRecorder:
    """
    Context manager writing per-run structured JSONL audit records to `<log_root>/runs/`.
    Decoupled from domain logic so every CLI/service run leaves a machine-readable audit trail.
    """

    def __init__(
        self,
        cmd: str,
        team: str = "",
        log_root: Optional[Path] = None,
        run_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.cmd = cmd
        self.team = team
        self.run_id = run_id or (get_run_id() if get_run_id() != "-" else set_run_id())
        self.runs_dir = (Path(log_root).expanduser().resolve() / "runs") if log_root is not None else get_log_dir("runs")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_cmd = cmd.replace("-", "_")
        self.file_path = self.runs_dir / f"{ts}_{safe_cmd}_{self.run_id}.jsonl"
        self.extra = extra or {}
        self._t0 = 0.0

    def record(self, event: str, **fields: Any) -> None:
        entry = {
            "utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
            "run_id": self.run_id,
            "cmd": self.cmd,
            "team": self.team,
            "event": event,
            **fields,
        }
        with self.file_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def __enter__(self) -> "RunAuditRecorder":
        self._t0 = time.perf_counter()
        self.record("run_start", **self.extra)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        dur_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)
        if exc_type is None:
            self.record("run_complete", status="OK", duration_ms=dur_ms)
        else:
            self.record(
                "run_error",
                status="ERROR",
                duration_ms=dur_ms,
                error_type=exc_type.__name__,
                error_message=str(exc_val),
            )
        return False
