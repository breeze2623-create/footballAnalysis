from io import StringIO
import json
from pathlib import Path

from src.common.logging_setup import (
    RunAuditRecorder,
    get_logger,
    reset_logging,
    setup_logging,
)


def test_decoupled_logging_routes_layers_and_keeps_stdout_clean(tmp_path, monkeypatch, capsys):
    """Logs must write strictly into FOOTBALL_QUANT_LOG_DIR categorized subdirs and stderr, never stdout."""
    log_root = tmp_path / "external_logs"
    monkeypatch.setenv("FOOTBALL_QUANT_LOG_DIR", str(log_root))

    err_buf = StringIO()
    run_id = setup_logging(log_level="INFO", console=True, console_stream=err_buf)
    try:
        get_logger("app.cli").info("app layer started")
        get_logger("engine.ml").info("engine computation step")
        get_logger("ingestion.fotmob").warning("scraper retry warning")
        get_logger("storage.cache").info("cache initialized")

        with RunAuditRecorder(cmd="analyze", team="ac_milan", log_root=log_root, run_id=run_id) as audit:
            audit.record("phase_complete", stage="engine1", matches=5)
    finally:
        reset_logging()

    # stdout must remain 100% pure (zero log leakage!)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"run={run_id}" in err_buf.getvalue()

    # Each layer has its own isolated log file under external_logs/
    for layer, expected_msg in (
        ("app", "app layer started"),
        ("engine", "engine computation step"),
        ("ingestion", "scraper retry warning"),
        ("storage", "cache initialized"),
    ):
        log_file = log_root / layer / f"{layer}.log"
        assert log_file.exists(), f"Missing layer log: {log_file}"
        txt = log_file.read_text(encoding="utf-8")
        assert expected_msg in txt
        assert f"run={run_id}" in txt

    # Structured JSONL run audit trail exists and is valid JSON per line
    run_files = list((log_root / "runs").glob(f"*_analyze_{run_id}.jsonl"))
    assert len(run_files) == 1
    records = [json.loads(line) for line in run_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    events = [r["event"] for r in records]
    assert events == ["run_start", "phase_complete", "run_complete"]
    assert records[-1]["status"] == "OK"
    assert records[-1]["duration_ms"] >= 0.0
    assert all(r["run_id"] == run_id for r in records)


def test_run_audit_recorder_logs_errors_cleanly(tmp_path):
    log_root = tmp_path / "err_logs"
    try:
        with RunAuditRecorder(cmd="sync", team="ac_milan", log_root=log_root, run_id="err01"):
            raise RuntimeError("simulated network outage")
    except RuntimeError:
        pass

    run_files = list((log_root / "runs").glob("*_sync_err01.jsonl"))
    assert len(run_files) == 1
    records = [json.loads(line) for line in run_files[0].read_text(encoding="utf-8").splitlines()]
    assert records[-1]["event"] == "run_error"
    assert records[-1]["status"] == "ERROR"
    assert records[-1]["error_type"] == "RuntimeError"
    assert "simulated network outage" in records[-1]["error_message"]
