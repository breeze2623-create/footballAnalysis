"""Backwards-compatible shim delegating CLI commands to `src.app.cli`."""
from src.app.cli import (  # noqa: F401
    build_parser,
    cmd_analyze,
    cmd_backtest_fatigue,
    cmd_cache,
    cmd_doctor,
    cmd_match,
    cmd_rebuild_db,
    cmd_sync,
    cmd_sync_corpus,
    cmd_verify,
    load_cfg,
    main,
)

if __name__ == "__main__":
    main()
