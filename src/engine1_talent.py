"""Backwards-compatible shim pointing to the read-only V2.1 Engine 1 kernel at `src.engine.v21.engine1_talent`."""
from src.engine.v21.engine1_talent import (  # noqa: F401
    _compute_on_off,
    _gs_weight,
    _slice_channel,
    run_engine1,
)
