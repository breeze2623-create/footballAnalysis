"""Backwards-compatible shim pointing to the read-only V2.1 Engine 2 kernel at `src.engine.v21.engine2_fatigue`."""
from src.engine.v21.engine2_fatigue import (  # noqa: F401
    _haversine_km,
    run_engine2,
)
