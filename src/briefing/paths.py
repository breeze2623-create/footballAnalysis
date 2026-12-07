"""Committed fixture paths for offline acceptance (raw/ is gitignored)."""
from __future__ import annotations

from pathlib import Path

FT_FIXTURE = Path("data/fixtures/match_5749770_ft.json")
FT_RAW = Path("data/raw/match_5749770_ft.json")
HT_ANALYZER = Path("outputs/ac_milan_vs_parma_ht_20261206.json")
AUDIT = Path("outputs/ac_milan_vs_parma_audit_20261206.json")


def resolve_ft_snapshot() -> str:
    if FT_FIXTURE.exists():
        return str(FT_FIXTURE)
    if FT_RAW.exists():
        return str(FT_RAW)
    raise FileNotFoundError(
        "缺少 FT 快照：请提供 data/fixtures/match_5749770_ft.json（可提交）"
        "或 data/raw/match_5749770_ft.json（本地 raw）"
    )
