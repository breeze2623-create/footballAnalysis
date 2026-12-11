from __future__ import annotations

import copy

from src.app.services.compatibility_service import (
    capture_current_contract_snapshot,
    format_breaking_change_approval_notice,
    run_compatibility_check,
)
from src.contracts.param_protocol import BreakingChangeLevel


def test_current_v4_contracts_pass_compatibility_gate():
    """Frozen baseline vs live V6.0 code must pass with zero L2 breaking issues (L0_PARAM or strictly additive L1_ADDITIVE)."""
    rep = run_compatibility_check()
    assert rep.status in ("PASS", "PASS_WITH_ADDITIONS")
    assert rep.max_level in (BreakingChangeLevel.L0_PARAM, BreakingChangeLevel.L1_ADDITIVE)
    assert rep.requires_user_confirmation is False
    assert rep.summary["l2_count"] == 0


def test_additive_l1_change_auto_passes_with_notice():
    """Adding a new optional facade param or capability is classified L1_ADDITIVE and never blocks."""
    base = capture_current_contract_snapshot()
    cand = copy.deepcopy(base)
    cand["facade_methods"]["run_preview_snapshot"]["params"].append(
        {"name": "new_optional_flag", "required": False, "kind": "KEYWORD_ONLY"}
    )
    cand["engines"]["engine3_tactical"]["provides"].append("tactical.referee_strictness")
    rep = run_compatibility_check(baseline_snapshot=base, candidate_snapshot=cand)
    assert rep.status == "PASS_WITH_ADDITIONS"
    assert rep.max_level == BreakingChangeLevel.L1_ADDITIVE
    assert rep.requires_user_confirmation is False
    assert rep.summary["l1_count"] >= 2


def test_l2_breaking_changes_block_and_require_user_approval():
    """Removing contract fields, adding required facade args, or out-of-bounds params must hard-block with approval sheet."""
    base = capture_current_contract_snapshot()
    cand = copy.deepcopy(base)
    # 1. Remove a field from EngineRunSnapshot
    cand["dataclass_fields"]["EngineRunSnapshot"].remove("factor_ledger")
    # 2. Add a required parameter to QuantEngineFacade.run_preview_snapshot
    cand["facade_methods"]["run_preview_snapshot"]["params"].append(
        {"name": "mandatory_breaking_arg", "required": True, "kind": "POSITIONAL_OR_KEYWORD"}
    )
    rep = run_compatibility_check(
        baseline_snapshot=base,
        candidate_snapshot=cand,
        candidate_param_overrides={
            "engine_simulation": {"dixon_coles_rho": 0.99},  # violates [-0.18, 0.05]
            "engine2_schedule_mod": {"short_rest_72h_delta": +0.05},  # violates negative monotonic sign
        },
    )
    assert rep.status == "NEEDS_USER_APPROVAL"
    assert rep.max_level == BreakingChangeLevel.L2_BREAKING
    assert rep.requires_user_confirmation is True
    codes = {i.code for i in rep.issues if i.level == BreakingChangeLevel.L2_BREAKING}
    assert "CONTRACT_FIELD_REMOVED" in codes
    assert "FACADE_REQUIRED_PARAM_ADDED" in codes
    assert "PARAM_OUT_OF_PHYSICAL_BOUNDS" in codes
    assert "PARAM_MONOTONIC_SIGN_VIOLATION" in codes

    notice = format_breaking_change_approval_notice(rep)
    assert "提前确认单" in notice
    assert "CONTRACT_FIELD_REMOVED" in notice
