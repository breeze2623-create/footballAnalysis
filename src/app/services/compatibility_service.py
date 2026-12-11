from __future__ import annotations

import ast
from dataclasses import fields as dc_fields
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from src.common.logging_setup import get_logger
from src.common.paths import get_project_root
from src.contracts.engine_protocol import (
    ENGINE_PROTOCOL_VERSION,
    EngineManifest,
    EngineRequest,
    EngineRunSnapshot,
    FactorContribution,
)
from src.contracts.intent_protocol import (
    AcquisitionSpec,
    DataGapReport,
    DataRequirement,
    ModelIterationSpec,
    ReportSpec,
)
from src.contracts.param_protocol import (
    AcceptanceScorecard,
    BreakingChangeLevel,
    CompatibilityIssue,
    CompatibilityReport,
    OptimizationRequest,
    ParamPack,
)
from src.contracts.schemas import ReportBundleContract
from src.engine.facade import (
    QuantEngineFacade,
    get_engine_registry,
    get_param_registry,
)

logger = get_logger("app.services.compatibility")

EXPECTED_V21_SHA256 = {
    "src/engine/v21/engine1_talent.py": "013451642960b988c32dda99069a77b192d3dabd61573737e03fd354cdf84dd0",
    "src/engine/v21/engine2_fatigue.py": "85b7e4c2333446c9a1f4a02c7fe58c68133093135324a0475571a3f8d82f58bf",
}


def get_contract_baseline_path() -> Path:
    return get_project_root() / "src" / "contracts" / "snapshots" / "contract_baseline.json"


def _signature_descriptor(fn) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    params = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        params.append(
            {
                "name": name,
                "required": p.default is inspect.Parameter.empty and p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ),
                "kind": str(p.kind.name),
            }
        )
    return {"params": params}


def capture_current_contract_snapshot() -> Dict[str, Any]:
    """Capture machine-readable snapshot of all public engine, facade, intent, param, and report contracts."""
    reg = get_engine_registry()
    preg = get_param_registry()

    facade_methods = {}
    for m_name in (
        "__init__",
        "execute_request",
        "run_preview_snapshot",
        "run_review_snapshot",
        "run_full_suite",
        "run_preview_engines",
        "run_review_engines",
        "run_review_audit",
        "run_fatigue_backtest",
        "run_tactical_backtest",
        "run_parameter_optimization",
    ):
        fn = getattr(QuantEngineFacade, m_name, None)
        if callable(fn):
            facade_methods[m_name] = _signature_descriptor(fn)

    snapshot = {
        "snapshot_format_version": "5.0.0",
        "engine_protocol_version": ENGINE_PROTOCOL_VERSION,
        "v21_sha256": dict(EXPECTED_V21_SHA256),
        "facade_methods": facade_methods,
        "dataclass_fields": {
            "EngineManifest": [f.name for f in dc_fields(EngineManifest)],
            "FactorContribution": [f.name for f in dc_fields(FactorContribution)],
            "EngineRequest": [f.name for f in dc_fields(EngineRequest)],
            "EngineRunSnapshot": [f.name for f in dc_fields(EngineRunSnapshot)],
            "AcquisitionSpec": [f.name for f in dc_fields(AcquisitionSpec)],
            "ModelIterationSpec": [f.name for f in dc_fields(ModelIterationSpec)],
            "ReportSpec": [f.name for f in dc_fields(ReportSpec)],
            "DataRequirement": [f.name for f in dc_fields(DataRequirement)],
            "DataGapReport": [f.name for f in dc_fields(DataGapReport)],
            "OptimizationRequest": [f.name for f in dc_fields(OptimizationRequest)],
            "ParamPack": [f.name for f in dc_fields(ParamPack)],
            "CompatibilityReport": [f.name for f in dc_fields(CompatibilityReport)],
            "AcceptanceScorecard": [f.name for f in dc_fields(AcceptanceScorecard)],
        },
        "report_bundle_keys": sorted(getattr(ReportBundleContract, "__annotations__", {}).keys()),
        "engines": {
            m.engine_id: {
                "stage": m.stage.value,
                "provides": sorted(m.provides),
                "exported_modifiers": sorted(m.exported_modifiers),
                "output_contract_version": m.output_contract_version,
            }
            for m in reg.list_manifests()
        },
        "param_spaces": {
            eid: {
                "schema_version": sp.schema_version,
                "params": {
                    s.name: {
                        "dtype": s.dtype,
                        "stage": s.stage.value,
                        "low": s.low,
                        "high": s.high,
                        "monotonic_sign": s.monotonic_sign,
                    }
                    for s in sp.specs
                },
            }
            for eid, sp in sorted(preg.all_spaces().items())
        },
    }
    return snapshot


def _find_app_references(symbol_or_field: str) -> Tuple[str, ...]:
    """Scan `src/app/` to pinpoint which application files reference a potentially broken field/method."""
    root = get_project_root()
    app_dir = root / "src" / "app"
    hits: List[str] = []
    if not app_dir.exists():
        return ()
    for pyf in sorted(app_dir.rglob("*.py")):
        if "__pycache__" in pyf.parts:
            continue
        try:
            text = pyf.read_text(encoding="utf-8")
            if symbol_or_field in text:
                hits.append(str(pyf.relative_to(root)))
        except Exception:
            continue
    return tuple(hits[:12])


def audit_architecture_boundaries_static(repo_root: Optional[Path] = None) -> List[CompatibilityIssue]:
    """Run static AST & V2.1 SHA-256 architecture integrity checks as part of compatibility & stability gates."""
    root = Path(repo_root) if repo_root is not None else get_project_root()
    src_root = root / "src"
    issues: List[CompatibilityIssue] = []

    def _imports(pyf: Path) -> set[str]:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    out.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                out.add(node.module)
        return out

    # 1. V2.1 read-only SHA-256 lock
    for rel, expected in EXPECTED_V21_SHA256.items():
        fp = root / rel
        if not fp.exists():
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="V21_KERNEL_MISSING",
                    component=rel,
                    detail=f"V2.1 read-only mathematical kernel missing: {rel}",
                    mitigation_hint="Restore immutable V2.1 kernel or register a new versioned plugin alongside v21/.",
                )
            )
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="V21_KERNEL_MUTATED",
                    component=rel,
                    detail=f"V2.1 SHA-256 lock violated ({actual[:12]} != {expected[:12]}).",
                    affected_app_modules=("src/app/services/analysis_service.py",),
                    mitigation_hint="Revert V2.1 formula edits; inject calibrated priors via cfg or add a new versioned engine strategy.",
                )
            )

    # 2. Engine layer isolation (including Engine 4 calibration)
    eng_forbidden = (
        "src.app",
        "src.ingestion",
        "playwright",
        "httpx",
        "matplotlib",
        "subprocess",
    )
    eng_dir = src_root / "engine"
    if eng_dir.exists():
        for pyf in sorted(eng_dir.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            imps = _imports(pyf)
            bad = [i for i in imps if any(i == p or i.startswith(p + ".") for p in eng_forbidden)]
            if bad:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="ENGINE_LAYER_BOUNDARY_VIOLATION",
                        component=str(pyf.relative_to(root)),
                        detail=f"Engine module imported forbidden dependencies: {bad}",
                        mitigation_hint="Move network/git/UI orchestration into src/app/services/ and inject pure inputs via QuantEngineFacade.",
                    )
                )

    # 3. App layer single-entrypoint firewall
    app_dir = src_root / "app"
    if app_dir.exists():
        for pyf in sorted(app_dir.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            imps = _imports(pyf)
            bad = [
                i for i in imps
                if (i == "src.engine" or i.startswith("src.engine.")) and i != "src.engine.facade"
            ]
            if bad:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="APP_ENGINE_FIREWALL_VIOLATION",
                        component=str(pyf.relative_to(root)),
                        detail=f"Application layer bypassed QuantEngineFacade by importing {bad}",
                        affected_app_modules=(str(pyf.relative_to(root)),),
                        mitigation_hint="Route exclusively through src.engine.facade.",
                    )
                )

    return issues


def run_compatibility_check(
    baseline_snapshot: Optional[Dict[str, Any]] = None,
    candidate_snapshot: Optional[Dict[str, Any]] = None,
    candidate_param_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    baseline_path: Optional[Path] = None,
) -> CompatibilityReport:
    """
    Pre-Flight Engine Compatibility Gate (L0 / L1 / L2 grading):
      - L0_PARAM: Pure parameter value tuning within declared bounds -> auto-pass
      - L1_ADDITIVE: Backward-compatible new optional fields / capabilities / params -> auto-pass with notes
      - L2_BREAKING: Removed/renamed fields, incompatible Facade signatures, bound violations,
        V2.1 SHA-256 tampering, or AST boundary violations -> HARD BLOCK (`NEEDS_USER_APPROVAL`)
    """
    b_path = Path(baseline_path) if baseline_path is not None else get_contract_baseline_path()
    if baseline_snapshot is not None:
        base = baseline_snapshot
    elif b_path.exists():
        base = json.loads(b_path.read_text(encoding="utf-8"))
    else:
        base = capture_current_contract_snapshot()

    cand = candidate_snapshot if candidate_snapshot is not None else capture_current_contract_snapshot()
    issues: List[CompatibilityIssue] = []

    # 1. Static architecture & V2.1 SHA-256 guard
    issues.extend(audit_architecture_boundaries_static())

    # 2. QuantEngineFacade public signature compatibility
    base_fm = base.get("facade_methods") or {}
    cand_fm = cand.get("facade_methods") or {}
    for m_name, b_sig in base_fm.items():
        if m_name not in cand_fm:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="FACADE_METHOD_REMOVED",
                    component=f"QuantEngineFacade.{m_name}",
                    detail=f"Public facade method '{m_name}' was removed.",
                    affected_app_modules=_find_app_references(m_name),
                    mitigation_hint="Keep a deprecated wrapper on QuantEngineFacade forwarding to the new method.",
                )
            )
            continue
        b_params = {p["name"]: p for p in b_sig.get("params", [])}
        c_params = {p["name"]: p for p in cand_fm[m_name].get("params", [])}
        for pname, pinfo in b_params.items():
            if pname not in c_params:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="FACADE_PARAM_REMOVED",
                        component=f"QuantEngineFacade.{m_name}",
                        detail=f"Parameter '{pname}' removed from QuantEngineFacade.{m_name}.",
                        affected_app_modules=_find_app_references(m_name),
                        mitigation_hint="Retain optional backward-compatible keyword parameter on QuantEngineFacade.",
                    )
                )
        for pname, pinfo in c_params.items():
            if pname not in b_params:
                if pinfo.get("required"):
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L2_BREAKING,
                            code="FACADE_REQUIRED_PARAM_ADDED",
                            component=f"QuantEngineFacade.{m_name}",
                            detail=f"New REQUIRED parameter '{pname}' added to QuantEngineFacade.{m_name}.",
                            affected_app_modules=_find_app_references(m_name),
                            mitigation_hint="Give the new parameter a safe default value to downgrade to L1_ADDITIVE.",
                        )
                    )
                else:
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L1_ADDITIVE,
                            code="FACADE_OPTIONAL_PARAM_ADDED",
                            component=f"QuantEngineFacade.{m_name}",
                            detail=f"New optional parameter '{pname}' added backward-compatibly.",
                        )
                    )

    # 3. Neutral contract dataclass & report schema checks
    base_dc = base.get("dataclass_fields") or {}
    cand_dc = cand.get("dataclass_fields") or {}
    for cls_name, b_fields in base_dc.items():
        c_fields = cand_dc.get(cls_name) or []
        removed = sorted(set(b_fields) - set(c_fields))
        added = sorted(set(c_fields) - set(b_fields))
        for rf in removed:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="CONTRACT_FIELD_REMOVED",
                    component=f"{cls_name}.{rf}",
                    detail=f"Contract field '{rf}' removed from {cls_name}.",
                    affected_app_modules=_find_app_references(rf),
                    mitigation_hint="Maintain field via Anti-Corruption Adapter in QuantEngineFacade or request explicit user sign-off.",
                )
            )
        for af in added:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L1_ADDITIVE,
                    code="CONTRACT_FIELD_ADDED",
                    component=f"{cls_name}.{af}",
                    detail=f"Optional contract field '{af}' added to {cls_name}.",
                )
            )

    # 3b. ReportBundleContract top-level keys diffing
    base_rb = set(base.get("report_bundle_keys") or [])
    cand_rb = set(cand.get("report_bundle_keys") or [])
    for rkey in sorted(base_rb - cand_rb):
        issues.append(
            CompatibilityIssue(
                level=BreakingChangeLevel.L2_BREAKING,
                code="REPORT_BUNDLE_KEY_REMOVED",
                component=f"ReportBundleContract.{rkey}",
                detail=f"Top-level report bundle contract key '{rkey}' was removed.",
                affected_app_modules=_find_app_references(rkey),
                mitigation_hint="Retain key in ReportBundleContract or request explicit approval.",
            )
        )
    for akey in sorted(cand_rb - base_rb):
        issues.append(
            CompatibilityIssue(
                level=BreakingChangeLevel.L1_ADDITIVE,
                code="REPORT_BUNDLE_KEY_ADDED",
                component=f"ReportBundleContract.{akey}",
                detail=f"New additive report bundle key '{akey}' added.",
            )
        )

    # 4. Registered engine capabilities, stages & exported modifiers
    base_engs = base.get("engines") or {}
    cand_engs = cand.get("engines") or {}
    for eid, einfo in base_engs.items():
        if eid not in cand_engs:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="ENGINE_REMOVED",
                    component=eid,
                    detail=f"Registered engine '{eid}' was removed from EngineRegistry.",
                    affected_app_modules=_find_app_references(eid),
                )
            )
            continue
        if einfo.get("stage") and cand_engs[eid].get("stage") and einfo["stage"] != cand_engs[eid]["stage"]:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="ENGINE_STAGE_CHANGED",
                    component=eid,
                    detail=f"Engine '{eid}' changed execution stage from '{einfo['stage']}' to '{cand_engs[eid]['stage']}'.",
                    affected_app_modules=_find_app_references(eid),
                    mitigation_hint="Changing DAG stage alters execution ordering; confirm impact explicitly.",
                )
            )
        removed_caps = sorted(set(einfo.get("provides", [])) - set(cand_engs[eid].get("provides", [])))
        for rc in removed_caps:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="ENGINE_CAPABILITY_REMOVED",
                    component=f"{eid}:{rc}",
                    detail=f"Engine '{eid}' dropped capability '{rc}'.",
                    affected_app_modules=_find_app_references(rc),
                )
            )
        added_caps = sorted(set(cand_engs[eid].get("provides", [])) - set(einfo.get("provides", [])))
        for ac in added_caps:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L1_ADDITIVE,
                    code="ENGINE_CAPABILITY_ADDED",
                    component=f"{eid}:{ac}",
                    detail=f"Engine '{eid}' added capability '{ac}'.",
                )
            )
        removed_mods = sorted(set(einfo.get("exported_modifiers", [])) - set(cand_engs[eid].get("exported_modifiers", [])))
        for rm in removed_mods:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="ENGINE_MODIFIER_REMOVED",
                    component=f"{eid}.{rm}",
                    detail=f"Engine '{eid}' dropped exported modifier '{rm}'.",
                    affected_app_modules=_find_app_references(rm),
                )
            )
        added_mods = sorted(set(cand_engs[eid].get("exported_modifiers", [])) - set(einfo.get("exported_modifiers", [])))
        for am in added_mods:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L1_ADDITIVE,
                    code="ENGINE_MODIFIER_ADDED",
                    component=f"{eid}.{am}",
                    detail=f"Engine '{eid}' added exported modifier '{am}'.",
                )
            )

    # 4b. ParamSpace schema diffing (removed domain/param, dtype/sign change, narrowed bounds -> L2)
    base_ps = base.get("param_spaces") or {}
    cand_ps = cand.get("param_spaces") or {}
    for peid, bps in base_ps.items():
        if peid not in cand_ps:
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L2_BREAKING,
                    code="PARAM_SPACE_REMOVED",
                    component=peid,
                    detail=f"Parameter domain '{peid}' removed from ParamRegistry.",
                )
            )
            continue
        b_pmap = bps.get("params") or {}
        c_pmap = cand_ps[peid].get("params") or {}
        for pk, bspec in b_pmap.items():
            if pk not in c_pmap:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="PARAM_SPEC_REMOVED",
                        component=f"{peid}.{pk}",
                        detail=f"Parameter spec '{peid}.{pk}' removed from ParamSpace.",
                    )
                )
                continue
            cspec = c_pmap[pk]
            if bspec.get("dtype") != cspec.get("dtype") or bspec.get("monotonic_sign") != cspec.get("monotonic_sign"):
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="PARAM_SPEC_INCOMPATIBLE_CHANGE",
                        component=f"{peid}.{pk}",
                        detail=f"Parameter '{peid}.{pk}' changed dtype/monotonic_sign: {bspec} -> {cspec}.",
                    )
                )
            if float(cspec.get("low", 0.0)) > float(bspec.get("low", 0.0)) + 1e-9 or float(cspec.get("high", 0.0)) < float(bspec.get("high", 0.0)) - 1e-9:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="PARAM_BOUNDS_NARROWED",
                        component=f"{peid}.{pk}",
                        detail=f"Parameter '{peid}.{pk}' bounds narrowed [{bspec.get('low')}, {bspec.get('high')}] -> [{cspec.get('low')}, {cspec.get('high')}]; existing ParamPacks may fail validation.",
                    )
                )
        for pk in sorted(set(c_pmap.keys()) - set(b_pmap.keys())):
            issues.append(
                CompatibilityIssue(
                    level=BreakingChangeLevel.L1_ADDITIVE,
                    code="PARAM_SPEC_ADDED",
                    component=f"{peid}.{pk}",
                    detail=f"New parameter spec '{peid}.{pk}' added to ParamSpace.",
                )
            )
    for new_peid in sorted(set(cand_ps.keys()) - set(base_ps.keys())):
        issues.append(
            CompatibilityIssue(
                level=BreakingChangeLevel.L1_ADDITIVE,
                code="PARAM_SPACE_ADDED",
                component=new_peid,
                detail=f"New additive parameter domain '{new_peid}' registered in ParamRegistry.",
            )
        )

    # 5. Candidate ParamPack validation against ParamSpace bounds & monotonicity signs
    if candidate_param_overrides:
        preg = get_param_registry()
        for eid, pvals in candidate_param_overrides.items():
            sp = preg.get(eid)
            if sp is None:
                issues.append(
                    CompatibilityIssue(
                        level=BreakingChangeLevel.L2_BREAKING,
                        code="UNKNOWN_PARAM_ENGINE",
                        component=eid,
                        detail=f"Candidate overrides reference unregistered parameter domain '{eid}'.",
                    )
                )
                continue
            smap = sp.spec_map()
            for pname, val in (pvals or {}).items():
                if pname not in smap:
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L1_ADDITIVE,
                            code="UNKNOWN_PARAM_KEY_IGNORED",
                            component=f"{eid}.{pname}",
                            detail=f"Extra parameter key '{pname}' not in ParamSpace (will be ignored safely).",
                        )
                    )
                    continue
                spec = smap[pname]
                fv = float(val)
                if fv < float(spec.low) - 1e-6 or fv > float(spec.high) + 1e-6:
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L2_BREAKING,
                            code="PARAM_OUT_OF_PHYSICAL_BOUNDS",
                            component=f"{eid}.{pname}",
                            detail=f"Parameter {pname}={fv} violates physical bounds [{spec.low}, {spec.high}].",
                            mitigation_hint="Clamp parameter inside ParamSpec bounds or update ParamSpace with user confirmation.",
                        )
                    )
                if spec.monotonic_sign < 0 and fv > 1e-6:
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L2_BREAKING,
                            code="PARAM_MONOTONIC_SIGN_VIOLATION",
                            component=f"{eid}.{pname}",
                            detail=f"Parameter {pname}={fv} violated negative monotonicity invariant (must be <= 0).",
                        )
                    )
                if spec.monotonic_sign > 0 and fv < -1e-6:
                    issues.append(
                        CompatibilityIssue(
                            level=BreakingChangeLevel.L2_BREAKING,
                            code="PARAM_MONOTONIC_SIGN_VIOLATION",
                            component=f"{eid}.{pname}",
                            detail=f"Parameter {pname}={fv} violated positive monotonicity invariant (must be >= 0).",
                        )
                    )

    has_l2 = any(i.level == BreakingChangeLevel.L2_BREAKING for i in issues)
    has_l1 = any(i.level == BreakingChangeLevel.L1_ADDITIVE for i in issues)

    if has_l2:
        max_lvl = BreakingChangeLevel.L2_BREAKING
        status = "NEEDS_USER_APPROVAL"
    elif has_l1:
        max_lvl = BreakingChangeLevel.L1_ADDITIVE
        status = "PASS_WITH_ADDITIONS"
    else:
        max_lvl = BreakingChangeLevel.L0_PARAM
        status = "PASS"

    cand_fp = hashlib.sha256(json.dumps(cand, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    report = CompatibilityReport(
        status=status,
        max_level=max_lvl,
        requires_user_confirmation=has_l2,
        baseline_version=str(base.get("snapshot_format_version", "4.0.0")),
        candidate_fingerprint=cand_fp,
        issues=tuple(issues),
        summary={
            "l0_count": sum(1 for i in issues if i.level == BreakingChangeLevel.L0_PARAM),
            "l1_count": sum(1 for i in issues if i.level == BreakingChangeLevel.L1_ADDITIVE),
            "l2_count": sum(1 for i in issues if i.level == BreakingChangeLevel.L2_BREAKING),
            "total_issues": len(issues),
        },
    )
    logger.info("Compatibility check status=%s max_level=%s issues=%d", status, max_lvl.value, len(issues))
    return report


def format_breaking_change_approval_notice(report: CompatibilityReport) -> str:
    """Format an actionable confirmation sheet whenever an L2 breaking change blocks release."""
    lines = [
        "# 兼容性与架构变更提前确认单（L2 Breaking Change Gate）",
        "",
        f"- **门禁状态**：`{report.status}`（需人工显式确认后方可继续）",
        f"- **最高变更级别**：`{report.max_level.value}`",
        f"- **基线契约版本**：`{report.baseline_version}` → 候选指纹 `{report.candidate_fingerprint}`",
        "",
        "## 检测到的破坏性变更清单",
        "",
        "| 级别 | 代码 | 组件 | 详细说明 | 受影响应用层模块 | 建议降级/迁移方案 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for iss in report.issues:
        if iss.level == BreakingChangeLevel.L2_BREAKING:
            aff = ", ".join(iss.affected_app_modules) if iss.affected_app_modules else "架构全局/门禁"
            lines.append(
                f"| `{iss.level.value}` | `{iss.code}` | `{iss.component}` | {iss.detail} | {aff} | {iss.mitigation_hint or '请人工确认'} |"
            )
    return "\n".join(lines) + "\n"
