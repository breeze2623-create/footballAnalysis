import ast
import hashlib
import importlib
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

# Exact baseline SHA-256 digests of the V2.1 read-only mathematical kernels (commit eb3e983)
EXPECTED_V21_SHA256 = {
    "src/engine/v21/engine1_talent.py": "013451642960b988c32dda99069a77b192d3dabd61573737e03fd354cdf84dd0",
    "src/engine/v21/engine2_fatigue.py": "85b7e4c2333446c9a1f4a02c7fe58c68133093135324a0475571a3f8d82f58bf",
}


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def _iter_py(subdir: Path):
    for p in sorted(subdir.rglob("*.py")):
        if "__pycache__" not in p.parts:
            yield p


def test_engine_layer_strictly_isolated_from_app_ingestion_ui_and_browser():
    """Engine layer (`src/engine/`) must NEVER import app, ingestion, playwright, httpx, or matplotlib."""
    forbidden_prefixes = (
        "src.app",
        "src.ingestion",
        "src.cli",
        "src.match_radar",
        "src.report_renderer",
        "src.fetcher_fotmob",
        "src.fetcher_tm",
        "playwright",
        "httpx",
        "matplotlib",
    )
    for py_file in _iter_py(SRC_ROOT / "engine"):
        imps = _collect_imports(py_file)
        bad = [imp for imp in imps if any(imp == p or imp.startswith(p + ".") for p in forbidden_prefixes)]
        assert not bad, f"Architecture boundary violation in {py_file.relative_to(REPO_ROOT)}: forbidden imports {bad}"


def test_app_layer_never_imports_browser_or_executes_raw_fact_sql():
    """Application layer (`src/app/`) must NEVER import playwright/httpx or run raw SQL against fact_* tables."""
    raw_sql_pattern = re.compile(r"\b(?:FROM|INTO|UPDATE|DELETE\s+FROM)\s+(?:fact_|dim_|meta_)", re.IGNORECASE)
    for py_file in _iter_py(SRC_ROOT / "app"):
        imps = _collect_imports(py_file)
        bad = [imp for imp in imps if imp.startswith("playwright") or imp.startswith("httpx")]
        assert not bad, f"Application layer imported scraper library in {py_file.relative_to(REPO_ROOT)}: {bad}"

        text = py_file.read_text(encoding="utf-8")
        matches = raw_sql_pattern.findall(text)
        assert not matches, f"Raw SQL leakage into Application layer {py_file.relative_to(REPO_ROOT)}: {matches}"


def test_storage_layer_has_zero_upward_dependencies():
    """Storage layer (`src/storage/`) must NEVER depend on engine, app, ingestion, playwright, or matplotlib."""
    forbidden_prefixes = ("src.engine", "src.app", "src.ingestion", "playwright", "matplotlib", "sklearn")
    for py_file in _iter_py(SRC_ROOT / "storage"):
        imps = _collect_imports(py_file)
        bad = [imp for imp in imps if any(imp == p or imp.startswith(p + ".") for p in forbidden_prefixes)]
        assert not bad, f"Upward dependency in {py_file.relative_to(REPO_ROOT)}: {bad}"


def test_offline_parsers_strictly_exclude_network_and_browser_libraries():
    """Pure offline parsers (`fotmob_parser.py`, `tm_parser.py`) must NEVER import playwright or httpx."""
    for rel in ("src/ingestion/fotmob_parser.py", "src/ingestion/tm_parser.py"):
        py_file = REPO_ROOT / rel
        imps = _collect_imports(py_file)
        bad = [imp for imp in imps if imp.startswith("playwright") or imp.startswith("httpx")]
        assert not bad, f"Offline parser {rel} imported network/browser library: {bad}"


def test_engine_ml_readiness_has_zero_raw_sql():
    """Engine 2.5 (`src/engine/ml_readiness/`) must access DuckDB solely via StorageFacade repositories (zero `.execute()`)."""
    raw_sql_pattern = re.compile(r"\bSELECT\b.+\bFROM\s+(?:fact_|dim_|meta_)", re.IGNORECASE)
    for py_file in _iter_py(SRC_ROOT / "engine" / "ml_readiness"):
        text = py_file.read_text(encoding="utf-8")
        assert not raw_sql_pattern.search(text), f"Raw SQL found in Engine 2.5 module {py_file.relative_to(REPO_ROOT)}"
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                raise AssertionError(
                    f"Direct .execute() call in Engine 2.5 module {py_file.relative_to(REPO_ROOT)}:L{node.lineno} (must use StorageFacade)"
                )


def test_v21_read_only_math_kernels_are_byte_identical_to_baseline():
    """V2.1 Engine 1 and Engine 2 kernels must remain 100% immutable (zero mathematical drift)."""
    for rel, expected_sha in EXPECTED_V21_SHA256.items():
        fp = REPO_ROOT / rel
        assert fp.exists(), f"Missing V2.1 kernel: {rel}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"V2.1 kernel modified! {rel}: {actual_sha} != {expected_sha}"


def test_root_compatibility_shims_export_all_legacy_entrypoints():
    """All legacy root `src/*.py` shims must remain importable and resolve cleanly to the new layered packages."""
    expected_exports = {
        "src.paths": ["get_project_root", "get_db_path", "get_corpus_db_path", "get_output_dir", "get_charts_dir"],
        "src.db": ["get_conn", "upsert_row", "init_schema", "DuckDBClient"],
        "src.fetcher_fotmob": ["FotMobFetcher", "extract_fixtures", "parse_and_store_match", "parse_and_store_match_both_teams"],
        "src.fetcher_tm": ["normalize_name", "sync_tm_injuries"],
        "src.engine1_talent": ["run_engine1", "_gs_weight", "_slice_channel"],
        "src.engine2_fatigue": ["run_engine2", "_haversine_km"],
        "src.engine2_ml_readiness": [
            "run_engine2_ml_readiness",
            "summarize_squad_readiness_for_match",
            "build_causal_match_physical_audit",
            "build_causal_feature_panel",
            "SignConstrainedHierarchicalRidge",
            "MonotoneHistGBMReadiness",
        ],
        "src.match_radar": ["MATCH_RADAR_AXES", "build_pre_match_preview", "build_post_match_review", "build_all_radar_outputs"],
        "src.report_renderer": ["generate_all_charts", "render_markdown_report", "render_html_report", "render_radar_svg"],
        "src.cli": ["main", "load_cfg", "cmd_sync", "cmd_verify", "cmd_doctor", "cmd_analyze", "cmd_match", "cmd_backtest_fatigue"],
    }
    for mod_name, symbols in expected_exports.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            assert hasattr(mod, sym), f"Compatibility shim {mod_name} missing symbol {sym}"


def test_app_layer_imports_engine_exclusively_via_facade():
    """
    V3.2 Single-Entrypoint Firewall:
    Any import under `src.engine.*` inside `src/app/` MUST target `src.engine.facade` only.
    Direct imports of internal engine packages (`v21`, `ml_readiness`, `tactical`, `simulation`,
    `registry`, `coordinator`) from `src/app/` are strictly prohibited.
    """
    for py_file in _iter_py(SRC_ROOT / "app"):
        imps = _collect_imports(py_file)
        bad = [
            imp
            for imp in imps
            if (imp == "src.engine" or imp.startswith("src.engine.")) and imp != "src.engine.facade"
        ]
        assert not bad, (
            f"Single-entrypoint firewall violation in {py_file.relative_to(REPO_ROOT)}: "
            f"app imported internal engine module(s) {bad}; route exclusively via src.engine.facade"
        )


def test_contracts_layer_is_strictly_neutral_with_zero_upward_deps():
    """`src/contracts/` must stay pure domain schema with zero upward dependencies or UI/HTML leakage."""
    forbidden_prefixes = ("src.engine", "src.app", "src.storage", "src.ingestion", "matplotlib", "playwright", "httpx")
    ui_leak_re = re.compile(r"(<div|<span|#[0-9A-Fa-f]{6}\b)")
    for py_file in _iter_py(SRC_ROOT / "contracts"):
        imps = _collect_imports(py_file)
        bad = [imp for imp in imps if any(imp == p or imp.startswith(p + ".") for p in forbidden_prefixes)]
        assert not bad, f"Upward dependency in {py_file.relative_to(REPO_ROOT)}: {bad}"
        text = py_file.read_text(encoding="utf-8")
        assert not ui_leak_re.search(text), f"UI/HTML leakage inside contracts module {py_file.relative_to(REPO_ROOT)}"


def test_engine_registry_topological_order_cycle_rejection_and_version_fingerprint():
    """EngineRegistry enforces Pass 0 -> 1 -> 2 DAG order, rejects cycles/stage inversions, and fingerprints versions."""
    import pytest
    from src.contracts.engine_protocol import EngineManifest, EngineStage
    from src.engine.facade import get_engine_registry
    from src.engine.registry import EngineRegistry

    reg = get_engine_registry()
    order = [n.manifest.engine_id for n in reg.ordered_nodes()]
    assert order.index("engine1_talent") < order.index("engine3_tactical") < order.index("engine_simulation")
    assert order.index("engine2_ml_readiness") < order.index("engine3_tactical")

    # Version bump automatically changes cache fingerprint
    r1 = EngineRegistry()
    r1.register(EngineManifest("e0", "1.0.0", EngineStage.PASS_0_PRIOR, provides=frozenset({"a"})))
    fp1 = r1.version_fingerprint()
    r1.register(EngineManifest("e0", "1.1.0", EngineStage.PASS_0_PRIOR, provides=frozenset({"a"})))
    fp2 = r1.version_fingerprint()
    assert fp1 != fp2

    # Cycle detection
    rc = EngineRegistry()
    rc.register(EngineManifest("ea", "1.0", EngineStage.PASS_0_PRIOR, provides=frozenset({"ca"}), requires=frozenset({"cb"})))
    rc.register(EngineManifest("eb", "1.0", EngineStage.PASS_0_PRIOR, provides=frozenset({"cb"}), requires=frozenset({"ca"})))
    with pytest.raises(ValueError, match="Circular dependency"):
        rc.ordered_nodes()

    # Stage inversion detection
    rs = EngineRegistry()
    rs.register(EngineManifest("p0", "1.0", EngineStage.PASS_0_PRIOR, provides=frozenset({"c0"}), requires=frozenset({"c1"})))
    rs.register(EngineManifest("p1", "1.0", EngineStage.PASS_1_TACTICAL, provides=frozenset({"c1"})))
    with pytest.raises(ValueError, match="Stage inversion"):
        rs.ordered_nodes()


def test_engine_simulation_and_snapshot_anti_pollution_and_immutability():
    """Pure simulation outputs & EngineRunSnapshot must be immutable and contain zero HTML/Markdown/Hex or Chinese prose."""
    import json
    import pytest
    from src.contracts.engine_protocol import ConfidenceTier, FactorContribution, FactorDomain, freeze_payload
    from src.engine.facade import compute_mc_timeline_15m, compute_poisson_scoreline_matrix

    sc = compute_poisson_scoreline_matrix(
        expected_npxg_for=1.8,
        expected_npxg_against=0.9,
        expected_finishing_edge=0.1,
        our_gk_goals_prevented_p90=0.2,
        our_gk_ml_delta=0.05,
        opp_gk_goals_prevented_p90=0.4,
    )
    mc = compute_mc_timeline_15m(sc["lambda_goals_for"], sc["lambda_goals_against"])
    fc = FactorContribution(
        engine_id="engine_simulation",
        factor_code="OPP_STARTING_GK_SHOT_STOPPING",
        domain=FactorDomain.GOALKEEPER,
        target_metric="lambda_goals_for",
        value=-0.10,
        mode="delta",
        confidence=ConfidenceTier.MEDIUM,
        sample_n=8,
        evidence={"opp_gk": "Daffara"},
    )
    blob = json.dumps({"sc": sc, "mc": mc, "fc": fc.to_dict()}, ensure_ascii=False)
    assert not re.search(r"(<div|<span|\*\*|#[0-9A-Fa-f]{6}\b)", blob)
    assert not re.search(r"[\u4e00-\u9fff]", blob), "Chinese prose leaked into pure numeric simulation / factor contract!"

    # Immutability check
    frozen = freeze_payload({"nested": {"a": 1}, "items": [1, 2]})
    with pytest.raises(TypeError):
        frozen["nested"]["a"] = 99
    assert isinstance(frozen["items"], tuple)


def test_engine_tactical_has_zero_raw_sql_and_zero_ui_prose():
    """Engine 3 (`src/engine/tactical/`) must consume StorageFacade exclusively (zero `.execute(...)` SQL) and emit zero UI prose."""
    tact_dir = SRC_ROOT / "engine" / "tactical"
    assert tact_dir.exists()
    violations: list[str] = []
    for f in sorted(tact_dir.rglob("*.py")):
        src_text = f.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                violations.append(f"{f.relative_to(REPO_ROOT)}:L{node.lineno} calls .execute() directly (must use StorageFacade)")
        if re.search(r"[\u4e00-\u9fff]", src_text):
            violations.append(f"{f.relative_to(REPO_ROOT)} contains Chinese UI prose (must stay pure domain codes)")
        imports = _collect_imports(f)
        for mod in imports:
            if mod.startswith(("src.app", "src.ingestion", "playwright")):
                violations.append(f"{f.relative_to(REPO_ROOT)} imports forbidden module '{mod}'")
    assert not violations, "Engine 3 boundary violations:\n" + "\n".join(violations)


def test_engine4_calibration_strict_isolation_and_zero_raw_sql():
    """Engine 4 (`src/engine/calibration/`) must NEVER import app, ingestion, playwright, httpx, subprocess, or run raw SQL / UI prose."""
    cal_dir = SRC_ROOT / "engine" / "calibration"
    assert cal_dir.exists()
    forbidden = ("src.app", "src.ingestion", "playwright", "httpx", "matplotlib", "subprocess")
    violations: list[str] = []
    for f in sorted(cal_dir.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        src_text = f.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                violations.append(f"{f.relative_to(REPO_ROOT)}:L{node.lineno} calls .execute() directly (must use StorageFacade)")
        if re.search(r"[\u4e00-\u9fff]", src_text):
            violations.append(f"{f.relative_to(REPO_ROOT)} contains Chinese UI prose (must stay pure domain codes)")
        imports = _collect_imports(f)
        for mod in imports:
            if any(mod == p or mod.startswith(p + ".") for p in forbidden):
                violations.append(f"{f.relative_to(REPO_ROOT)} imports forbidden module '{mod}'")
    assert not violations, "Engine 4 calibration boundary violations:\n" + "\n".join(violations)


def test_engine_context_strict_bottom_layer_dag_zero_sql_zero_cjk():
    """V6.0 Stage-0 `src/engine/context/` must remain strictly leaf-level (zero upper-engine/app/SQL/CJK imports)."""
    ctx_dir = SRC_ROOT / "engine" / "context"
    assert ctx_dir.exists()
    forbidden = (
        "src.engine.ml_readiness",
        "src.engine.tactical",
        "src.engine.simulation",
        "src.engine.calibration",
        "src.engine.v21",
        "src.engine.coordinator",
        "src.engine.facade",
        "src.app",
        "src.ingestion",
        "playwright",
        "httpx",
        "matplotlib",
        "subprocess",
    )
    violations: list[str] = []
    for f in _iter_py(ctx_dir):
        src_text = f.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                violations.append(f"{f.relative_to(REPO_ROOT)}:L{node.lineno} calls .execute() directly")
        if re.search(r"[\u4e00-\u9fff]", src_text):
            violations.append(f"{f.relative_to(REPO_ROOT)} contains Chinese UI prose")
        for mod in _collect_imports(f):
            if any(mod == p or mod.startswith(p + ".") for p in forbidden):
                violations.append(f"{f.relative_to(REPO_ROOT)} imports forbidden module '{mod}'")
    assert not violations, "V6.0 context package boundary violations:\n" + "\n".join(violations)


def test_engine_internal_package_dag_strictly_acyclic_and_zero_cjk():
    """Enforce V6.0 acyclic intra-engine DAG (`context -> ml_readiness`, `simulation` never imports `tactical`/`calibration`, `tactical` never imports `calibration`, zero SQL in `simulation`, zero CJK)."""
    violations: list[str] = []
    forbidden_by_pkg = {
        "ml_readiness": ("src.engine.tactical", "src.engine.simulation", "src.engine.calibration"),
        "tactical": ("src.engine.calibration",),
        "simulation": ("src.engine.tactical", "src.engine.calibration"),
    }
    for sub, forb_list in forbidden_by_pkg.items():
        for f in _iter_py(SRC_ROOT / "engine" / sub):
            for mod in _collect_imports(f):
                if any(mod == p or mod.startswith(p + ".") for p in forb_list):
                    violations.append(f"{f.relative_to(REPO_ROOT)} imports forbidden module '{mod}' (DAG violation!)")
    for f in _iter_py(SRC_ROOT / "engine" / "simulation"):
        src_text = f.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                violations.append(f"{f.relative_to(REPO_ROOT)}:L{node.lineno} calls .execute() directly in simulation layer")
    for sub_dir in (SRC_ROOT / "engine" / "simulation", SRC_ROOT / "contracts"):
        for f in _iter_py(sub_dir):
            src_text = f.read_text(encoding="utf-8")
            if re.search(r"[\u4e00-\u9fff]", src_text):
                violations.append(f"{f.relative_to(REPO_ROOT)} contains Chinese UI prose (must stay pure domain codes)")
    assert not violations, "V6.0 internal engine DAG / zero-SQL / zero-CJK violations:\n" + "\n".join(violations)




