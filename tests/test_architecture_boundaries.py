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
    """Engine 2.5 (`src/engine/ml_readiness/`) must access DuckDB solely via StorageFacade repositories."""
    raw_sql_pattern = re.compile(r"\bSELECT\b.+\bFROM\s+(?:fact_|dim_|meta_)", re.IGNORECASE)
    for py_file in _iter_py(SRC_ROOT / "engine" / "ml_readiness"):
        text = py_file.read_text(encoding="utf-8")
        assert not raw_sql_pattern.search(text), f"Raw SQL found in Engine 2.5 module {py_file.relative_to(REPO_ROOT)}"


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
