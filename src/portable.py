"""Run the report pipeline where nothing can be installed or downloaded.

A chat sandbox offers a Python interpreter, the standard library and the files the user
uploaded. These commands make that enough:

- ``doctor``    is the unpacked package intact, and does it reproduce its reference reports here?
- ``inventory`` which teams and matches have data, and which report commands are ready to run
- ``ingest``    file uploaded data where the pipeline expects it, recognised by content
- ``show``      print a section of a generated report verbatim, in parts short enough to relay
- ``package``   build the zip that carries all of the above (run where the repository lives)

Everything here uses the standard library only, like the report path it serves.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

PACKAGE_DIR = "football_analyst"
DEFAULT_ZIP = Path("dist/football_analyst_chatgpt.zip")
MANIFEST_NAME = "MANIFEST.json"
PLAN_PATH = Path("docs/chatgpt_execution_plan.md")

# The package is a subset of the repository at the same relative paths.
PACKAGE_GLOBS = (
    "src/**/*.py",
    "tests/*.py",
    "config/*.json",
    "docs/*.md",
    "README.md",
    "requirements.txt",
    ".cursor/rules/*.mdc",
    "data/fixtures/*.json",
    "outputs/*.json",
)
CODE_PREFIXES = ("src/", "tests/")

SAMPLE = {
    "home": "ac_milan",
    "away": "parma",
    "ht": "outputs/ac_milan_vs_parma_ht_20261206.json",
    "ft": "data/fixtures/match_5749770_ft.json",
    "audit": "outputs/ac_milan_vs_parma_audit_20261206.json",
}
SAMPLE_INPUTS = (
    "outputs/ac_milan_report.json",
    "outputs/parma_report.json",
    "outputs/ac_milan_vs_parma_sim.json",
    "config/ac_milan.json",
    "config/parma.json",
    SAMPLE["ht"],
    SAMPLE["ft"],
    SAMPLE["audit"],
)
# Fields that legitimately differ between two runs on the same inputs.
VOLATILE_KEYS = frozenset({"generated_utc", "output_path", "json_path", "coach_artifacts"})

OPTIONAL_MODULES = ("numpy", "pandas", "pytest", "duckdb", "playwright")
SHOW_PART_CHARS = 7000

KIND_LABELS = {
    "team_report": "球队长期数据",
    "team_config": "球队配置",
    "pre_match_sim": "赛前概率模拟",
    "half_time_analysis": "半场分析",
    "post_match_audit": "赛后模型复盘",
    "match_raw": "比赛原始数据",
}


# ------------------------------------------------------------------ helpers


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _emit(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def classify(data: Any) -> str:
    """Recognise a data file by what it contains, never by what it is called."""
    if not isinstance(data, dict):
        return "unknown"
    if isinstance(data.get("engine1"), dict) and isinstance(data.get("engine2"), dict):
        return "team_report"
    if "engine1_live_1h_players_4lines" in data:
        return "half_time_analysis"
    if "key_players_ht_vs_ft_audit" in data:
        return "post_match_audit"
    if "model_2_dual_engine_main" in data and "fixture" in data:
        return "pre_match_sim"
    if "fotmob_team_id" in data and "team_key" in data:
        return "team_config"
    general = data.get("general")
    if isinstance(general, dict) and "matchId" in general and isinstance(data.get("content"), dict):
        return "match_raw"
    return "unknown"


def _configs() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(Path("config").glob("*.json")):
        cfg = _load_json(path)
        if isinstance(cfg, dict) and cfg.get("team_key"):
            out[str(cfg["team_key"])] = cfg
    return out


def _slug(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


def _team_key_for(name: Any, configs: Dict[str, Dict[str, Any]]) -> str:
    for key, cfg in configs.items():
        if str(cfg.get("team_name") or "").lower() == str(name or "").lower():
            return key
    return _slug(name)


def _match_teams(data: Dict[str, Any]) -> Dict[str, Any]:
    general = data.get("general") or {}
    status = (data.get("header") or {}).get("status") or {}
    home, away = general.get("homeTeam") or {}, general.get("awayTeam") or {}
    return {
        "match_id": str(general.get("matchId")),
        "home_name": home.get("name"),
        "away_name": away.get("name"),
        "home_id": home.get("id"),
        "away_id": away.get("id"),
        "finished": bool(general.get("finished") or status.get("finished")),
        "score": status.get("scoreStr"),
        "kickoff_utc": general.get("matchTimeUTCDate"),
    }


# ------------------------------------------------------------ sample reports


def _strip_volatile(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_volatile(v) for k, v in node.items() if k not in VOLATILE_KEYS}
    if isinstance(node, list):
        return [_strip_volatile(v) for v in node]
    return node


def fingerprint(document: Dict[str, Any]) -> str:
    """Hash of everything in a report document that must not change from run to run."""
    canonical = json.dumps(_strip_volatile(document), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_sample_documents() -> Dict[str, Dict[str, Any]]:
    """The three sample reports, built the way a user would get them, written to a scratch directory."""
    import src.briefing.common as common
    from src.briefing.live import build_live_brief
    from src.briefing.post import build_post_brief
    from src.briefing.pre import build_pre_brief

    saved = (common.OUT_BRIEFS, common.OUT_REPORTS, common.OUT_ACCEPTANCE)
    with tempfile.TemporaryDirectory() as tmp:
        common.OUT_BRIEFS, common.OUT_REPORTS, common.OUT_ACCEPTANCE = (
            Path(tmp) / "briefs",
            Path(tmp) / "reports",
            Path(tmp) / "acceptance",
        )
        try:
            docs = {
                "pre": build_pre_brief(SAMPLE["home"], SAMPLE["away"]),
                "live": build_live_brief(SAMPLE["home"], SAMPLE["away"], SAMPLE["ht"]),
                "post": build_post_brief(SAMPLE["home"], SAMPLE["away"], SAMPLE["ft"], audit_path=SAMPLE["audit"]),
            }
            for doc in docs.values():
                files = doc.get("coach_artifacts") or {}
                doc["_files_written"] = all(Path(str(p)).is_file() for p in files.values()) and len(files) == 2
            # Round-trip through JSON so the fingerprint covers exactly what is written to disk.
            return json.loads(json.dumps(docs, ensure_ascii=False))
        finally:
            common.OUT_BRIEFS, common.OUT_REPORTS, common.OUT_ACCEPTANCE = saved


def selftest(expected: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Build the sample reports here and compare them with the fingerprints taken when the package was built."""
    try:
        docs = build_sample_documents()
    except Exception as exc:  # the caller needs the reason, whatever it is
        return {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "phases": {}}
    phases: Dict[str, Any] = {}
    failures: List[str] = []
    for phase, doc in docs.items():
        validation = doc.get("validation") or {}
        views = doc.get("audience_views") or {}
        row: Dict[str, Any] = {
            "report_status": validation.get("STATUS"),
            "released": bool(validation.get("APPROVED")),
            "check_failures": validation.get("fail_count"),
        }
        if validation.get("STATUS") not in ("PASS", "NEEDS_REVIEW"):
            failures.append(f"{phase}: 报告校验结果是 {validation.get('STATUS')}")
        if sorted(views) != ["coach", "director", "fan"]:
            failures.append(f"{phase}: 三个读者视角不齐")
        if not doc.pop("_files_written", False):
            failures.append(f"{phase}: 报告文件没有写出")
        if row["released"]:
            # Nobody has ticked the manual checklist, so a released sample would be a false green.
            failures.append(f"{phase}: 没有人工核查却显示已放行")
        if expected is not None:
            row["matches_reference"] = fingerprint(doc) == expected.get(phase)
            if not row["matches_reference"]:
                failures.append(f"{phase}: 生成结果和打包时的参考结果不一致")
        phases[phase] = row
    return {"status": "FAIL" if failures else "PASS", "failures": failures, "phases": phases}


def sample_fingerprints() -> Dict[str, str]:
    docs = build_sample_documents()
    for doc in docs.values():
        doc.pop("_files_written", None)
    return {phase: fingerprint(doc) for phase, doc in docs.items()}


# ------------------------------------------------------------------ package


def package_files(root: Path = Path(".")) -> List[str]:
    files = set()
    for pattern in PACKAGE_GLOBS:
        for path in root.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                files.add(path.relative_to(root).as_posix())
    return sorted(files)


def _source_commit() -> Optional[str]:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+uncommitted" if dirty else "")


def build_package(out: Path = DEFAULT_ZIP) -> Dict[str, Any]:
    """Zip the runtime, the sample data and the execution plan, with a manifest to verify them after upload."""
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(f"缺少执行计划 {PLAN_PATH}")
    files = package_files()
    manifest = {
        "package": PACKAGE_DIR,
        "format": 1,
        "source_commit": _source_commit(),
        "files": {rel: _sha256(Path(rel)) for rel in files},
        "sample_fingerprints": sample_fingerprints(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Fixed timestamps: the same sources always give byte-identical archives.
    stamp = (2020, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for rel in files:
            info = zipfile.ZipInfo(f"{PACKAGE_DIR}/{rel}", date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, Path(rel).read_bytes())
        info = zipfile.ZipInfo(f"{PACKAGE_DIR}/{MANIFEST_NAME}", date_time=stamp)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return {
        "zip": out.as_posix(),
        "files": len(files) + 1,
        "bytes": out.stat().st_size,
        "sha256": _sha256(out),
        "source_commit": manifest["source_commit"],
        "unpacks_to": PACKAGE_DIR,
    }


def check_package(root: Path = Path(".")) -> Dict[str, Any]:
    manifest = _load_json(root / MANIFEST_NAME)
    if not isinstance(manifest, dict):
        return {"manifest": False}
    missing, changed = [], []
    for rel, digest in (manifest.get("files") or {}).items():
        path = root / rel
        if not path.is_file():
            missing.append(rel)
        elif _sha256(path) != digest:
            changed.append(rel)
    return {
        "manifest": True,
        "source_commit": manifest.get("source_commit"),
        "files": len(manifest.get("files") or {}),
        "missing": missing,
        "code_changed": [c for c in changed if c.startswith(CODE_PREFIXES)],
        "data_changed": [c for c in changed if not c.startswith(CODE_PREFIXES)],
        "sample_fingerprints": manifest.get("sample_fingerprints"),
    }


# ------------------------------------------------------------------- doctor


def doctor() -> int:
    package = check_package()
    expected = package.pop("sample_fingerprints", None)
    problems: List[str] = []
    if package.get("missing"):
        problems.append(f"程序包缺少 {len(package['missing'])} 个文件，请重新解压或重新上传")
    if package.get("code_changed"):
        problems.append("程序文件被改动过，结果不再可信：" + "、".join(package["code_changed"][:5]))

    touched = set(package.get("data_changed") or []) | set(package.get("missing") or [])
    if touched & set(SAMPLE_INPUTS):
        # Newer uploads replaced the sample inputs, so the reference fingerprints no longer apply.
        test: Dict[str, Any] = {"status": "SKIPPED", "reason": "样例数据已被新上传的数据替换，参考结果不再适用"}
    else:
        test = selftest(expected if package.get("manifest") else None)
        if test["status"] != "PASS":
            problems.extend(test.get("failures") or [test.get("error") or "样例报告生成失败"])

    ok = not problems
    if not ok:
        summary = "不能使用：" + "；".join(problems)
    elif test["status"] == "SKIPPED":
        summary = "程序文件完整，可以生成报告（样例数据已被替换，没有做参考结果比对）。"
    elif package.get("manifest"):
        summary = "程序包完整，在这个环境里生成的样例报告和打包时的参考结果一致，可以生成报告。"
    else:
        summary = "样例报告可以生成（这里是源码仓库，没有打包清单可比对）。"
    _emit({
        "ok": ok,
        "summary": summary,
        "python": platform.python_version(),
        "optional_modules": {name: importlib.util.find_spec(name) is not None for name in OPTIONAL_MODULES},
        "package": package,
        "selftest": test,
        "problems": problems,
    })
    return 0 if ok else 1


# ---------------------------------------------------------------- inventory


def inventory() -> int:
    from src.core.metric_card import team_display_name

    configs = _configs()
    by_id = {str(cfg.get("fotmob_team_id")): key for key, cfg in configs.items() if cfg.get("fotmob_team_id") is not None}
    teams: Dict[str, Dict[str, Any]] = {}
    for path in sorted(Path("outputs").glob("*_report.json")):
        report = _load_json(path)
        if classify(report) != "team_report":
            continue
        key = path.name[: -len("_report.json")]
        engine2 = report.get("engine2") or {}
        upcoming = engine2.get("upcoming_schedule") or {}
        teams[key] = {
            "key": key,
            "name": team_display_name(key, str(report.get("team") or key)),
            "provider_name": report.get("team"),
            "data_as_of_utc": engine2.get("as_of_utc"),
            "matches_in_sample": ((report.get("engine1") or {}).get("team_engine1") or {}).get("matches_total"),
            "next_opponent": upcoming.get("next_opponent"),
            "next_kickoff_utc": upcoming.get("next_kickoff_utc"),
            "next_is_home": upcoming.get("next_is_home"),
        }

    pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    unmatched: List[Dict[str, Any]] = []

    def pair(home: str, away: str) -> Dict[str, Any]:
        return pairs.setdefault((home, away), {})

    def pair_from_name(name: str) -> Optional[Tuple[str, str]]:
        for home in teams:
            for away in teams:
                if home != away and name.startswith(f"{home}_vs_{away}_"):
                    return home, away
        return None

    for path in sorted(Path("outputs").glob("*.json")):
        if path.name.endswith("_report.json"):
            continue
        kind = classify(_load_json(path))
        named = pair_from_name(path.name)
        if kind == "half_time_analysis":
            keys = list((_load_json(path) or {}).get("engine1_live_1h_players_4lines") or {})[:2]
            if len(keys) == 2 and all(k in teams for k in keys):
                pair(keys[0], keys[1])["ht"] = path.as_posix()
            else:
                unmatched.append({"file": path.as_posix(), "kind": KIND_LABELS[kind], "reason": "文件里的球队没有长期数据"})
        elif named and kind == "post_match_audit":
            pair(*named)["audit"] = path.as_posix()
        elif named and path.name == f"{named[0]}_vs_{named[1]}_sim.json":
            pair(*named)["sim"] = path.as_posix()
        elif named:
            pair(*named)
        elif kind != "unknown":
            unmatched.append({"file": path.as_posix(), "kind": KIND_LABELS[kind], "reason": "文件名对不上已有的两支球队"})

    for folder, pattern in (("data/fixtures", "*.json"), ("data/raw", "match_*.json")):
        for path in sorted(Path(folder).glob(pattern)):
            data = _load_json(path)
            if classify(data) != "match_raw":
                continue
            info = _match_teams(data)
            home, away = by_id.get(str(info["home_id"])), by_id.get(str(info["away_id"]))
            if home in teams and away in teams:
                slot = "ft" if info["finished"] else "unfinished_raw"
                pair(home, away).setdefault(slot, path.as_posix())
            else:
                unmatched.append({
                    "file": path.as_posix(),
                    "kind": KIND_LABELS["match_raw"],
                    "teams": f"{info['home_name']} 对 {info['away_name']}",
                    "reason": "按球队编号找不到对应的长期数据或球队配置",
                })

    names = {str(t["provider_name"] or "").lower(): key for key, t in teams.items()}
    for key, team in teams.items():
        opponent = names.get(str(team.get("next_opponent") or "").lower())
        if opponent and opponent != key:
            pair(key, opponent) if team.get("next_is_home") else pair(opponent, key)

    matches = []
    for (home, away), files in sorted(pairs.items()):
        base = ["report", "--home", home, "--away", away, "--phase"]
        if files.get("ht"):
            live: Dict[str, Any] = {"ready": True, "args": base + ["live", "--snapshot", files["ht"]]}
        else:
            live = {"ready": False, "needs": "这场比赛的半场分析文件"}
            if files.get("unfinished_raw"):
                live["needs"] += "（已有比赛进行中的原始数据，但它要先在本机跑过半场分析才能用）"
        if files.get("ft"):
            post: Dict[str, Any] = {"ready": True, "args": base + ["post", "--snapshot", files["ft"]] + (["--audit", files["audit"]] if files.get("audit") else [])}
        else:
            post = {"ready": False, "needs": "这场比赛全场结束后的比赛原始数据文件"}
        matches.append({
            "home": home,
            "away": away,
            "label": f"{teams[home]['name']} 对 {teams[away]['name']}",
            "pre": {"ready": True, "args": base + ["pre"], "probability_appendix": bool(files.get("sim"))},
            "live": live,
            "post": post,
        })
    _emit({
        "teams": list(teams.values()),
        "matches": matches,
        "unmatched_files": unmatched,
        "note": "赛前报告只需要两支球队的长期数据；赛中和赛后报告还需要这场比赛自己的数据文件。",
    })
    return 0


# ------------------------------------------------------------------- ingest


def _destination(kind: str, data: Dict[str, Any], name: str, configs: Dict[str, Dict[str, Any]]) -> Optional[Path]:
    if kind == "team_report":
        key = name[: -len("_report.json")] if name.endswith("_report.json") else _team_key_for(data.get("team"), configs)
        return Path("outputs") / f"{key}_report.json" if key else None
    if kind == "team_config":
        return Path("config") / f"{_slug(data.get('team_key'))}.json"
    if kind == "pre_match_sim":
        match = re.fullmatch(r"(.+)_vs_(.+)_sim\.json", name)
        keys = list(match.groups()) if match else list(data.get("empirical_15min_tempo") or {})[:2]
        return Path("outputs") / f"{keys[0]}_vs_{keys[1]}_sim.json" if len(keys) == 2 else None
    if kind == "half_time_analysis":
        keys = list(data.get("engine1_live_1h_players_4lines") or {})[:2]
        if len(keys) != 2:
            return None
        if re.fullmatch(rf"{re.escape(keys[0])}_vs_{re.escape(keys[1])}_ht_\w+\.json", name):
            return Path("outputs") / name
        kickoff = str((data.get("provenance") or {}).get("kickoff_utc") or "")
        day = re.sub(r"\D", "", kickoff[:10]) or datetime.now(timezone.utc).strftime("%Y%m%d")
        return Path("outputs") / f"{keys[0]}_vs_{keys[1]}_ht_{day}.json"
    if kind == "post_match_audit":
        return Path("outputs") / name
    if kind == "match_raw":
        info = _match_teams(data)
        return Path("data/fixtures") / f"match_{_slug(info['match_id'])}_{'ft' if info['finished'] else 'unfinished'}.json"
    return None


def _candidates(paths: List[str], scratch: Path) -> Iterator[Tuple[str, Optional[Path], str]]:
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            yield raw, None, path.name
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                for index, info in enumerate(archive.infolist()):
                    name = Path(info.filename).name
                    if info.is_dir() or not name.lower().endswith(".json") or name == MANIFEST_NAME:
                        continue
                    # Flattened into the scratch directory: member paths never decide where a file lands.
                    target = scratch / f"{index}_{name}"
                    target.write_bytes(archive.read(info))
                    yield f"{raw}:{info.filename}", target, name
        else:
            yield raw, path, path.name


def ingest(paths: List[str]) -> int:
    configs = _configs()
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, path, name in _candidates(paths, Path(tmp)):
            if path is None:
                results.append({"file": label, "stored": False, "reason": "找不到这个文件"})
                continue
            data = _load_json(path)
            kind = classify(data)
            dest = _destination(kind, data, name, configs) if kind != "unknown" else None
            if dest is None:
                results.append({"file": label, "stored": False, "reason": "不是这套程序能识别的数据文件"})
                continue
            row: Dict[str, Any] = {"file": label, "stored": True, "kind": KIND_LABELS[kind], "stored_as": dest.as_posix(), "replaced_existing": dest.is_file()}
            if kind == "team_report":
                row["data_as_of_utc"] = (data.get("engine2") or {}).get("as_of_utc")
                previous = _load_json(dest) if dest.is_file() else None
                if isinstance(previous, dict):
                    row["previous_data_as_of_utc"] = (previous.get("engine2") or {}).get("as_of_utc")
            if kind == "match_raw":
                info = _match_teams(data)
                row.update({"teams": f"{info['home_name']} 对 {info['away_name']}", "finished": info["finished"], "score": info["score"]})
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.resolve() != dest.resolve():
                shutil.copyfile(path, dest)
            if kind == "team_config":
                configs = _configs()
            results.append(row)
    stored = [r for r in results if r["stored"]]
    _emit({
        "stored": len(stored),
        "not_stored": len(results) - len(stored),
        "files": results,
        "next": "运行 inventory，看现在可以生成哪些报告。",
    })
    return 0 if stored and len(stored) == len(results) else 1


# --------------------------------------------------------------------- show


def _sections(text: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    title, lines = "", []
    for line in text.split("\n"):
        if line.startswith("## "):
            if title:
                out.append((title, "\n".join(lines).strip("\n")))
            title, lines = line[3:].strip(), []
        elif title:
            lines.append(line)
    if title:
        out.append((title, "\n".join(lines).strip("\n")))
    return out


def _parts(body: str, limit: int = SHOW_PART_CHARS) -> List[str]:
    parts, current, size = [], [], 0
    for line in body.split("\n"):
        if current and size + len(line) + 1 > limit:
            parts.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        parts.append("\n".join(current))
    return parts or [""]


def _player_cards(text: str) -> List[Tuple[str, str]]:
    """Player cards are the level-4 headings of the form 'Name · position · team'."""
    out: List[Tuple[str, str]] = []
    title, lines = "", []
    for line in text.split("\n"):
        starts_card = line.startswith("#### ") and " · " in line
        if starts_card or line.startswith(("## ", "### ")):
            if title:
                out.append((title, "\n".join(lines).strip("\n")))
            title, lines = (line[5:].strip(), []) if starts_card else ("", [])
        elif title:
            lines.append(line)
    if title:
        out.append((title, "\n".join(lines).strip("\n")))
    return out


def show(path: str, section: Optional[str] = None, part: int = 1, player: Optional[str] = None) -> int:
    """Print part of a report exactly as written, so it can be relayed without retyping numbers from memory."""
    source = Path(path)
    if not source.is_file():
        print(f"找不到报告文件：{path}")
        return 1
    text = source.read_text(encoding="utf-8")
    sections = _sections(text)
    if not sections:
        print(f"{path} 里没有章节。请传 Markdown 版报告（.md）的路径，网页版（.html）不能用。")
        return 1
    if section is None and player is None:
        print(f"报告：{source.as_posix()}")
        print("章节（字数，分成几部分）：")
        for t, b in sections:
            print(f"- {t}（{len(b)} 字，{len(_parts(b))} 部分）")
        print("用法：--section <章节名> 打印该章节原文，分成多部分的章节再加 --part N；--player <球员名> 打印该球员的卡片。")
        return 0
    if player is not None:
        cards = _player_cards(text)
        wanted = player.strip().lower()
        hits = [(t, b) for t, b in cards if wanted in t.lower()]
        if len(hits) != 1:
            names = "、".join(t.split(" · ")[0] for t, _ in (hits or cards))
            print(f"球员“{player}”" + ("在这份报告里没有卡片" if not hits else "对应不止一张卡片") + "。" + ("可选：" if hits else "这份报告里的球员：") + names)
            return 1
        heading = "####"
    else:
        exact = [(t, b) for t, b in sections if t == section]
        hits = exact or [(t, b) for t, b in sections if str(section) in t]
        if len(hits) != 1:
            print(f"章节“{section}”" + ("不存在" if not hits else "不唯一") + "。可用章节：" + "、".join(t for t, _ in sections))
            return 1
        heading = "##"
    title, body = hits[0]
    parts = _parts(body)
    if not 1 <= part <= len(parts):
        print(f"“{title}”共 {len(parts)} 部分，没有第 {part} 部分。")
        return 1
    print(f"{heading} {title}" + (f"（第 {part} 部分，共 {len(parts)} 部分）" if len(parts) > 1 else ""))
    print()
    print(parts[part - 1])
    if part < len(parts):
        print()
        print(f"[本章节还没有结束：下一部分用 --part {part + 1}]")
    return 0
