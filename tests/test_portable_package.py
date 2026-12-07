"""The pipeline has to run from an uploaded zip in a chat sandbox: no network, nothing to install.

Every command here runs with ``python -S`` (no site-packages), so an import of anything beyond
the standard library on the report path fails these tests.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src import portable

PLAN = portable.PLAN_PATH.read_text(encoding="utf-8")


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-S", "-m", "src.cli", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _json(root: Path, *args: str) -> Dict[str, Any]:
    proc = _cli(root, *args)
    assert proc.stdout.strip(), proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def upload(tmp_path_factory) -> Path:
    """A directory holding only the zip, as it would after the user uploads it."""
    folder = tmp_path_factory.mktemp("upload")
    portable.build_package(folder / portable.DEFAULT_ZIP.name)
    return folder


@pytest.fixture(scope="module")
def unpacked(upload: Path) -> Path:
    with zipfile.ZipFile(upload / portable.DEFAULT_ZIP.name) as archive:
        archive.extractall(upload)
    return upload / portable.PACKAGE_DIR


@pytest.fixture()
def scratch(unpacked: Path, tmp_path: Path) -> Path:
    """A private copy for tests that change files."""
    target = tmp_path / portable.PACKAGE_DIR
    shutil.copytree(unpacked, target, ignore=shutil.ignore_patterns("__pycache__", "briefs", "reports"))
    return target


def test_package_carries_runtime_sample_data_and_plan_but_no_generated_output(unpacked):
    manifest = json.loads((unpacked / portable.MANIFEST_NAME).read_text(encoding="utf-8"))
    listed = set(manifest["files"])
    assert all((unpacked / rel).is_file() for rel in listed)
    assert portable.PLAN_PATH.as_posix() in listed and "src/cli.py" in listed
    assert set(portable.SAMPLE_INPUTS) <= listed
    assert not [rel for rel in listed if rel.startswith(("outputs/reports/", "outputs/briefs/", "outputs/acceptance/", "data/raw/"))]
    assert set(manifest["sample_fingerprints"]) == {"pre", "live", "post"}


def test_same_sources_give_a_byte_identical_zip(upload, tmp_path):
    again = portable.build_package(tmp_path / "again.zip")
    assert again["sha256"] == portable._sha256(upload / portable.DEFAULT_ZIP.name)


def test_unpacked_package_reproduces_its_reference_reports_on_the_standard_library_alone(unpacked):
    proc = _cli(unpacked, "doctor")
    result = json.loads(proc.stdout)
    assert proc.returncode == 0 and result["ok"] is True, result
    assert result["package"]["manifest"] is True and not result["package"]["missing"]
    for phase in ("pre", "live", "post"):
        row = result["selftest"]["phases"][phase]
        assert row["matches_reference"] is True and row["released"] is False


def test_doctor_refuses_a_package_whose_program_files_were_edited(scratch):
    target = scratch / "src" / "core" / "glossary.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# edited in the sandbox\n", encoding="utf-8")
    proc = _cli(scratch, "doctor")
    result = json.loads(proc.stdout)
    assert proc.returncode == 1 and result["ok"] is False
    assert result["package"]["code_changed"] == ["src/core/glossary.py"]
    assert "程序文件被改动过" in result["summary"]


def test_selftest_fails_when_the_numbers_differ_from_the_reference(monkeypatch):
    expected = portable.sample_fingerprints()
    assert portable.selftest(expected)["status"] == "PASS"
    monkeypatch.setattr("src.core.expectancy.fatigue_multiplier", lambda *a, **k: (0.5, "changed"))
    result = portable.selftest(expected)
    assert result["status"] == "FAIL"
    assert any("参考结果不一致" in f for f in result["failures"])


def test_inventory_gives_the_exact_arguments_for_each_ready_report(unpacked):
    inv = _json(unpacked, "inventory")
    assert [t["key"] for t in inv["teams"]] == ["ac_milan", "chelsea", "liverpool", "parma"]
    assert not inv["unmatched_files"]
    matches = {(m["home"], m["away"]): m for m in inv["matches"]}
    sample = matches[("ac_milan", "parma")]
    assert sample["live"]["args"][-2:] == ["--snapshot", portable.SAMPLE["ht"]]
    assert sample["post"]["args"][-4:] == ["--snapshot", portable.SAMPLE["ft"], "--audit", portable.SAMPLE["audit"]]
    other = matches[("chelsea", "liverpool")]
    assert other["pre"]["ready"] and not other["live"]["ready"] and not other["post"]["ready"]
    assert "半场分析" in other["live"]["needs"] and "比赛原始数据" in other["post"]["needs"]


def test_every_ready_report_runs_in_the_sandbox_and_none_claims_release(unpacked):
    inv = _json(unpacked, "inventory")
    ran: List[str] = []
    for match in inv["matches"]:
        for phase in ("pre", "live", "post"):
            if not match[phase]["ready"]:
                continue
            result = _json(unpacked, *match[phase]["args"])
            validation = result["validation"]
            assert validation["STATUS"] == "NEEDS_REVIEW" and validation["fail_count"] == 0, (match["label"], phase)
            assert validation["APPROVED"] is False
            for path in result["coach_artifacts"].values():
                assert (unpacked / path).is_file()
            ran.append(f"{match['home']}:{phase}")
    assert ran == ["ac_milan:pre", "ac_milan:live", "ac_milan:post", "chelsea:pre"]


def _report(unpacked: Path, phase: str) -> Path:
    inv = _json(unpacked, "inventory")
    args = next(m for m in inv["matches"] if m["home"] == "ac_milan")[phase]["args"]
    return unpacked / _json(unpacked, *args)["coach_artifacts"]["markdown"]


def test_show_relays_sections_and_player_cards_verbatim(unpacked):
    report = _report(unpacked, "post")
    text = report.read_text(encoding="utf-8")
    listing = _cli(unpacked, "show", str(report)).stdout
    assert all(title in listing for title in ("球迷视角", "教练视角", "体育总监视角", "术语表与阅读规则"))

    section = _cli(unpacked, "show", str(report), "--section", "教练视角").stdout
    body = text.split("\n## 教练视角\n", 1)[1].split("\n## ", 1)[0].strip("\n")
    assert section.strip("\n") == "## 教练视角\n\n" + body

    # A long section comes in parts that add up to the original, line for line.
    first = _cli(unpacked, "show", str(report), "--section", "球员档案").stdout
    count = int(re.search(r"共 (\d+) 部分", first).group(1))
    assert count > 1 and "--part 2" in first
    joined: List[str] = []
    for part in range(1, count + 1):
        lines = _cli(unpacked, "show", str(report), "--section", "球员档案", "--part", str(part)).stdout.split("\n")
        joined += [ln for ln in lines[2:] if not ln.startswith("[本章节还没有结束")]
    players = text.split("\n## 球员档案\n", 1)[1].split("\n## ", 1)[0]
    assert [ln for ln in joined if ln.strip()] == [ln for ln in players.split("\n") if ln.strip()]

    card = _cli(unpacked, "show", str(report), "--player", "jashari")
    assert card.returncode == 0 and card.stdout.startswith("#### Ardon Jashari · 中场 · AC米兰")
    assert "第 83 分钟进球" in card.stdout and "#### Giovanni" not in card.stdout

    missing = _cli(unpacked, "show", str(report), "--section", "不存在的章节")
    assert missing.returncode == 1 and "可用章节" in missing.stdout

    # The web version has no Markdown headings: say so instead of listing nothing.
    html = _cli(unpacked, "show", str(report.with_suffix(".html")))
    assert html.returncode == 1 and "Markdown" in html.stdout


def test_ingest_files_uploads_by_content_whatever_they_are_called(scratch, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    moved = {
        "outputs/parma_report.json": uploads / "download (3).json",
        portable.SAMPLE["ft"]: uploads / "full time.json",
        portable.SAMPLE["ht"]: uploads / "half.json",
    }
    for rel, target in moved.items():
        shutil.move(str(scratch / rel), str(target))
    (uploads / "notes.json").write_text('{"hello": 1}', encoding="utf-8")
    assert not [m for m in _json(scratch, "inventory")["matches"] if m["away"] == "parma"]

    bundle = uploads / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.write(moved[portable.SAMPLE["ft"]], "some/folder/full time.json")
        archive.write(moved[portable.SAMPLE["ht"]], "half.json")
    proc = _cli(scratch, "ingest", str(moved["outputs/parma_report.json"]), str(bundle), str(uploads / "notes.json"))
    result = json.loads(proc.stdout)
    assert proc.returncode == 1 and result["stored"] == 3 and result["not_stored"] == 1
    stored = {row["stored_as"] for row in result["files"] if row["stored"]}
    assert stored == set(moved)
    assert [row["file"] for row in result["files"] if not row["stored"]] == [str(uploads / "notes.json")]

    sample = next(m for m in _json(scratch, "inventory")["matches"] if m["home"] == "ac_milan")
    assert sample["pre"]["ready"] and sample["live"]["ready"] and sample["post"]["ready"]
    # The sample inputs came back byte for byte, so the reference comparison still applies and passes.
    assert json.loads(_cli(scratch, "doctor").stdout)["ok"] is True


def test_doctor_skips_the_reference_comparison_once_sample_data_is_replaced(scratch):
    report = scratch / "outputs" / "parma_report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["engine2"]["as_of_utc"] = "2027-01-01T00:00:00"
    report.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    result = json.loads(_cli(scratch, "doctor").stdout)
    assert result["ok"] is True and result["selftest"]["status"] == "SKIPPED"
    assert result["package"]["data_changed"] == ["outputs/parma_report.json"]


# ------------------------------------------------------------ the plan itself


def test_plan_fits_a_custom_instruction_field_and_names_the_real_package():
    assert len(PLAN) <= 8000
    assert portable.DEFAULT_ZIP.name in PLAN and f'"{portable.PACKAGE_DIR}"' in PLAN
    assert portable.PLAN_PATH.as_posix() in PLAN


def test_plan_only_uses_commands_and_options_the_program_has(unpacked):
    commands = set(re.findall(r'run\("([a-z-]+)"', PLAN))
    assert commands == {"doctor", "inventory", "ingest", "show", "report", "strict-accept"}
    for command in commands:
        assert _cli(unpacked, command, "--help").returncode == 0
    help_text = _cli(unpacked, "show", "--help").stdout + _cli(unpacked, "report", "--help").stdout
    for option in set(re.findall(r"--[a-z]+", PLAN)):
        assert option in help_text, option
    # Field names the plan tells the reader to look at exist in real output.
    inv = _json(unpacked, "inventory")
    assert {"teams", "matches", "unmatched_files"} <= set(inv) and {"args", "ready"} <= set(inv["matches"][0]["pre"])
    assert "needs" in next(m for m in inv["matches"] if not m["live"]["ready"])["live"]
    result = _json(unpacked, *inv["matches"][0]["pre"]["args"])
    assert {"STATUS", "APPROVED", "issues"} <= set(result["validation"])
    assert {"coach_artifacts", "json_path"} <= set(result)
    doctor = json.loads(_cli(unpacked, "doctor").stdout)
    assert {"ok", "summary", "problems"} <= set(doctor) and "pytest" in doctor["optional_modules"]


def test_plan_code_block_asks_for_the_zip_when_it_is_missing(tmp_path):
    block = re.search(r"```python\n(.*?)```", PLAN, re.S).group(1)
    with pytest.raises(SystemExit) as stop:
        exec(block.replace('"/mnt/data"', repr(str(tmp_path))), {})
    assert "重新上传" in str(stop.value)


def test_plan_code_block_unpacks_the_upload_and_runs(upload, tmp_path, capsys):
    fresh = tmp_path / "data"
    fresh.mkdir()
    shutil.copy(upload / portable.DEFAULT_ZIP.name, fresh / "football_analyst_chatgpt(1).zip")
    block = re.search(r"```python\n(.*?)```", PLAN, re.S).group(1)
    assert block.count('"/mnt/data"') == 1
    scope: Dict[str, Any] = {}
    exec(block.replace('"/mnt/data"', repr(str(fresh))), scope)
    assert (fresh / portable.PACKAGE_DIR / portable.MANIFEST_NAME).is_file()
    assert scope["run"]("doctor") == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
