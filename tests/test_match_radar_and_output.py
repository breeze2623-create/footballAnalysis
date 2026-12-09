import json
from pathlib import Path
import subprocess
from src.cli import cmd_analyze, cmd_match, cmd_verify
from src.db import get_conn
from src.engine2_fatigue import run_engine2
from src.match_radar import MATCH_RADAR_AXES, build_post_match_review, build_pre_match_preview


def test_pre_match_expected_radar_directionality(seeded_db, ac_milan_cfg):
    """Pre-match radar must show Season Baseline vs Match Expected, and respond directionally to opponent strength & fatigue."""
    conn = get_conn(seeded_db)
    e2 = run_engine2(conn, ac_milan_cfg)

    prev_weak = build_pre_match_preview(conn, ac_milan_cfg, e2, opponent_name_override="Lecce", is_home_override=True)
    prev_strong = build_pre_match_preview(conn, ac_milan_cfg, e2, opponent_name_override="Inter", is_home_override=False)

    assert prev_weak["available"] is True
    assert len(prev_weak["radar_series"]) == 2
    assert "本场期望值" in prev_weak["radar_series"][1]["name"]
    assert len(prev_weak["radar_series"][1]["values"]) == len(MATCH_RADAR_AXES)

    # Playing home vs weak Lecce must yield higher expected NPxG For and lower expected NPxGA than away vs strong Inter
    assert prev_weak["match_expected"]["headline"]["expected_npxg_for"] > prev_strong["match_expected"]["headline"]["expected_npxg_for"]
    assert prev_weak["match_expected"]["headline"]["expected_npxg_against"] < prev_strong["match_expected"]["headline"]["expected_npxg_against"]

    # Red-zone fatigue (<72h) must apply attack discount < 1.0
    assert prev_weak["match_expected"]["fatigue_adjustment"]["attack_multiplier"] < 1.0


def test_post_match_actual_and_adjusted_radar_no_leakage(seeded_db, ac_milan_cfg):
    """Post-match review radar must show Pre-Match Expected (no leakage), Match Actual, and Post-Match Denoised Adjusted."""
    conn = get_conn(seeded_db)
    # Match 9005 is AWAY vs strong Inter (opp_xg_for ~ 1.755, opp_xg_against ~ 1.005)
    rev_inter = build_post_match_review(conn, ac_milan_cfg, match_id=9005)
    assert rev_inter["available"] is True
    assert rev_inter["match_info"]["match_id"] == 9005
    # Prior valid matches strictly before 9005 are 9001, 9002, 9003 (9004 is imputed) -> 3 matches
    assert rev_inter["match_info"]["prior_matches_count"] == 3

    series_names = [s["name"] for s in rev_inter["radar_series"]]
    assert len(series_names) == 3
    assert any("赛前期望" in n for n in series_names)
    assert any("本场实际" in n for n in series_names)
    assert any("赛后修正" in n for n in series_names)

    # Away vs strong defense (Inter xGA < league prior) -> adjusted NPxG For must be HIGHER than raw actual!
    assert rev_inter["headline"]["adjusted_npxg_for"] > rev_inter["headline"]["actual_npxg_for"]
    # Away vs strong attack (Inter xGF > league prior) -> adjusted NPxGA must be LOWER than raw actual!
    assert rev_inter["headline"]["adjusted_npxg_against"] < rev_inter["headline"]["actual_npxg_against"]

    # Conversely, Match 9001 is HOME vs weak Lecce -> adjusted NPxG For must be LOWER than raw actual!
    rev_lecce = build_post_match_review(conn, ac_milan_cfg, match_id=9001)
    assert rev_lecce["match_info"]["prior_matches_count"] == 0
    assert rev_lecce["headline"]["adjusted_npxg_for"] < rev_lecce["headline"]["actual_npxg_for"]


def test_full_analyze_mece_output_charts_and_v21_compat(seeded_db, ac_milan_cfg, tmp_path):
    """End-to-end analyze must preserve V2.1 JSON contract, render valid SVG+PNG radars, and output complete MECE MD & HTML."""
    out_dir = tmp_path / "outputs"
    report = cmd_analyze(ac_milan_cfg, db_path=seeded_db, out_dir=out_dir)

    # 1. V2.1 backwards compatibility
    for key in ("team", "engine1", "engine2", "manual_gate_reminder"):
        assert key in report
    assert "team_engine1" in report["engine1"]
    assert "core_players_by_9dims" in report["engine1"]
    assert "small_sample_watch" in report["engine1"]

    # 2. All expected output files exist
    json_path = out_dir / "ac_milan_report.json"
    md_path = out_dir / "ac_milan_report.md"
    html_path = out_dir / "ac_milan_report.html"
    assert json_path.exists() and md_path.exists() and html_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["match_preview"]["available"] is True
    assert loaded["match_review"]["available"] is True

    # 3. Valid SVG & PNG radar charts
    charts_dir = out_dir / "charts"
    expected_stems = [
        "ac_milan_team_radar",
        "ac_milan_channels_radar",
        "ac_milan_match_preview_radar",
        "ac_milan_match_review_radar",
        "ac_milan_line_gk_radar",
        "ac_milan_line_def_radar",
        "ac_milan_line_mid_radar",
        "ac_milan_line_fwd_radar",
        "ac_milan_fatigue_workload",
    ]
    for stem in expected_stems:
        svg_f = charts_dir / f"{stem}.svg"
        png_f = charts_dir / f"{stem}.png"
        assert svg_f.exists(), f"Missing SVG: {svg_f}"
        svg_txt = svg_f.read_text(encoding="utf-8")
        assert svg_txt.startswith("<svg") and svg_txt.strip().endswith("</svg>")
        assert png_f.exists(), f"Missing PNG: {png_f}"
        assert png_f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 4. MECE Zero-Information-Loss checks in Markdown & HTML
    md_txt = md_path.read_text(encoding="utf-8")
    html_txt = html_path.read_text(encoding="utf-8")
    for required_snippet in (
        "Mike Maignan", "Fikayo Tomori", "Tijjani Reijnders", "Rafael Leao", "Francesco Camarda",
        "本场期望值", "本场实际值", "赛后修正值", "第 10 项人工一票否决核查清单",
        "ac_milan_match_preview_radar", "ac_milan_match_review_radar",
    ):
        assert required_snippet in md_txt, f"Missing '{required_snippet}' in Markdown"
    assert "<svg" in html_txt and "本场期望值" in html_txt and "赛后修正" in html_txt

    # 5. Dedicated match preview & review commands (now emit full JSON + MD + HTML + charts)
    p_res = cmd_match(ac_milan_cfg, mode="preview", db_path=seeded_db, out_dir=out_dir)
    r_res = cmd_match(ac_milan_cfg, mode="review", match_id=9005, db_path=seeded_db, out_dir=out_dir)
    assert p_res["available"] is True and "chart_files" in p_res
    assert p_res["match_expected"]["fatigue_adjustment"]["ml_bridge_applied"] is True
    assert (out_dir / "ac_milan_match_preview.md").exists()
    assert (out_dir / "ac_milan_match_preview.html").exists()
    assert (charts_dir / "ac_milan_match_preview_readiness.svg").exists()
    assert (charts_dir / "ac_milan_match_preview_readiness.png").exists()
    prev_md = (out_dir / "ac_milan_match_preview.md").read_text(encoding="utf-8")
    assert "赛前球员体能状态与轮换预案" in prev_md and "第 10 项人工一票否决核查清单" in prev_md

    assert r_res["available"] is True and "chart_files" in r_res
    assert r_res["post_match_physical_audit"]["available"] is True
    assert (out_dir / "ac_milan_match_review_9005.md").exists()
    assert (out_dir / "ac_milan_match_review_9005.html").exists()
    assert (charts_dir / "ac_milan_match_review_9005_physical_shift.svg").exists()
    assert (charts_dir / "ac_milan_match_review_9005_physical_shift.png").exists()
    rev_md = (out_dir / "ac_milan_match_review_9005.md").read_text(encoding="utf-8")
    assert "赛后体能状态与本场消耗变化" in rev_md and "第 10 项人工一票否决核查清单" in rev_md

    # 6. Verify gate passes on seeded DB
    v_res = cmd_verify(ac_milan_cfg, db_path=seeded_db)
    assert v_res["STATUS"] == "PASS"


def test_multi_ide_files_and_cwd_portability(seeded_db, ac_milan_cfg):
    """Verify multi-IDE agent instructions exist, are synced to Engine 2.5, and CLI/doctor runs cleanly from /tmp."""
    from src.cli import cmd_doctor

    repo_root = Path(__file__).resolve().parent.parent
    required_ide_files = [
        "AGENTS.md",
        ".cursor/rules/football-analyst.mdc",
        "CLAUDE.md",
        "GEMINI.md",
        ".github/copilot-instructions.md",
        ".windsurfrules",
        ".clinerules",
        ".agent/skills/football-analyst/SKILL.md",
        "scripts/run_agent.sh",
        "scripts/run_agent.ps1",
        "pyproject.toml",
    ]
    for rel in required_ide_files:
        p = repo_root / rel
        assert p.exists() and p.stat().st_size > 50, f"Missing or empty IDE/Agent file: {rel}"

    # Verify cmd_doctor reports contracts OK and all 8 IDE files synced with Engine 2.5
    doc = cmd_doctor(ac_milan_cfg, db_path=seeded_db, corpus_db_path=seeded_db)
    assert doc["STATUS"] == "READY"
    assert doc["engine_app_contracts_ok"] is True
    for rel, info in doc["ide_agent_files"].items():
        assert info["exists"] is True, f"Doctor missing IDE file: {rel}"
        assert info["engine25_synced"] is True, f"IDE file not synced with Engine 2.5: {rel}"

    # Invoke wrapper script (--help & doctor) from /tmp (outside repo root)
    proc = subprocess.run(
        [str(repo_root / "scripts" / "run_agent.sh"), "--help"],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Wrapper failed from /tmp: {proc.stderr}"
    assert "Football Quant Dual-Engine CLI" in proc.stdout

    proc_doc = subprocess.run(
        [str(repo_root / "scripts" / "run_agent.sh"), "doctor", "--team", "ac_milan"],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_doc.returncode == 0, f"Doctor failed from /tmp: {proc_doc.stderr}"
    doc_out = json.loads(proc_doc.stdout)
    assert doc_out["STATUS"] in ("READY", "READY_WITH_WARNINGS")
    assert doc_out["engine_app_contracts_ok"] is True

