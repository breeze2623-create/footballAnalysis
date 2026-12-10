import json
import os
from pathlib import Path
import subprocess

from src.app.rendering.charts_png import _configure_matplotlib_cjk, save_radar_png
from src.app.rendering.html_renderer import (
    render_html_report,
    render_match_preview_html,
    render_match_review_html,
)
from src.app.radar.axes import MATCH_RADAR_AXES
from src.storage.raw_store import RawStore
from tests.test_offline_ingestion_and_rebuild import _sample_match


def test_matplotlib_cjk_font_cache_hits(tmp_path):
    """Process-cached Matplotlib font initialization must scan fonts once across repeated PNG saves."""
    _configure_matplotlib_cjk.cache_clear()
    series = [{"name": "Baseline", "values": [50, 50, 50, 50, 50, 50, 50], "style": "baseline"}]
    for i in range(3):
        ok = save_radar_png(tmp_path / f"r_{i}.png", f"Radar {i}", "Sub", MATCH_RADAR_AXES, series)
        assert ok is True
    info = _configure_matplotlib_cjk.cache_info()
    assert info.misses == 1
    assert info.hits == 2


def test_html_renderers_escape_untrusted_strings_and_include_gate10():
    """HTML renderers must escape special HTML chars and always include the 10th manual veto gate."""
    xss = "<script>alert(1)</script>"
    full_html = render_html_report(
        {
            "team": xss,
            "meta": {"generated_utc": "2026-12-08T00:00:00"},
            "engine1": {"team_engine1": {}},
            "engine2": {"as_of_utc": "2026-12-08T00:00:00"},
            "radar_profiles": {},
            "match_preview": {"available": False, "reason": xss},
            "match_review": {"available": False, "reason": xss},
            "manual_gate_reminder": "Gate10",
        },
        {},
    )
    assert "<script>" not in full_html
    assert "&lt;script&gt;" in full_html
    assert "第 10 项人工一票否决核查清单" in full_html

    prev_html = render_match_preview_html(
        xss,
        {
            "available": True,
            "fixture": {"opponent": xss, "competition": "Serie A", "venue_label": "主场"},
            "match_expected": {
                "headline": {"expected_npxg_for": 1.5, "expected_npxg_against": 1.0, "expected_net_npxg": 0.5},
                "fatigue_adjustment": {"attack_multiplier": 1.0, "defense_concede_multiplier": 1.0, "ppda_multiplier": 1.0, "reasons": [xss]},
            },
            "comparison_table": [],
        },
    )
    assert "<script>" not in prev_html
    assert "第 10 项人工一票否决核查清单" in prev_html

    rev_html = render_match_review_html(
        xss,
        {
            "available": True,
            "match_info": {"match_id": 1, "opponent": xss, "competition": "Serie A", "venue_label": "主场", "score": "2-1"},
            "headline": {"actual_npxg_for": 1.6, "actual_npxg_against": 1.1, "adjusted_npxg_for": 1.5, "adjusted_npxg_against": 1.0},
            "bayesian_posterior_update": {"prior_smoothed_npxg_for": 1.4, "posterior_smoothed_npxg_for": 1.45, "delta_npxg_for": 0.05},
            "comparison_table": [],
        },
    )
    assert "<script>" not in rev_html
    assert "第 10 项人工一票否决核查清单" in rev_html


def test_full_cli_e2e_from_tmp_with_isolated_database_logs_and_outputs(tmp_path):
    """
    End-to-end smoke test executing the real `./scripts/run_agent.sh` wrapper from `/tmp` with
    completely separated FOOTBALL_QUANT_DATA_DIR, FOOTBALL_QUANT_LOG_DIR, and FOOTBALL_QUANT_OUTPUT_DIR.
    """
    repo_root = Path(__file__).resolve().parent.parent
    wrapper = str(repo_root / "scripts" / "run_agent.sh")

    data_dir = tmp_path / "isolated_database"
    log_dir = tmp_path / "isolated_logs"
    out_dir = tmp_path / "isolated_outputs"

    # Seed L1 Raw archive inside isolated_database/raw/
    rs = RawStore(raw_root=data_dir / "raw", legacy_raw_dir=tmp_path / "no_legacy")
    rs.save_league(55, {
        "table": [{
            "data": {
                "table": {
                    "xg": [
                        {"id": 8564, "name": "AC Milan", "played": 10, "xg": 18.0, "xgConceded": 9.5},
                        {"id": 102, "name": "Roma", "played": 10, "xg": 14.0, "xgConceded": 12.5},
                        {"id": 101, "name": "Inter", "played": 10, "xg": 20.0, "xgConceded": 8.5},
                    ]
                }
            }
        }]
    })
    rs.save_team(8564, {
        "fixtures": {
            "allFixtures": {
                "fixtures": [
                    {"id": 710001, "status": {"finished": True, "utcTime": "2026-11-10T19:45:00Z"}},
                    {"id": 710002, "status": {"finished": True, "utcTime": "2026-11-15T19:45:00Z"}},
                    {
                        "id": 710099,
                        "home": {"id": 8564, "name": "AC Milan"},
                        "away": {"id": 101, "name": "Inter"},
                        "tournament": {"name": "Serie A"},
                        "status": {"finished": False, "cancelled": False, "utcTime": "2027-05-22T19:45:00Z"},
                    },
                ]
            }
        }
    })
    rs.save_match(710001, _sample_match(710001, 8564, 102, "AC Milan", "Roma", "2026-11-10T19:45:00Z"))
    rs.save_match(710002, _sample_match(710002, 8564, 101, "AC Milan", "Inter", "2026-11-15T19:45:00Z"))

    env = dict(os.environ)
    env["FOOTBALL_QUANT_DATA_DIR"] = str(data_dir)
    env["FOOTBALL_QUANT_LOG_DIR"] = str(log_dir)
    env["FOOTBALL_QUANT_OUTPUT_DIR"] = str(out_dir)
    env["FOOTBALL_QUANT_OFFLINE"] = "1"

    def _run(*args: str) -> subprocess.CompletedProcess:
        proc = subprocess.run([wrapper, *args], cwd="/tmp", env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Command {args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return proc

    # 1. Pure offline rebuild (team & corpus) -> stdout must be clean JSON
    reb_team = json.loads(_run("rebuild-db", "--team", "ac_milan").stdout)
    assert reb_team["matches_stored"] == 2
    assert (data_dir / "duckdb" / "teams" / "ac_milan.duckdb").exists()

    reb_corp = json.loads(_run("rebuild-db", "--team", "ac_milan", "--corpus").stdout)
    assert reb_corp["unique_matches_stored"] == 2
    assert (data_dir / "duckdb" / "corpus" / "serie_a.duckdb").exists()

    # 2. Verify & Doctor -> stdout must be 100% pure JSON (logs go strictly to stderr + isolated_logs/)
    ver = json.loads(_run("verify", "--team", "ac_milan").stdout)
    assert ver["STATUS"] == "PASS"

    doc = json.loads(_run("doctor", "--team", "ac_milan").stdout)
    assert doc["STATUS"] == "READY"
    assert doc["architecture_layers"]["database_root"] == str(data_dir.resolve())
    assert doc["architecture_layers"]["log_root"] == str(log_dir.resolve())
    assert doc["architecture_layers"]["output_root"] == str(out_dir.resolve())

    # 3. Analyze, Match Preview, Match Review, Backtest Fatigue
    _run("analyze", "--team", "ac_milan")
    assert (out_dir / "ac_milan_report.json").exists()
    assert (out_dir / "ac_milan_report.md").exists()
    assert (out_dir / "ac_milan_report.html").exists()

    _run("match", "--team", "ac_milan", "--mode", "preview")
    assert (out_dir / "ac_milan_match_preview.html").exists()
    assert (out_dir / "charts" / "ac_milan_match_preview_scoreline.svg").exists()
    assert (out_dir / "charts" / "ac_milan_match_preview_scoreline.png").exists()
    assert (data_dir / "snapshots" / "pre_match" / "ac_milan_match_710099.json").exists()

    _run("match", "--team", "ac_milan", "--mode", "review", "--match-id", "710002")
    assert (out_dir / "ac_milan_match_review_710002.html").exists()
    assert (out_dir / "charts" / "ac_milan_match_review_710002_player_delta.svg").exists()
    assert (out_dir / "charts" / "ac_milan_match_review_710002_player_delta.png").exists()

    _run("backtest-fatigue", "--team", "ac_milan")
    assert (out_dir / "ac_milan_fatigue_backtest.md").exists()

    # 4. Cache status must show populated L3 Parquet & L4 Model caches; cache clear must protect DB/raw/snapshots
    c_status = json.loads(_run("cache", "--action", "status").stdout)
    assert c_status["feature_cache_files"] >= 2
    assert c_status["model_cache_files"] >= 1

    c_clear = json.loads(_run("cache", "--action", "clear").stdout)
    assert c_clear["features_removed"] >= 2
    assert (data_dir / "duckdb" / "teams" / "ac_milan.duckdb").exists()
    assert (data_dir / "raw" / "fotmob" / "matches" / "match_710001.json").exists()
    assert (data_dir / "snapshots" / "pre_match" / "ac_milan_match_710099.json").exists()

    # 5. Verify decoupled logs/ populated cleanly across layers and runs/
    assert (log_dir / "app" / "app.log").exists()
    assert (log_dir / "engine" / "engine.log").exists()
    assert (log_dir / "ingestion" / "ingestion.log").exists()
    assert (log_dir / "storage" / "storage.log").exists()
    run_logs = list((log_dir / "runs").glob("*.jsonl"))
    assert len(run_logs) >= 8
