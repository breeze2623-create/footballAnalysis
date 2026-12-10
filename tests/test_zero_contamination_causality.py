from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import shutil

import duckdb
import pytest

from src.app.services.analysis_service import run_match_briefing
from src.engine.ml_readiness.causal_panel import build_causal_feature_panel_bundle
from src.storage.causal_view import compute_causal_opponent_baselines, create_causal_point_in_time_conn
from src.storage.duckdb_client import DuckDBClient
from src.storage.snapshot_store import PreMatchSnapshotStore
from tests.test_engine3_tactical_and_protocol import _base_cfg, _seed_v32_synthetic_db


def _poison_match_and_future(db_path: Path, target_mid: int, target_ko: datetime) -> None:
    """
    Adversarially poison match >= target_ko, static `dim_opponent_baselines`, and post-cutoff standings
    to prove mathematically that a causal pre-match replay (or historical post-match review) is
    100% invariant to target/future mutations.
    """
    with DuckDBClient(db_path) as db:
        # 1. Poison static end-of-season opponent baseline table wildly
        db.conn.execute(
            """
            UPDATE dim_opponent_baselines
            SET smoothed_xg_for_pm = 9.99,
                smoothed_xg_against_pm = 0.01,
                matches_played = 99
            """
        )
        # 2. Poison target match & any match >= target_ko
        db.conn.execute(
            """
            UPDATE fact_matches_all_comps
            SET goals_for = 12, goals_against = 0, xg_for = 9.5, npxg_for = 9.5,
                xg_against = 0.01, npxg_against = 0.01, open_play_xg_for = 9.0,
                possession_pct = 92.0
            WHERE kickoff_utc >= ?
            """,
            [target_ko],
        )
        db.conn.execute(
            """
            UPDATE fact_team_match_context
            SET goals_for = 12, goals_against = 0, xg_for = 9.5, npxg_for = 9.5,
                xg_against = 0.01, npxg_against = 0.01, possession_pct = 92.0
            WHERE kickoff_utc >= ?
            """,
            [target_ko],
        )
        # 3. Poison player performance & inject fake injury sub-out in target/future matches
        mids = [
            int(r[0])
            for r in db.conn.execute(
                "SELECT DISTINCT match_id FROM fact_matches_all_comps WHERE kickoff_utc >= ?",
                [target_ko],
            ).fetchall()
        ]
        if mids:
            ph = ",".join("?" for _ in mids)
            db.conn.execute(
                f"""
                UPDATE fact_player_match
                SET rating = 2.5, xg = 0.0, goals = 0, injured_sub_out = TRUE,
                    duels_won = 0, duels_total = 20, dribbled_past = 15, possession_lost = 30
                WHERE match_id IN ({ph})
                """,
                mids,
            )
            db.conn.execute(
                f"""
                UPDATE fact_match_tactical_meta
                SET coach_id = 999999, coach_name = 'Poisoned Future Coach',
                    formation = '5-4-1', att_zone_left = 90.0, att_zone_center = 5.0, att_zone_right = 5.0
                WHERE match_id IN ({ph})
                """,
                mids,
            )
        # 4. Poison standings snapshot timestamped at target_ko (post-match standings)
        db.conn.execute(
            """
            UPDATE fact_standings_snapshot
            SET rank_idx = 20, pts = 1, snapshot_as_of_utc = ?
            """,
            [target_ko],
        )


def test_pre_match_historical_replay_zero_contamination_adversarial(tmp_path):
    """
    Adversarial Proof (事前零污染):
    Simulating a pre-match preview of an already-played match (`--mode preview --match-id 700008`)
    must produce BIT-FOR-BIT IDENTICAL outputs even when match 700008's score, xG, injuries,
    tactical meta, post-match standings, and static `dim_opponent_baselines` are wildly poisoned.
    """
    db_clean = tmp_path / "clean.duckdb"
    db_poison = tmp_path / "poison.duckdb"
    _seed_v32_synthetic_db(db_clean)
    shutil.copy2(db_clean, db_poison)

    # Match 700008 kickoff in _seed_v32_synthetic_db is base_dt + 7*4 days = 2026-10-29 19:45:00
    with DuckDBClient(db_clean) as db:
        ko_8 = db.conn.execute(
            "SELECT kickoff_utc FROM fact_matches_all_comps WHERE match_id = 700008 LIMIT 1"
        ).fetchone()[0]
    ko_8 = ko_8.to_pydatetime().replace(tzinfo=None) if hasattr(ko_8, "to_pydatetime") else ko_8.replace(tzinfo=None)
    _poison_match_and_future(db_poison, target_mid=700008, target_ko=ko_8)

    cfg = _base_cfg()
    snap_dir_a = tmp_path / "snaps_a"
    snap_dir_b = tmp_path / "snaps_b"

    prev_a = run_match_briefing(
        cfg,
        mode="preview",
        match_id=700008,
        db_path=db_clean,
        out_dir=tmp_path / "out_a",
        fmt="md",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=snap_dir_a),
    )
    prev_b = run_match_briefing(
        cfg,
        mode="preview",
        match_id=700008,
        db_path=db_poison,
        out_dir=tmp_path / "out_b",
        fmt="md",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=snap_dir_b),
    )

    assert prev_a["available"] is True and prev_b["available"] is True
    assert prev_a["causal_replay"]["enabled"] is True
    assert prev_a["fixture"]["match_id"] == 700008

    # Zero snapshot pollution from historical replay
    assert list(snap_dir_a.glob("*.json")) == []
    assert list(snap_dir_b.glob("*.json")) == []

    # Target match 700008 must NOT exist in opponent recent matches or coach tenure sample
    opp_mids_a = [m["match_id"] for m in (prev_a.get("opponent_profile") or {}).get("recent_matches", [])]
    assert 700008 not in opp_mids_a
    assert prev_a["engine3_tactical"]["our_coach_profile"]["sample_matches"] == 7
    assert prev_b["engine3_tactical"]["our_coach_profile"]["coach_name"] != "Poisoned Future Coach"

    # Strict bit-for-bit numerical invariance across Clean vs Adversarially Poisoned DBs
    assert prev_a["match_expected"]["headline"] == prev_b["match_expected"]["headline"]
    assert prev_a["match_expected"]["raw_metrics"] == prev_b["match_expected"]["raw_metrics"]
    assert prev_a["scoreline_forecast"]["outcome_probs"] == prev_b["scoreline_forecast"]["outcome_probs"]
    assert prev_a["engine2_ml_readiness"]["players"] == prev_b["engine2_ml_readiness"]["players"]
    assert prev_a["engine3_tactical"]["our_coach_profile"] == prev_b["engine3_tactical"]["our_coach_profile"]
    assert prev_a["engine3_tactical"]["tactical_field"] == prev_b["engine3_tactical"]["tactical_field"]
    assert prev_a["player_dossier"]["projected_xi"] == prev_b["player_dossier"]["projected_xi"]
    assert "历史赛前严格还原" in (tmp_path / "out_a" / "test_milan_match_preview.md").read_text(encoding="utf-8")


def test_post_match_review_zero_future_and_target_baseline_contamination(tmp_path):
    """
    Adversarial Proof (事后零污染):
    Reviewing an earlier match (700007, when future match 700008 exists in DB) must be 100% invariant
    to poisoning match 700008 AND poisoning static `dim_opponent_baselines`.
    """
    db_clean = tmp_path / "rev_clean.duckdb"
    db_poison = tmp_path / "rev_poison.duckdb"
    _seed_v32_synthetic_db(db_clean)
    shutil.copy2(db_clean, db_poison)

    with DuckDBClient(db_clean) as db:
        ko_8 = db.conn.execute(
            "SELECT kickoff_utc FROM fact_matches_all_comps WHERE match_id = 700008 LIMIT 1"
        ).fetchone()[0]
    ko_8 = ko_8.to_pydatetime().replace(tzinfo=None) if hasattr(ko_8, "to_pydatetime") else ko_8.replace(tzinfo=None)
    _poison_match_and_future(db_poison, target_mid=700008, target_ko=ko_8)

    cfg = _base_cfg()
    rev_a = run_match_briefing(
        cfg,
        mode="review",
        match_id=700007,
        db_path=db_clean,
        out_dir=tmp_path / "rev_out_a",
        fmt="json",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=tmp_path / "rev_snaps_a"),
    )
    rev_b = run_match_briefing(
        cfg,
        mode="review",
        match_id=700007,
        db_path=db_poison,
        out_dir=tmp_path / "rev_out_b",
        fmt="json",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=PreMatchSnapshotStore(snapshots_dir=tmp_path / "rev_snaps_b"),
    )

    assert rev_a["available"] is True and rev_b["available"] is True
    # Engine 3 inside post-match review of match 7 (700007) must strictly have 6 prior matches (< 700007), never 7 or 8!
    assert rev_a["engine3_tactical"]["our_coach_profile"]["sample_matches"] == 6
    assert rev_b["engine3_tactical"]["our_coach_profile"]["sample_matches"] == 6
    assert rev_b["engine3_tactical"]["our_coach_profile"]["coach_name"] != "Poisoned Future Coach"

    # Opponent baseline must come from causal prior contexts, invariant to poisoned dim_opponent_baselines
    assert "causal_prior_contexts" in rev_a["pre_match_expected"]["opponent_baseline"]["source"]
    assert rev_a["pre_match_expected"]["headline"] == rev_b["pre_match_expected"]["headline"]
    assert rev_a["headline"] == rev_b["headline"]
    assert rev_a["comparison_table"] == rev_b["comparison_table"]
    assert rev_a["post_match_physical_audit"]["player_audit_rows"] == rev_b["post_match_physical_audit"]["player_audit_rows"]
    assert rev_a["tactical_drift"] == rev_b["tactical_drift"]
    assert rev_a["player_evaluation"]["all_players"] == rev_b["player_evaluation"]["all_players"]
    assert rev_a["key_data_updates"]["workload_alerts_14d"] == rev_b["key_data_updates"]["workload_alerts_14d"]


def test_causal_panel_zero_static_opponent_table_leakage(tmp_path):
    """Engine 2.5 causal_panel.py must be 100% invariant to static end-of-season dim_opponent_baselines."""
    db_clean = tmp_path / "cp_clean.duckdb"
    db_poison = tmp_path / "cp_poison.duckdb"
    _seed_v32_synthetic_db(db_clean)
    shutil.copy2(db_clean, db_poison)

    with DuckDBClient(db_poison) as db:
        db.conn.execute("UPDATE dim_opponent_baselines SET smoothed_xg_for_pm = 50.0, smoothed_xg_against_pm = 0.01")

    cfg = _base_cfg()
    with DuckDBClient(db_clean) as da, DuckDBClient(db_poison) as db:
        panel_a, state_a, _ = build_causal_feature_panel_bundle(da.conn, cfg)
        panel_b, state_b, _ = build_causal_feature_panel_bundle(db.conn, cfg)

    assert len(panel_a) == len(panel_b) and len(panel_a) > 0
    assert (panel_a["y_ath"].round(6).values == panel_b["y_ath"].round(6).values).all()
    assert set(state_a.keys()) == set(state_b.keys())
    for pid in state_a:
        assert state_a[pid]["last_y_ath"] == pytest.approx(state_b[pid]["last_y_ath"], abs=1e-9)


def test_snapshot_store_rejects_undated_and_custom_override_simulations(tmp_path):
    """Undated ad-hoc previews and --opponent / --formation / --rest-players overrides must NEVER pollute snapshot store."""
    snap_dir = tmp_path / "snaps"
    store = PreMatchSnapshotStore(snapshots_dir=snap_dir)

    # Direct storage guard rejects kickoff_utc=None
    res = store.save_snapshot(
        "ac_milan",
        {"available": True, "fixture": {"opponent": "Parma", "opponent_id": 10167, "kickoff_utc": None}},
    )
    assert res is None
    assert list(snap_dir.glob("*.json")) == []

    # Service layer skips snapshot writes on --opponent override or What-If overrides
    db_path = tmp_path / "snap_guard.duckdb"
    _seed_v32_synthetic_db(db_path)
    cfg = _base_cfg()
    run_match_briefing(
        cfg,
        mode="preview",
        opponent="Parma",
        db_path=db_path,
        out_dir=tmp_path / "out_ov",
        fmt="json",
        render_charts=False,
        use_cache=False,
        auto_fetch_opponent=False,
        snapshot_store=store,
        formation_override="4-3-3",
        rest_players_override=["Rafael Leao"],
    )
    assert list(snap_dir.glob("*.json")) == []
