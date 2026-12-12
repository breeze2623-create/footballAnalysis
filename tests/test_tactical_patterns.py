"""Tests for Universal Football Tactical Patterns, Net EV, Dual-Track Audit & SVG Rendering."""

from __future__ import annotations

from datetime import datetime, timedelta
import math

import duckdb
import pandas as pd

from src.app.match_intel.pattern_viewmodel import build_tactical_patterns_viewmodel
from src.app.rendering.tactical_pattern_section import (
    render_tactical_patterns_html_section,
    render_tactical_patterns_markdown_section,
)
from src.engine.tactical.patterns import build_tactical_patterns_payload, compute_spatial_grid_5x4
from src.storage.schema import init_schema


def _build_synthetic_conn() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    init_schema(conn)
    base_dt = datetime(2026, 9, 1, 18, 0, 0)
    # 4 historical matches + 1 future match (for causality test)
    for i in range(5):
        ko = base_dt + timedelta(days=7 * i)
        mid = 1000 + i
        conn.execute(
            """
            INSERT INTO fact_matches_all_comps
            (match_id, team_id, competition, kickoff_utc, opponent_id, opponent_name,
             is_home, goals_for, goals_against, xg_for, xg_against, npxg_for, npxg_against,
             possession_pct, imputed_flag)
            VALUES (?, ?, 'Serie A', ?, ?, 'Opp', ?, 2, 1, 1.5, 0.9, 1.4, 0.9, 55.0, 0)
            """,
            [mid, 8564, ko, 9000 + i, i % 2 == 0],
        )
        # Attack open play, transition, set piece shots
        shots = [
            (f"s_{mid}_1", mid, 8564, 1, "Attacker A", 20, 95.0, 22.0, 0.25, 0.30, False, False, "RegularPlay", "Foot", 0, True),
            (f"s_{mid}_2", mid, 8564, 2, "Attacker B", 40, 88.0, 34.0, 0.20, 0.10, i == 4, False, "FastBreak", "Foot", 0, True),
            (f"s_{mid}_3", mid, 8564, 3, "Defender A", 65, 97.0, 33.0, 0.15, 0.20, False, False, "FromCorner", "Header", 0, True),
            (f"s_{mid}_4", mid, 9000 + i, 9, "Opp Fwd", 75, 92.0, 50.0, 0.18, 0.12, False, False, "FastBreak", "Foot", 1, True),
        ]
        for s in shots:
            conn.execute(
                """
                INSERT INTO fact_shot_events
                (shot_id, match_id, team_id, player_id, player_name, minute, x, y, xg, xgot,
                 is_goal, is_penalty, situation, shot_type, goal_diff_at_shot, is_11v11)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(s),
            )
        conn.execute(
            """
            INSERT INTO fact_match_half_stats
            (match_id, team_id, kickoff_utc, h1_momentum_mean, h2_momentum_mean, late_momentum_75_90)
            VALUES (?, 8564, ?, 12.0, 6.0, -4.0)
            """,
            [mid, ko],
        )
    # Add timeline events for match 1004 (review target)
    conn.execute(
        """
        INSERT INTO fact_match_timeline_events
        (match_id, event_seq, period, minute, overload_minute, continuous_min,
         event_type, team_id, is_home, player_id, home_score_after, away_score_after, is_own_goal)
        VALUES
        (1004, 1, 1, 40, 0, 40.0, 'GOAL', 8564, true, 2, 1, 0, false),
        (1004, 2, 2, 62, 0, 62.0, 'SUBSTITUTION', 8564, true, 1, 1, 0, false)
        """
    )
    return conn


def _sample_lineup() -> dict:
    return {
        "projected_xi": [
            {"player_id": 10, "player_name": "Mike Maignan", "slot_code": "GK", "expected_role": "GK", "pos_x": 0.10, "pos_y": 0.50, "p_start": 0.95},
            {"player_id": 11, "player_name": "CB Core", "slot_code": "CB", "expected_role": "CB", "pos_x": 0.28, "pos_y": 0.45, "p_start": 0.90},
            {"player_id": 12, "player_name": "WB Left", "slot_code": "LB", "expected_role": "WB_FB", "pos_x": 0.48, "pos_y": 0.15, "p_start": 0.85},
            {"player_id": 13, "player_name": "CM Anchor", "slot_code": "DM", "expected_role": "CM_DM", "pos_x": 0.45, "pos_y": 0.52, "p_start": 0.88},
            {"player_id": 14, "player_name": "AM Winger", "slot_code": "LW", "expected_role": "AM_W", "pos_x": 0.72, "pos_y": 0.25, "p_start": 0.82},
            {"player_id": 15, "player_name": "ST Pivot", "slot_code": "ST", "expected_role": "ST", "pos_x": 0.84, "pos_y": 0.50, "p_start": 0.86},
        ],
        "unavailable_ledger": [
            {"player_id": 99, "player_name": "Injured Star", "availability_status": "INJURED"},
        ],
    }


def test_spatial_grid_5x4_normalizes_and_is_finite():
    conn = _build_synthetic_conn()
    df_shots = conn.execute("SELECT * FROM fact_shot_events WHERE match_id = 1000").df()
    res = compute_spatial_grid_5x4(df_shots, 8564)
    assert res["measurement_mode"] == "direct"
    sum_for = sum(
        res["grid"][zn][ch]["share_for"]
        for zn in res["zones"]
        for ch in res["channels"]
    )
    sum_ag = sum(
        res["grid"][zn][ch]["share_against"]
        for zn in res["zones"]
        for ch in res["channels"]
    )
    assert abs(sum_for - 1.0) < 1e-3
    assert abs(sum_ag - 1.0) < 1e-3
    assert math.isfinite(res["totals"]["xg_for_np"])


def test_patterns_count_rest_roles_and_strict_causality():
    conn = _build_synthetic_conn()
    cutoff = datetime(2026, 9, 29, 17, 59, 59)  # 1s before match 1004
    payload = build_tactical_patterns_payload(
        conn=conn,
        our_team_id=8564,
        opp_team_id=9004,
        cutoff_utc=cutoff,
        our_coach={"avg_half_pitch_tilt": 0.55, "avg_proxy_ppda": 8.0, "five_channels": {}},
        opp_coach={"avg_proxy_ppda": 10.0, "style_code": "MID_BLOCK", "primary_formation": "4-4-2"},
        env_ctx={},
        tact_field={"tactical_deltas": {"att_mod": 1.03, "def_mod": 0.99, "personnel_att_mod": 1.0, "personnel_def_mod": 1.0}},
        our_lineup=_sample_lineup(),
        is_home=True,
        mode="review",
        match_id=1004,
    )
    # Strict causality: only 4 historical matches before cutoff (match 1004 excluded!)
    assert payload["sample_n"] == 4
    assert 3 <= len(payload["attack_patterns"]) <= 5
    assert 3 <= len(payload["defense_patterns"]) <= 5

    for p in payload["attack_patterns"] + payload["defense_patterns"]:
        assert any(r["is_rest_role"] for r in p["roles"])
        assert p["measurement_mode"] in ("direct", "proxy", "unavailable")
        assert math.isfinite(p["net_ev"]["net_ev"])

    assert payload["dual_track_summary"]["available"] is True
    assert len(payload["dual_track_audits"]) == len(payload["attack_patterns"]) + len(payload["defense_patterns"])
    assert len(payload["timeline_series"]["markers"]) >= 2


def test_viewmodel_rendering_and_injured_isolation():
    conn = _build_synthetic_conn()
    lineup = _sample_lineup()
    # Inject injured player id 99 directly into an engine pattern role to verify app-layer block guard
    tp = build_tactical_patterns_payload(
        conn=conn,
        our_team_id=8564,
        opp_team_id=9004,
        cutoff_utc=datetime(2026, 9, 29, 17, 59, 59),
        our_coach={"avg_half_pitch_tilt": 0.52, "avg_proxy_ppda": 8.5, "five_channels": {}},
        opp_coach={"avg_proxy_ppda": 9.8, "style_code": "PRESS", "primary_formation": "4-3-3"},
        env_ctx={},
        tact_field={"tactical_deltas": {}},
        our_lineup=lineup,
        is_home=True,
        mode="preview",
    )
    tp["attack_patterns"][0]["roles"][0]["player_id"] = 99
    e3 = {"available": True, "projected_lineup": lineup, "tactical_patterns": tp}

    vm = build_tactical_patterns_viewmodel(e3, mode="preview")
    assert vm["available"] is True
    assert len(vm["summary_lines"]) <= 3
    role_names = [r["player_name"] for r in vm["primary_attack_pattern"]["roles"]]
    assert "Injured Star" not in role_names

    html = render_tactical_patterns_html_section(vm)
    html_no_xmlns = html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in html_no_xmlns and "https://" not in html_no_xmlns
    assert html.count("<svg ") == 4
    assert "n=4" in html
    assert "代理" in html

    md = render_tactical_patterns_markdown_section(vm)
    assert "通用攻防模式" in md
    assert "n=4" in md


def test_empty_db_graceful_fallback():
    conn = duckdb.connect(":memory:")
    init_schema(conn)
    payload = build_tactical_patterns_payload(
        conn=conn,
        our_team_id=8564,
        opp_team_id=None,
        cutoff_utc=None,
        our_coach={},
        opp_coach={},
        env_ctx={},
        tact_field={},
        our_lineup={"projected_xi": []},
        is_home=True,
        mode="preview",
    )
    assert payload["available"] is True
    assert payload["sample_n"] == 0
    assert payload["spatial_grid_5x4"]["measurement_mode"] == "unavailable"
    assert math.isfinite(payload["net_ev_summary"]["overall_net_ev"])


def test_pattern_outcomes_conservation_and_review_rendering():
    conn = _build_synthetic_conn()
    cutoff = datetime(2026, 9, 29, 17, 59, 59)
    lineup = _sample_lineup()
    payload = build_tactical_patterns_payload(
        conn=conn,
        our_team_id=8564,
        opp_team_id=9004,
        cutoff_utc=cutoff,
        our_coach={"avg_half_pitch_tilt": 0.55, "avg_proxy_ppda": 8.0, "five_channels": {}},
        opp_coach={"avg_proxy_ppda": 10.0, "style_code": "MID_BLOCK", "primary_formation": "4-4-2"},
        env_ctx={},
        tact_field={"tactical_deltas": {"att_mod": 1.0, "def_mod": 1.0, "personnel_att_mod": 1.0, "personnel_def_mod": 1.0}},
        our_lineup=lineup,
        is_home=True,
        mode="review",
        match_id=1004,
    )
    po = payload["pattern_outcomes"]
    assert len(po["attack"]) == 5
    assert len(po["defense"]) == 5
    for r in po["attack"]:
        assert {"exp_shots", "exp_shots_on_target", "exp_goals", "act_shots", "act_shots_on_target", "act_goals"}.issubset(r.keys())
        assert r["exp_shots_on_target"] <= r["exp_shots"] + 1e-6
    for r in po["defense"]:
        assert {
            "exp_attacks_stopped", "exp_shots_blocked", "exp_shots_contested",
            "act_attacks_stopped", "act_shots_blocked", "act_shots_contested",
        }.issubset(r.keys())
    # Match 1004 has 3 our non-penalty shots (1 goal) -> conserved exactly across attack patterns
    assert abs(po["totals"]["act_attack_shots"] - 3.0) < 0.05
    assert abs(po["totals"]["act_attack_goals"] - 1.0) < 0.05

    vm = build_tactical_patterns_viewmodel({"available": True, "projected_lineup": lineup, "tactical_patterns": payload}, mode="review")
    assert vm["pattern_outcomes"]["available"] is True
    assert vm["pattern_outcomes"]["is_review"] is True
    html = render_tactical_patterns_html_section(vm)
    md = render_tactical_patterns_markdown_section(vm)
    from src.app.services.acceptance_service import _V60_JARGON_RE, _strip_markup_visible_text

    for tok in ("成功射门", "成功射正", "成功进球", "成功阻断进攻", "成功阻断射门", "成功干扰射门"):
        assert tok in html and tok in md
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(html)) == []
    assert _V60_JARGON_RE.findall(md) == []

