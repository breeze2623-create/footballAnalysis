"""Three-Role Verification Tests for P0 (Inference Fix) + P1 (8-Step Broadcast Desk) + P2 (6-Dim Closed-Loop Scorecard)."""

from __future__ import annotations

from datetime import datetime
import duckdb

from src.app.match_intel.broadcast_desk import build_pre_match_broadcast_desk
from src.app.match_intel.post_match_scorecard import build_post_match_prediction_scorecard
from src.app.rendering.broadcast_section import (
    render_broadcast_desk_html,
    render_broadcast_desk_markdown,
    render_post_match_scorecard_html,
    render_post_match_scorecard_markdown,
)
from src.app.services.acceptance_service import _V60_JARGON_RE, _strip_markup_visible_text
from src.app.services.analysis_service import _resolve_preview_target
from src.storage.schema import init_schema
from src.storage.snapshot_store import PreMatchSnapshotStore

_AI_BUZZWORDS = ("综上所述", "值得注意的是", "赋能", "抓手", "颗粒度", "底层逻辑")


def test_p0_resolve_preview_target_preserves_upcoming_and_horizon_metadata():
    conn = duckdb.connect(":memory:")
    init_schema(conn)
    conn.execute(
        """
        INSERT INTO meta_upcoming_fixture
        (team_id, next_match_id, next_opponent_id, next_opponent_name, next_competition,
         next_kickoff_utc, next_is_home, opp_last_kickoff_utc, updated_utc)
        VALUES (8564, 6112256, 8472, 'Sunderland', 'Europa League',
                '2026-12-10 20:00:00', true, '2026-12-06 14:00:00', '2026-12-10 18:00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO fact_schedule_horizon
        (team_id, match_id, competition_id, competition_name, opponent_id, opponent_name,
         kickoff_utc, is_home, finished)
        VALUES
        (8564, 6112256, 73, 'Europa League', 8472, 'Sunderland', '2026-12-10 20:00:00', true, false),
        (8564, 5749787, 55, 'Serie A', 9875, 'Napoli', '2026-12-13 19:45:00', false, false)
        """
    )
    cfg = {"fotmob_team_id": 8564}

    # Case 1: passing --opponent Sunderland while Sunderland IS meta_upcoming_fixture
    t1 = _resolve_preview_target(conn, cfg, "Sunderland", None, ref_utc=datetime(2026, 12, 10, 12, 0, 0))
    assert t1["match_id"] == 6112256
    assert t1["competition_id"] == 73
    assert t1["competition_name"] == "Europa League"
    assert t1["kickoff_utc"] == datetime(2026, 12, 10, 20, 0, 0)
    assert t1["matches_upcoming_fixture"] is True

    # Case 2: passing --opponent Napoli recovers real scheduled match from fact_schedule_horizon
    t2 = _resolve_preview_target(conn, cfg, "Napoli", None, ref_utc=datetime(2026, 12, 10, 12, 0, 0))
    assert t2["match_id"] == 5749787
    assert t2["competition_id"] == 55
    assert t2["competition_name"] == "Serie A"
    assert t2["is_home"] is False
    assert t2["matches_upcoming_fixture"] is True

    # Case 3: purely hypothetical opponent keeps kickoff_utc=None and matches_upcoming_fixture=False
    t3 = _resolve_preview_target(conn, cfg, "Imaginary FC", None, ref_utc=datetime(2026, 12, 10, 12, 0, 0))
    assert t3["match_id"] is None
    assert t3["kickoff_utc"] is None
    assert t3["matches_upcoming_fixture"] is False


def test_p1_p2_broadcast_desk_snapshot_and_scorecard_closed_loop(tmp_path):
    cfg = {"team_key": "ac_milan", "team_name": "AC Milan"}
    proj_xi = [
        {"player_id": i, "player_name": f"Player {i}", "slot_code": sc, "expected_role": r, "pos_x": 0.5, "pos_y": 0.5, "p_start": 0.85}
        for i, (sc, r) in enumerate(
            [
                ("GK", "GK"), ("LCB", "CB"), ("CB", "CB"), ("RCB", "CB"),
                ("LWB", "WB_FB"), ("LCM", "CM_DM"), ("RCM", "CM_DM"), ("RWB", "WB_FB"),
                ("LAM", "AM_W"), ("RAM", "AM_W"), ("ST", "ST"),
            ],
            start=1,
        )
    ]
    full_xi = list(proj_xi)
    full_xi[10] = {"player_id": 99, "player_name": "Star Striker", "slot_code": "ST", "expected_role": "ST", "pos_x": 0.85, "pos_y": 0.5, "p_start": 0.92}

    preview = {
        "available": True,
        "fixture": {
            "match_id": 6112256,
            "opponent": "Sunderland",
            "opponent_id": 8472,
            "competition": "Europa League",
            "kickoff_utc": "2026-12-10T20:00:00",
            "is_home": True,
            "venue_label": "主场",
        },
        "match_expected": {
            "headline": {"expected_npxg_for": 1.68, "expected_npxg_against": 1.02, "expected_net_npxg": 0.66},
            "raw_metrics": {"half_pitch_tilt": 0.60},
        },
    }
    e3 = {
        "available": True,
        "our_coach_profile": {"coach_name": "Ruben Amorim", "primary_formation": "3-4-2-1", "style_codes": ["POSSESSION_TERRITORIAL_CONTROL"], "style_vector": {"avg_possession_pct": 58.2, "avg_half_pitch_tilt": 0.60, "avg_proxy_ppda": 6.4}},
        "opp_coach_profile": {"coach_name": "Régis Le Bris", "primary_formation": "4-2-3-1", "style_codes": ["LOW_BLOCK_COUNTER_ATTACK"], "style_vector": {"avg_possession_pct": 43.1, "avg_half_pitch_tilt": 0.44, "avg_proxy_ppda": 11.2}},
        "environment": {
            "our_environment": {
                "rotation_propensity": 0.85,
                "strategic_posture": "STRATEGIC_ROTATION_LIKELY",
                "historical_cup_rotation": {"available": True, "cup_rotation_delta": 0.37},
                "next_fixture_7d": {"opponent_name": "Napoli", "competition_name": "Serie A", "is_home": False, "hours_after_target": 71.8, "next_opp_strong": True},
                "domestic_stakes_detail": {"competition_name": "Serie A", "rank_idx": 4, "pts": 33},
            }
        },
        "tactical_field": {"clash_code": "POSSESSION_VS_COMPACT_LOW_BLOCK"},
        "projected_lineup": {
            "formation": "3-4-2-1",
            "rotation_propensity_applied": 0.85,
            "projected_xi": proj_xi,
            "available_full_strength_xi": full_xi,
            "rotation_swap_ledger": [{"slot_code": "ST", "full_strength_player_name": "Star Striker", "projected_player_name": "Player 11"}],
            "unavailable_ledger": [{"player_name": "Adrien Rabiot", "reason": "肌肉拉伤"}],
        },
        "opp_projected_lineup": {"formation": "4-2-3-1"},
    }
    player_dossier = {
        "all_players": [
            {"player_id": 1, "player_name": "Player 1", "line": "GK", "projected_role_status": "PROJECTED_STARTER", "exp_xgot_faced": 1.1, "exp_rating": 7.0},
            {"player_id": 2, "player_name": "Player 2", "line": "DEF", "projected_role_status": "PROJECTED_STARTER", "exp_rating": 7.1},
            {"player_id": 9, "player_name": "Player 9", "line": "MID", "projected_role_status": "PROJECTED_STARTER", "exp_xa": 0.28, "exp_rating": 7.3},
            {"player_id": 11, "player_name": "Player 11", "line": "FWD", "projected_role_status": "PROJECTED_STARTER", "exp_xg": 0.45, "exp_xa": 0.12, "exp_rating": 7.2},
        ]
    }
    tp_vm = {
        "available": True,
        "net_ev_summary": {"overall_net_ev": 0.28},
        "attack_patterns": [{"pattern_id": "ATT_SHORT_BUILD", "label_zh": "阵地短传渗透", "spatial_chain_zh": "后场·中路 → 前场·中路", "net_ev": 0.45}],
        "defense_patterns": [{"pattern_id": "DEF_MID_BLOCK", "label_zh": "中位拦截陷阱", "spatial_chain_zh": "中场·中路 → 中场·左肋", "net_ev": -0.25}],
        "spatial_grid": {"totals": {"top_attack_channel": "Center"}},
        "summary_lines": ["整场攻防净值 +0.28。"],
    }

    desk, ledger = build_pre_match_broadcast_desk(
        cfg=cfg,
        preview=preview,
        engine2={"upcoming_schedule": {"rest_hours_before_next_match": 96.2, "rest_diff_vs_opponent_hours": -5.8}},
        engine3_tactical=e3,
        opp_profile={"key_players": [{"player_name": "Opp Wing", "rating": 7.2}]},
        player_dossier=player_dossier,
        scoreline_forecast={"outcome_probs": {"win_pct": 54.0, "draw_pct": 24.0, "loss_pct": 22.0}},
        tactical_patterns_view=tp_vm,
        cue_sheet={"three_storylines": ["看点一", "看点二"], "watch_windows": ["0-20分钟", "60分钟拐点"]},
        verified_intel=[{"source": "赛前发布会", "summary": "主帅明确表示本场会给年轻中场机会"}],
    )

    assert desk["available"] is True
    assert desk["step4_verified_intel"]["has_intel"] is True
    assert desk["step4_verified_intel"]["notes"][0]["model_injected"] is False
    assert desk["step5_lineups"]["show_dual_xi"] is True
    assert desk["step7_watchlist"]["total_items"] == 8
    assert len(ledger["watchlist"]) == 8

    # Freeze into PreMatchSnapshotStore and reload cleanly
    preview["prediction_ledger"] = ledger
    store = PreMatchSnapshotStore(snapshots_dir=tmp_path)
    saved_p = store.save_snapshot("ac_milan", preview, match_id=6112256, as_of_utc=datetime(2026, 12, 10, 18, 0, 0))
    assert saved_p is not None
    loaded_snap = store.load_snapshot("ac_milan", match_id=6112256, kickoff_utc="2026-12-10T20:00:00")
    assert loaded_snap is not None and loaded_snap.get("prediction_ledger") is not None

    # Render pre-match HTML & MD and check zero CDN, zero jargon, zero AI buzzwords
    desk_html = render_broadcast_desk_html(desk)
    desk_md = render_broadcast_desk_markdown(desk)
    assert "http://" not in desk_html and "https://" not in desk_html
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(desk_html)) == []
    assert _V60_JARGON_RE.findall(desk_md) == []
    for bw in _AI_BUZZWORDS:
        assert bw not in desk_md and bw not in desk_html

    # Post-match audit against the frozen snapshot
    review = {
        "match_info": {"match_id": 6112256, "goals_for": 3, "goals_against": 0, "close_game_ratio": 0.38},
        "match_actual": {"raw_metrics": {"open_play_xg_for": 2.54, "npxg_against": 0.42, "half_pitch_tilt": 0.43, "finishing_edge": 0.22, "gk_goals_prevented": 0.58}},
        "tactical_review": {"both_teams_mirror": {"our_formation": "3-4-2-1", "opp_formation": "4-2-3-1", "our_npxg": 2.54, "opp_npxg": 0.42}},
        "tactical_drift": {"our_substitution_drift": {"actual_first_sub_min": 46}},
        "engine3_tactical": {
            "tactical_patterns": {
                "spatial_grid_5x4_actual": {
                    "channels": ["Center"],
                    "zones": ["Box"],
                    "grid": {"Box": {"Center": {"xg_for": 1.87}}},
                }
            }
        },
        "tactical_patterns_view": {
            "dual_track_summary": {"process_hit_count": 8, "result_hit_count": 9, "total_patterns": 10, "max_deviation_label": "阵地短传渗透"}
        },
        "player_evaluation": {
            "all_players": [
                {"player_id": i, "player_name": f"Player {i}", "is_starter": True, "minutes_played": 90, "actual_rating": 7.5, "actual_xg": 0.6 if i == 11 else 0.0, "actual_xa": 0.2 if i == 9 else 0.0}
                for i in range(1, 10)
            ] + [
                {"player_id": 10, "player_name": "Actual SubA", "is_starter": True, "minutes_played": 90, "actual_rating": 7.8, "actual_xg": 0.2, "actual_xa": 0.1},
                {"player_id": 11, "player_name": "Player 11", "is_starter": True, "minutes_played": 90, "actual_rating": 7.9, "actual_xg": 0.8, "actual_xa": 0.0},
            ]
        },
    }
    sc = build_post_match_prediction_scorecard(review=review, saved_snapshot=loaded_snap)
    assert sc["available"] is True
    assert sc["ledger_source"] == "FROZEN_SNAPSHOT_LEDGER"
    assert sc["lineup_diff"]["hits"] == 10
    assert len(sc["dimensions"]) == 6
    assert sc["watchlist_summary"]["evaluated"] == 8
    assert sc["watchlist_summary"]["hits"] >= 6

    sc_html = render_post_match_scorecard_html(sc)
    sc_md = render_post_match_scorecard_markdown(sc)
    assert "http://" not in sc_html and "https://" not in sc_html
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(sc_html)) == []
    assert _V60_JARGON_RE.findall(sc_md) == []
    for bw in _AI_BUZZWORDS:
        assert bw not in sc_md and bw not in sc_html


def test_action_metrics_causality_and_news_media_overlay_closed_loop():
    from datetime import timedelta

    from src.app.match_intel.action_viewmodel import ACTION_META, build_action_metrics_viewmodel
    from src.engine.tactical.action_metrics import ACTION_KEYS, build_action_metrics_payload

    conn = duckdb.connect(":memory:")
    init_schema(conn)
    base_dt = datetime(2026, 10, 1, 18, 0, 0)
    # 3 historical matches + 1 future review match (match_id=2003)
    for i in range(4):
        mid = 2000 + i
        ko = base_dt + timedelta(days=7 * i)
        conn.execute(
            """
            INSERT INTO fact_matches_all_comps
            (match_id, team_id, competition, kickoff_utc, opponent_id, opponent_name,
             is_home, goals_for, goals_against, xg_for, xg_against, npxg_for, npxg_against,
             possession_pct, imputed_flag)
            VALUES (?, 8564, 'Serie A', ?, ?, 'Opp', true, 2, 0, 1.8, 0.7, 1.8, 0.7, 56.0, 0)
            """,
            [mid, ko, 9100 + i],
        )
        # Future match 2003 has extreme numbers to prove strict causal exclusion in preview
        mult = 10 if i == 3 else 1
        conn.execute(
            """
            INSERT INTO fact_player_match
            (match_id, team_id, player_id, player_name, position_line, is_starter, minutes_played,
             shots_in_box, shots_out_box, assists, chances_created, tackles_won,
             possession_lost, dribbled_past, errors_led_shot, passes_total, passes_accurate, xa)
            VALUES (?, 8564, 11, 'Lead Striker', 'FWD', true, 90, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [mid, 3 * mult, 1 * mult, 1, 2 * mult, 1, 10, 1, 0, 30, 24, 0.25],
        )
        conn.execute(
            """
            INSERT INTO fact_shot_events
            (shot_id, match_id, team_id, player_id, player_name, minute, x, y, xg, xgot,
             is_goal, is_penalty, situation, shot_type, goal_diff_at_shot, is_11v11)
            VALUES (?, ?, 8564, 11, 'Lead Striker', 35, 94.0, 34.0, 0.30, 0.45, true, false, 'RegularPlay', 'Foot', 0, true)
            """,
            [f"sh_{mid}_1", mid],
        )

    cutoff = base_dt + timedelta(days=21)  # exact kickoff of match 2003
    lineup = {
        "projected_xi": [{"player_id": 11, "player_name": "Lead Striker", "position_line": "FWD", "slot_code": "ST"}],
        "projected_bench": [],
    }
    tact_field = {"tactical_deltas": {"attack_mod": 1.0, "defense_mod": 1.0, "personnel_att_mod": 1.0}}

    pre_act = build_action_metrics_payload(
        conn=conn,
        our_team_id=8564,
        cutoff_utc=cutoff,
        our_lineup=lineup,
        tact_field=tact_field,
        mode="preview",
    )
    assert pre_act["available"] is True
    assert pre_act["sample_n"] == 3  # match 2003 strictly excluded!
    assert set(pre_act["team_expected"].keys()) == set(ACTION_KEYS)
    assert pre_act["team_expected"]["shots"] < 10.0  # would be > 12 if future match leaked
    assert pre_act["team_expected"]["misplaced_passes"] == 6.0

    rev_act = build_action_metrics_payload(
        conn=conn,
        our_team_id=8564,
        cutoff_utc=cutoff,
        our_lineup=lineup,
        tact_field=tact_field,
        mode="review",
        match_id=2003,
    )
    assert rev_act["sample_n"] == 3
    assert rev_act["team_actual"]["shots"] == 40.0
    assert rev_act["team_actual"]["shots_on_target"] == 1.0
    assert rev_act["team_delta"]["shots"] == round(40.0 - rev_act["team_expected"]["shots"], 2)

    pre_vm = build_action_metrics_viewmodel({"action_metrics": pre_act}, mode="preview")
    rev_vm = build_action_metrics_viewmodel({"action_metrics": rev_act}, mode="review")
    assert len(pre_vm["team_rows"]) == len(ACTION_META) == 9
    assert rev_vm["is_review"] is True

    # Verify news_lead + media_impact_overlay + action_metrics render cleanly with zero jargon/CDN/AI buzzwords
    desk, ledger = build_pre_match_broadcast_desk(
        cfg={"team_key": "club_a", "team_name": "Club Alpha"},
        preview={
            "fixture": {"match_id": 2003, "opponent": "Club Beta", "opponent_id": 9103, "competition": "Europa League", "is_home": True},
            "match_expected": {"headline": {"expected_npxg_for": 1.7, "expected_npxg_against": 0.9}, "raw_metrics": {"half_pitch_tilt": 0.58}},
        },
        engine2={"upcoming_schedule": {"rest_hours_before_next_match": 90.0}},
        engine3_tactical={
            "available": True,
            "our_coach_profile": {"coach_name": "Coach A", "primary_formation": "4-3-3", "style_codes": ["POSSESSION_TERRITORIAL_CONTROL"]},
            "opp_coach_profile": {"coach_name": "Coach B", "primary_formation": "4-4-2", "style_codes": ["LOW_BLOCK_COUNTER_ATTACK"]},
            "environment": {"our_environment": {"rotation_propensity": 0.25, "strategic_posture": "MODERATE_ROTATION_WATCH"}},
            "tactical_field": {"clash_code": "POSSESSION_VS_COMPACT_LOW_BLOCK"},
            "projected_lineup": {"formation": "4-3-3", "projected_xi": lineup["projected_xi"], "unavailable_ledger": []},
            "opp_projected_lineup": {"formation": "4-4-2"},
            "action_metrics": pre_act,
            "story_facts": {
                "available": True,
                "home_stadium_name": "Arena Alpha",
                "is_home": True,
                "is_first_recorded_meeting": True,
                "our_recent_form": {"available": True, "win_streak": 4, "clean_sheet_streak": 2},
                "opp_recent_form": {"available": True, "last_opponent": "Club Gamma", "last_goals_for": 1, "last_goals_against": 0},
                "opp_standings": {"domestic": {"competition_name": "Premier League", "rank": 18, "played": 15, "pts": 12, "in_relegation_zone": True}},
                "combined_unavailable_count": 10,
                "our_unavailable_count": 5,
                "opp_unavailable_count": 5,
            },
        },
        opp_profile={"key_players": {}},
        player_dossier={"all_players": []},
        scoreline_forecast={"outcome_probs": {"win_pct": 58.0, "draw_pct": 24.0, "loss_pct": 18.0}},
        tactical_patterns_view={"available": False},
        cue_sheet={"three_storylines": [], "watch_windows": []},
        verified_intel=[{"source": "当地体育报", "summary": "对手更衣室传出矛盾且客场可能为保级留力"}],
    )
    assert desk["news_lead"]["headline"]
    assert len(desk["media_impact_overlay"]) >= 2
    assert desk["step4_verified_intel"]["notes"][0]["model_injected"] is False
    assert desk["step4_verified_intel"]["notes"][0]["impact_direction"] == "OPP_MORALE_RISK"
    assert ledger["meta"]["team_expected_actions"]["shots"] == pre_act["team_expected"]["shots"]

    html_pre = render_broadcast_desk_html(desk)
    md_pre = render_broadcast_desk_markdown(desk)
    for token in ("赛前新闻开麦", "射门", "射正", "关键传球", "被抢断/丢球", "被突破", "防守失误", "误传"):
        assert token in html_pre
    for token in ("射门", "射正", "关键传球", "被突破", "防守失误", "误传", "场外 / 赛前新闻变量"):
        assert token in md_pre
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(html_pre)) == []
    assert _V60_JARGON_RE.findall(md_pre) == []
    for bw in _AI_BUZZWORDS:
        assert bw not in html_pre and bw not in md_pre

    # Audit media overlay + 9 actions in post-match scorecard
    sc_rev = build_post_match_prediction_scorecard(
        review={
            "match_info": {"match_id": 2003, "opponent": "Club Beta", "competition": "Europa League", "goals_for": 3, "goals_against": 0, "close_game_ratio": 0.4},
            "match_actual": {"raw_metrics": {"open_play_xg_for": 2.4, "npxg_against": 0.5, "half_pitch_tilt": 0.50, "finishing_edge": 0.3, "gk_goals_prevented": 0.3}},
            "tactical_review": {"both_teams_mirror": {"our_team": "Club Alpha", "opp_team": "Club Beta", "our_formation": "4-3-3", "opp_formation": "4-4-2", "our_npxg": 2.4, "opp_npxg": 0.5}},
            "engine3_tactical": {"action_metrics": rev_act, "tactical_patterns": {}},
            "tactical_patterns_view": {},
            "player_evaluation": {"all_players": [], "mvp": {"player_name": "Lead Striker", "actual_rating": 8.6}},
        },
        saved_snapshot={"prediction_ledger": ledger},
    )
    assert sc_rev["news_recap_lead"]
    assert len(sc_rev["media_overlay_audit"]) >= 2
    assert sc_rev["action_metrics_audit"]["is_review"] is True
    html_rev = render_post_match_scorecard_html(sc_rev)
    md_rev = render_post_match_scorecard_markdown(sc_rev)
    assert "9 项核心实战数据复盘" in html_rev and "9 项核心实战数据复盘" in md_rev
    assert "赛前新闻 / 场外变量赛后验真" in html_rev and "赛前新闻 / 场外变量赛后验真" in md_rev
    assert _V60_JARGON_RE.findall(_strip_markup_visible_text(html_rev)) == []
    assert _V60_JARGON_RE.findall(md_rev) == []

