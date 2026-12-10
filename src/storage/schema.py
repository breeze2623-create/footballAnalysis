from __future__ import annotations

import duckdb

DB_SCHEMA_VERSION = "3.2"


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotently initialize DuckDB tables & column migrations for both team DBs and league corpus DBs."""
    conn.execute("""
    CREATE TABLE IF NOT EXISTS meta_data_version (
        scope VARCHAR PRIMARY KEY,
        schema_version VARCHAR,
        fingerprint VARCHAR,
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS dim_opponent_baselines (
        team_id BIGINT PRIMARY KEY,
        team_name VARCHAR,
        league_id INT,
        matches_played INT,
        season_xg_for DOUBLE,
        season_xg_against DOUBLE,
        smoothed_xg_for_pm DOUBLE,
        smoothed_xg_against_pm DOUBLE,
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS meta_upcoming_fixture (
        team_id BIGINT PRIMARY KEY,
        next_match_id BIGINT,
        next_opponent_id BIGINT,
        next_opponent_name VARCHAR,
        next_competition VARCHAR,
        next_kickoff_utc TIMESTAMP,
        next_is_home BOOLEAN,
        opp_last_kickoff_utc TIMESTAMP,
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS fact_matches_all_comps (
        match_id BIGINT,
        team_id BIGINT,
        opponent_id BIGINT,
        opponent_name VARCHAR,
        competition VARCHAR,
        kickoff_utc TIMESTAMP,
        is_home BOOLEAN,
        goals_for INT,
        goals_against INT,
        xg_for DOUBLE,
        xg_against DOUBLE,
        npxg_for DOUBLE,
        npxg_against DOUBLE,
        open_play_xg_for DOUBLE,
        open_play_xg_against DOUBLE,
        set_play_xg_for DOUBLE,
        set_play_xg_against DOUBLE,
        xgot_for DOUBLE,
        xgot_against DOUBLE,
        possession_pct DOUBLE,
        own_half_passes_for INT,
        opp_half_passes_for INT,
        own_half_passes_against INT,
        opp_half_passes_against INT,
        box_touches_for INT,
        box_touches_against INT,
        poss_won_final3rd_for INT,
        def_actions_for INT,
        def_actions_against INT,
        total_duels_density INT,
        is_extra_time BOOLEAN,
        red_card_mins_for INT,
        red_card_mins_against INT,
        close_game_mins INT,
        total_mins INT,
        imputed_flag INT DEFAULT 0,
        PRIMARY KEY (match_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_shot_events (
        shot_id VARCHAR PRIMARY KEY,
        match_id BIGINT,
        team_id BIGINT,
        player_id BIGINT,
        player_name VARCHAR,
        minute INT,
        x DOUBLE,
        y DOUBLE,
        xg DOUBLE,
        xgot DOUBLE,
        is_goal BOOLEAN,
        is_penalty BOOLEAN,
        situation VARCHAR,
        shot_type VARCHAR,
        goal_diff_at_shot INT,
        is_11v11 BOOLEAN
    );

    CREATE TABLE IF NOT EXISTS fact_player_match (
        match_id BIGINT,
        team_id BIGINT,
        player_id BIGINT,
        player_name VARCHAR,
        position_line VARCHAR,
        in_matchday_squad BOOLEAN,
        is_starter BOOLEAN,
        minutes_played INT,
        sub_on_min INT,
        sub_off_min INT,
        rating DOUBLE,
        goals INT,
        assists INT,
        xg DOUBLE,
        xgot DOUBLE,
        xa DOUBLE,
        shots_in_box INT,
        shots_out_box INT,
        big_chances_missed INT,
        chances_created INT,
        passes_accurate INT,
        passes_total INT,
        passes_final3rd INT,
        line_breaking_passes INT,
        long_balls_acc INT,
        crosses_acc INT,
        dribbles_succ INT,
        dribbles_att INT,
        fouls_drawn INT,
        possession_lost INT,
        tackles_won INT,
        dribbled_past INT,
        interceptions INT,
        blocks INT,
        duels_won INT,
        duels_total INT,
        aerials_won INT,
        aerials_total INT,
        errors_led_shot INT,
        yellow_cards INT,
        red_cards INT,
        fouls_committed INT,
        saves INT,
        goals_prevented DOUBLE,
        high_claims INT,
        sweeper_actions INT,
        distance_km DOUBLE,
        sprints INT,
        age INT DEFAULT 0,
        tactical_role VARCHAR DEFAULT '',
        formation VARCHAR DEFAULT '',
        pos_x DOUBLE DEFAULT 0.0,
        pos_y DOUBLE DEFAULT 0.0,
        recoveries INT DEFAULT 0,
        touches INT DEFAULT 0,
        touches_opp_box INT DEFAULT 0,
        clearances INT DEFAULT 0,
        headed_clearances INT DEFAULT 0,
        defensive_actions_total INT DEFAULT 0,
        duels_lost INT DEFAULT 0,
        diving_saves INT DEFAULT 0,
        xgot_faced DOUBLE DEFAULT 0.0,
        punches INT DEFAULT 0,
        injured_sub_out BOOLEAN DEFAULT FALSE,
        PRIMARY KEY (match_id, player_id)
    );

    CREATE TABLE IF NOT EXISTS fact_injuries_meta (
        player_name_norm VARCHAR,
        club_id INT,
        muscle_injury_flag INT,
        impact_injury_flag INT,
        current_injury VARCHAR,
        updated_utc TIMESTAMP,
        PRIMARY KEY (club_id, player_name_norm)
    );

    CREATE TABLE IF NOT EXISTS fact_team_match_context (
        match_id BIGINT,
        team_id BIGINT,
        opponent_id BIGINT,
        opponent_name VARCHAR,
        competition VARCHAR,
        kickoff_utc TIMESTAMP,
        is_home BOOLEAN,
        goals_for INT,
        goals_against INT,
        xg_for DOUBLE,
        xg_against DOUBLE,
        npxg_for DOUBLE,
        npxg_against DOUBLE,
        possession_pct DOUBLE,
        own_half_passes_for INT,
        opp_half_passes_for INT,
        own_half_passes_against INT,
        opp_half_passes_against INT,
        def_actions_for INT,
        def_actions_against INT,
        total_duels_density INT,
        is_extra_time BOOLEAN,
        red_card_mins_for INT,
        red_card_mins_against INT,
        close_game_mins INT,
        total_mins INT,
        imputed_flag INT DEFAULT 0,
        PRIMARY KEY (match_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_match_weather (
        match_id BIGINT PRIMARY KEY,
        temperature DOUBLE,
        relative_humidity DOUBLE,
        precipitation DOUBLE,
        wind_speed DOUBLE,
        description VARCHAR
    );

    CREATE TABLE IF NOT EXISTS fact_player_unavailable (
        match_id BIGINT,
        team_id BIGINT,
        player_id BIGINT,
        player_name VARCHAR,
        age INT,
        unavail_type VARCHAR,
        injury_id INT,
        expected_return VARCHAR,
        PRIMARY KEY (match_id, team_id, player_id)
    );

    CREATE TABLE IF NOT EXISTS fact_match_tactical_meta (
        match_id BIGINT,
        team_id BIGINT,
        kickoff_utc TIMESTAMP,
        competition_id INT,
        competition_name VARCHAR,
        coach_id BIGINT,
        coach_name VARCHAR,
        formation VARCHAR,
        opp_team_id BIGINT,
        opp_coach_id BIGINT,
        opp_coach_name VARCHAR,
        opp_formation VARCHAR,
        att_zone_left DOUBLE,
        att_zone_center DOUBLE,
        att_zone_right DOUBLE,
        att_zone_h1_left DOUBLE,
        att_zone_h1_center DOUBLE,
        att_zone_h1_right DOUBLE,
        att_zone_h2_left DOUBLE,
        att_zone_h2_center DOUBLE,
        att_zone_h2_right DOUBLE,
        starter_avg_age DOUBLE,
        PRIMARY KEY (match_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_match_substitutions (
        match_id BIGINT,
        team_id BIGINT,
        sub_seq INT,
        kickoff_utc TIMESTAMP,
        minute INT,
        player_in_id BIGINT,
        player_in_name VARCHAR,
        player_in_role VARCHAR,
        player_out_id BIGINT,
        player_out_name VARCHAR,
        player_out_role VARCHAR,
        score_diff_at_sub INT,
        injured_out BOOLEAN,
        PRIMARY KEY (match_id, team_id, sub_seq)
    );

    CREATE TABLE IF NOT EXISTS fact_standings_snapshot (
        competition_id INT,
        team_id BIGINT,
        team_name VARCHAR,
        competition_name VARCHAR,
        rank_idx INT,
        total_teams INT,
        played INT,
        wins INT,
        draws INT,
        losses INT,
        pts INT,
        goal_diff INT,
        pts_to_top1 INT,
        pts_to_top4 INT,
        pts_to_top8 INT,
        pts_to_playoff_cut INT,
        pts_to_relegation INT,
        snapshot_as_of_utc TIMESTAMP,
        PRIMARY KEY (competition_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_schedule_horizon (
        team_id BIGINT,
        match_id BIGINT,
        competition_id INT,
        competition_name VARCHAR,
        opponent_id BIGINT,
        opponent_name VARCHAR,
        kickoff_utc TIMESTAMP,
        is_home BOOLEAN,
        finished BOOLEAN,
        PRIMARY KEY (team_id, match_id)
    );
    """)

    # Idempotent column migration for pre-V3.2 DuckDB files
    migrations = [
        ("age", "INT DEFAULT 0"),
        ("tactical_role", "VARCHAR DEFAULT ''"),
        ("formation", "VARCHAR DEFAULT ''"),
        ("pos_x", "DOUBLE DEFAULT 0.0"),
        ("pos_y", "DOUBLE DEFAULT 0.0"),
        ("recoveries", "INT DEFAULT 0"),
        ("touches", "INT DEFAULT 0"),
        ("touches_opp_box", "INT DEFAULT 0"),
        ("clearances", "INT DEFAULT 0"),
        ("headed_clearances", "INT DEFAULT 0"),
        ("defensive_actions_total", "INT DEFAULT 0"),
        ("duels_lost", "INT DEFAULT 0"),
        ("diving_saves", "INT DEFAULT 0"),
        ("xgot_faced", "DOUBLE DEFAULT 0.0"),
        ("punches", "INT DEFAULT 0"),
        ("injured_sub_out", "BOOLEAN DEFAULT FALSE"),
        ("usual_pos_id", "INT DEFAULT -1"),
        ("match_pos_id", "INT DEFAULT -1"),
    ]
    for col, col_def in migrations:
        conn.execute(f"ALTER TABLE fact_player_match ADD COLUMN IF NOT EXISTS {col} {col_def}")
