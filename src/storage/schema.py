from __future__ import annotations

import duckdb

DB_SCHEMA_VERSION = "6.0"


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotently initialize DuckDB tables & column migrations for team, corpus, opponent, and master lake DBs."""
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
    CREATE TABLE IF NOT EXISTS dim_teams_master (
        team_id BIGINT PRIMARY KEY,
        team_name VARCHAR,
        short_name VARCHAR,
        slug VARCHAR,
        primary_league_id INT DEFAULT 0,
        primary_league_slug VARCHAR DEFAULT '',
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS dim_competitions_master (
        competition_id INT PRIMARY KEY,
        competition_name VARCHAR,
        competition_tier VARCHAR DEFAULT '',
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS dim_players_master (
        player_id BIGINT PRIMARY KEY,
        player_name VARCHAR,
        latest_team_id BIGINT DEFAULT 0,
        latest_position_line VARCHAR DEFAULT '',
        latest_tactical_role VARCHAR DEFAULT '',
        usual_pos_id INT DEFAULT -1,
        latest_age INT DEFAULT 0,
        first_seen_utc TIMESTAMP,
        last_seen_utc TIMESTAMP,
        total_matches_recorded INT DEFAULT 0,
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS dim_coaches_master (
        coach_id BIGINT PRIMARY KEY,
        coach_name VARCHAR,
        latest_team_id BIGINT DEFAULT 0,
        first_seen_utc TIMESTAMP,
        last_seen_utc TIMESTAMP,
        total_matches_recorded INT DEFAULT 0,
        updated_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS fact_coach_tenure_history (
        coach_id BIGINT,
        team_id BIGINT,
        coach_name VARCHAR,
        first_match_utc TIMESTAMP,
        last_match_utc TIMESTAMP,
        matches_count INT DEFAULT 0,
        PRIMARY KEY (coach_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_standings_history (
        competition_id INT,
        team_id BIGINT,
        snapshot_date VARCHAR,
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
        PRIMARY KEY (competition_id, team_id, snapshot_date)
    );

    CREATE TABLE IF NOT EXISTS meta_ingestion_registry (
        entity_type VARCHAR,
        entity_id VARCHAR,
        source VARCHAR,
        parser_version VARCHAR,
        competition_id INT DEFAULT 0,
        season_tag VARCHAR DEFAULT '',
        kickoff_utc TIMESTAMP,
        content_hash VARCHAR DEFAULT '',
        ingested_utc TIMESTAMP,
        PRIMARY KEY (entity_type, entity_id)
    );

    CREATE TABLE IF NOT EXISTS fact_squad_availability (
        team_id BIGINT,
        player_id BIGINT,
        source VARCHAR,
        as_of_utc TIMESTAMP,
        player_name VARCHAR,
        status_code VARCHAR,
        unavail_type VARCHAR,
        injury_id INT DEFAULT 0,
        expected_return VARCHAR DEFAULT '',
        expected_return_date VARCHAR DEFAULT '',
        is_confirmed_out BOOLEAN DEFAULT TRUE,
        reason_detail VARCHAR DEFAULT '',
        PRIMARY KEY (team_id, player_id, source)
    );

    CREATE TABLE IF NOT EXISTS fact_match_half_stats (
        match_id BIGINT,
        team_id BIGINT,
        kickoff_utc TIMESTAMP,
        h1_xg_for DOUBLE DEFAULT 0.0,
        h1_xg_against DOUBLE DEFAULT 0.0,
        h2_xg_for DOUBLE DEFAULT 0.0,
        h2_xg_against DOUBLE DEFAULT 0.0,
        h1_poss_for DOUBLE DEFAULT 50.0,
        h2_poss_for DOUBLE DEFAULT 50.0,
        h1_shots_for INT DEFAULT 0,
        h1_shots_against INT DEFAULT 0,
        h2_shots_for INT DEFAULT 0,
        h2_shots_against INT DEFAULT 0,
        h1_momentum_mean DOUBLE DEFAULT 0.0,
        h2_momentum_mean DOUBLE DEFAULT 0.0,
        late_momentum_75_90 DOUBLE DEFAULT 0.0,
        big_chances_for INT DEFAULT 0,
        big_chances_against INT DEFAULT 0,
        big_chances_missed_for INT DEFAULT 0,
        shots_in_box_for INT DEFAULT 0,
        shots_in_box_against INT DEFAULT 0,
        shots_out_box_for INT DEFAULT 0,
        corners_for INT DEFAULT 0,
        corners_against INT DEFAULT 0,
        acc_crosses_for INT DEFAULT 0,
        acc_long_balls_for INT DEFAULT 0,
        offsides_for INT DEFAULT 0,
        clearances_for INT DEFAULT 0,
        ground_duels_won_for INT DEFAULT 0,
        aerials_won_for INT DEFAULT 0,
        dribbles_succ_for INT DEFAULT 0,
        fouls_for INT DEFAULT 0,
        yellow_cards_for INT DEFAULT 0,
        red_cards_for INT DEFAULT 0,
        PRIMARY KEY (match_id, team_id)
    );

    CREATE TABLE IF NOT EXISTS fact_match_referee_venue (
        match_id BIGINT PRIMARY KEY,
        kickoff_utc TIMESTAMP,
        referee_id BIGINT DEFAULT 0,
        referee_name VARCHAR DEFAULT '',
        referee_country VARCHAR DEFAULT '',
        ref_matches_officiated INT DEFAULT 0,
        ref_avg_yellows DOUBLE DEFAULT 0.0,
        ref_avg_reds DOUBLE DEFAULT 0.0,
        ref_avg_penalties DOUBLE DEFAULT 0.0,
        stadium_name VARCHAR DEFAULT '',
        stadium_city VARCHAR DEFAULT '',
        stadium_country VARCHAR DEFAULT '',
        stadium_lat DOUBLE DEFAULT 0.0,
        stadium_lon DOUBLE DEFAULT 0.0,
        stadium_capacity INT DEFAULT 0,
        stadium_surface VARCHAR DEFAULT '',
        attendance INT DEFAULT 0,
        leg_info VARCHAR DEFAULT '',
        total_starter_mv_home BIGINT DEFAULT 0,
        total_starter_mv_away BIGINT DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS fact_team_league_splits (
        competition_id INT,
        team_id BIGINT,
        split_type VARCHAR,
        team_name VARCHAR,
        competition_name VARCHAR,
        played INT DEFAULT 0,
        wins INT DEFAULT 0,
        draws INT DEFAULT 0,
        losses INT DEFAULT 0,
        goals_for INT DEFAULT 0,
        goals_against INT DEFAULT 0,
        pts INT DEFAULT 0,
        xg_for DOUBLE DEFAULT 0.0,
        xg_against DOUBLE DEFAULT 0.0,
        snapshot_as_of_utc TIMESTAMP,
        PRIMARY KEY (competition_id, team_id, split_type)
    );

    CREATE TABLE IF NOT EXISTS fact_team_transfers_summary (
        team_id BIGINT,
        season_tag VARCHAR,
        players_in_count INT DEFAULT 0,
        players_out_count INT DEFAULT 0,
        extensions_count INT DEFAULT 0,
        squad_churn_ratio DOUBLE DEFAULT 0.0,
        updated_utc TIMESTAMP,
        PRIMARY KEY (team_id, season_tag)
    );

    CREATE TABLE IF NOT EXISTS fact_match_pre_odds (
        match_id BIGINT PRIMARY KEY,
        home_team_id BIGINT DEFAULT 0,
        away_team_id BIGINT DEFAULT 0,
        kickoff_utc TIMESTAMP,
        implied_p_home DOUBLE DEFAULT 0.0,
        implied_p_draw DOUBLE DEFAULT 0.0,
        implied_p_away DOUBLE DEFAULT 0.0,
        odds_home DOUBLE DEFAULT 0.0,
        odds_draw DOUBLE DEFAULT 0.0,
        odds_away DOUBLE DEFAULT 0.0,
        source VARCHAR DEFAULT 'fotmob',
        captured_utc TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS fact_match_timeline_events (
        match_id BIGINT,
        event_seq INT,
        period INT,
        minute INT,
        overload_minute INT,
        continuous_min DOUBLE,
        event_type VARCHAR,
        team_id BIGINT,
        is_home BOOLEAN,
        player_id BIGINT,
        home_score_after INT,
        away_score_after INT,
        is_own_goal BOOLEAN,
        PRIMARY KEY (match_id, event_seq)
    );
    """)

    # Idempotent column migration for pre-V3.2/V4.0/V5.0/V6.0 DuckDB files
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
        ("top_speed_kmh", "DOUBLE"),
        ("running_m", "DOUBLE"),
        ("sprinting_m", "DOUBLE"),
        ("walking_m", "DOUBLE"),
        ("jogging_m", "DOUBLE"),
        ("tracking_available", "BOOLEAN DEFAULT FALSE"),
        ("npxg", "DOUBLE DEFAULT 0.0"),
        ("crosses_total", "INT DEFAULT 0"),
        ("long_balls_total", "INT DEFAULT 0"),
        ("saves_inside_box", "INT DEFAULT 0"),
        ("has_line_breaking_passes", "BOOLEAN DEFAULT TRUE"),
    ]
    for col, col_def in migrations:
        conn.execute(f"ALTER TABLE fact_player_match ADD COLUMN IF NOT EXISTS {col} {col_def}")

    for tbl in ("fact_matches_all_comps", "fact_team_match_context"):
        conn.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS competition_id INT DEFAULT 0")
        conn.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS season_tag VARCHAR DEFAULT ''")

    for col, col_def in (
        ("position_ids_desc", "VARCHAR DEFAULT ''"),
        ("height_cm", "INT DEFAULT 0"),
        ("date_of_birth", "VARCHAR DEFAULT ''"),
        ("market_value_eur", "BIGINT DEFAULT 0"),
        ("shirt_number", "VARCHAR DEFAULT ''"),
    ):
        conn.execute(f"ALTER TABLE dim_players_master ADD COLUMN IF NOT EXISTS {col} {col_def}")

    for col, col_def in (
        ("stadium_name", "VARCHAR DEFAULT ''"),
        ("stadium_lat", "DOUBLE DEFAULT 0.0"),
        ("stadium_lon", "DOUBLE DEFAULT 0.0"),
        ("stadium_surface", "VARCHAR DEFAULT ''"),
        ("stadium_capacity", "INT DEFAULT 0"),
        ("country_code", "VARCHAR DEFAULT ''"),
    ):
        conn.execute(f"ALTER TABLE dim_teams_master ADD COLUMN IF NOT EXISTS {col} {col_def}")

    for col, col_def in (
        ("wins", "INT DEFAULT 0"),
        ("draws", "INT DEFAULT 0"),
        ("losses", "INT DEFAULT 0"),
        ("points_per_game", "DOUBLE DEFAULT 0.0"),
        ("season_tag", "VARCHAR DEFAULT ''"),
        ("source", "VARCHAR DEFAULT 'match_derived'"),
    ):
        conn.execute(f"ALTER TABLE fact_coach_tenure_history ADD COLUMN IF NOT EXISTS {col} {col_def}")
