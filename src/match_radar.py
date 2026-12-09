"""Backwards-compatible shim re-exporting radar analytics from `src.app.radar`."""
from src.app.radar import (  # noqa: F401
    FIVE_CHANNEL_AXES,
    GK_PLAYER_AXES,
    MATCH_RADAR_AXES,
    OUTFIELD_PLAYER_AXES,
    _compute_baseline_from_matches,
    _compute_fatigue_multipliers,
    _compute_match_expectation,
    _score_gk_player,
    _score_outfield_player,
    build_all_radar_outputs,
    build_player_line_radars,
    build_post_match_review,
    build_pre_match_preview,
    build_team_and_channel_radars,
    normalize_axis,
    normalize_match_vector,
)
