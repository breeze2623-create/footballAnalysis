"""Application Rendering Layer: SVG/PNG charts, Markdown, and zero-CDN HTML dashboards."""
from src.app.rendering.charts_png import (  # noqa: F401
    _configure_matplotlib_cjk,
    save_player_delta_png,
    save_radar_png,
    save_readiness_quadrant_png,
    save_scoreline_forecast_png,
    save_workload_png,
)
from src.app.rendering.charts_service import (  # noqa: F401
    generate_all_charts,
    generate_preview_charts,
    generate_review_charts,
)
from src.app.rendering.charts_svg import (  # noqa: F401
    render_player_delta_svg,
    render_radar_svg,
    render_readiness_quadrant_svg,
    render_scoreline_forecast_svg,
    render_workload_svg,
)
from src.app.rendering.html_renderer import (  # noqa: F401
    render_html_report,
    render_match_preview_html,
    render_match_review_html,
)
from src.app.rendering.label_layout import (  # noqa: F401
    compute_quadrant_bounds,
    place_non_overlapping_labels,
    select_quadrant_players,
    short_quadrant_label,
)
from src.app.rendering.markdown_renderer import (  # noqa: F401
    render_fatigue_backtest_markdown,
    render_markdown_report,
    render_match_preview_markdown,
    render_match_review_markdown,
)
from src.app.rendering.theme import (  # noqa: F401
    FONT_STACK,
    STYLE_MAP,
    build_base_html_css,
    fmt_axis_delta,
    fmt_axis_raw,
    fmt_val,
)
