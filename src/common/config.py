from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.common.paths import get_config_path, get_reference_dir


REQUIRED_TEAM_KEYS = (
    "team_key",
    "team_name",
    "fotmob_team_id",
    "fotmob_team_slug",
    "fotmob_league_id",
    "fotmob_league_slug",
    "home_stadium",
)


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference_stadiums(reference_dir: Optional[Path] = None) -> Dict[str, Any]:
    ref_dir = Path(reference_dir) if reference_dir is not None else get_reference_dir()
    return _read_json_safe(ref_dir / "stadiums.json")


def load_reference_league_priors(reference_dir: Optional[Path] = None) -> Dict[str, Any]:
    ref_dir = Path(reference_dir) if reference_dir is not None else get_reference_dir()
    return _read_json_safe(ref_dir / "league_priors.json")


def merge_team_config(raw_cfg: Dict[str, Any], reference_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Merge lightweight team config with reusable L0 reference league priors and stadium coordinates."""
    missing = [k for k in REQUIRED_TEAM_KEYS if k not in raw_cfg]
    if missing:
        raise ValueError(f"球队配置缺少必要字段: {', '.join(missing)}")

    league_slug = str(raw_cfg.get("fotmob_league_slug") or "").strip().lower()
    priors_doc = load_reference_league_priors(reference_dir)
    default_priors = dict(priors_doc.get("default") or {})
    league_priors = dict((priors_doc.get("leagues") or {}).get(league_slug) or {})

    # Priority: team config explicit values > league reference priors > global defaults
    merged: Dict[str, Any] = {
        "bayesian_k": 5,
        "league_prior_npxg": 1.32,
        "league_prior_npxga": 1.32,
        "min_player_minutes": 270,
        "sliding_window_minutes": 900,
    }
    merged.update(default_priors)
    merged.update(league_priors)
    merged.update(raw_cfg)

    # Merge reusable stadium coordinates (all european + league stadiums + team overrides)
    stadiums_doc = load_reference_stadiums(reference_dir)
    leagues_map = stadiums_doc.get("leagues") or {}
    merged_coords: Dict[str, Any] = {}
    for lg_name, coords in leagues_map.items():
        if isinstance(coords, dict) and lg_name != league_slug:
            merged_coords.update(coords)
    if isinstance(leagues_map.get(league_slug), dict):
        merged_coords.update(leagues_map[league_slug])
    # Always include team's own home stadium under team_name
    hs = merged.get("home_stadium") or {}
    if "lat" in hs and "lon" in hs:
        merged_coords.setdefault(str(merged["team_name"]), [float(hs["lat"]), float(hs["lon"])])
    if isinstance(raw_cfg.get("stadium_coords"), dict):
        merged_coords.update(raw_cfg["stadium_coords"])
    merged["stadium_coords"] = merged_coords
    return merged


def load_team_config(team_key: str, reference_dir: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = get_config_path(team_key)
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到球队配置文件: {cfg_path}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return merge_team_config(raw_cfg, reference_dir=reference_dir)
