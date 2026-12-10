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


def _slug_key(val: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(val or "").strip().lower()).strip("_") or "team"


def _slug_hyphen(val: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", str(val or "").strip().lower()).strip("-") or "team"


def resolve_or_build_team_config(
    team_key: Optional[str] = None,
    *,
    team_id: Optional[int] = None,
    team_name: Optional[str] = None,
    league_id: Optional[int] = None,
    league_slug: Optional[str] = None,
    lake_db_path: Optional[Path] = None,
    reference_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Resolve team config for ANY club without requiring a hardcoded `config/<team>.json` file.
    Priority:
      1. Matching `config/<team_key>.json` (only if `team_id` is unset or matches config's `fotmob_team_id`)
      2. Dynamic lookup in Master Historical Lakehouse (`dim_teams_master` / `dim_competitions_master`)
      3. Dynamic lookup in archived L1 RawStore (`database/raw/fotmob/teams/team_<id>.json`)
      4. Clean dynamic config synthesized from provided identifiers + L0 reference priors/stadiums.
    """
    from src.common.paths import get_fotmob_raw_dir, get_master_lake_db_path

    tk_clean = _slug_key(team_key) if team_key else ""
    req_tid = int(team_id) if team_id is not None and int(team_id) > 0 else 0

    # 1. Existing static config match (strictly verifying team_id alignment to avoid cross-team contamination)
    if tk_clean:
        cfg_path = get_config_path(tk_clean)
        if cfg_path.exists():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_tid = int(raw_cfg.get("fotmob_team_id") or 0)
            if req_tid <= 0 or req_tid == cfg_tid:
                return merge_team_config(raw_cfg, reference_dir=reference_dir)

    # Also check all config/*.json files if caller passed team_id matching a known static config
    if req_tid > 0 and not tk_clean:
        from src.common.paths import get_config_dir
        cdir = get_config_dir()
        if cdir.exists():
            for cp in sorted(cdir.glob("*.json")):
                try:
                    rc = json.loads(cp.read_text(encoding="utf-8"))
                    if int(rc.get("fotmob_team_id") or 0) == req_tid:
                        return merge_team_config(rc, reference_dir=reference_dir)
                except Exception:
                    continue

    # 2. Dynamic lookup in Master Historical Lakehouse
    resolved_tid = req_tid
    resolved_name = str(team_name or "").strip()
    resolved_slug = ""
    resolved_lid = int(league_id) if league_id is not None and int(league_id) > 0 else 0
    resolved_lslug = str(league_slug or "").strip().lower().replace("_", "-")
    stad_name = ""
    stad_lat = 0.0
    stad_lon = 0.0

    lp = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    if lp.exists() and lp.stat().st_size > 0:
        try:
            import duckdb
            con = duckdb.connect(str(lp), read_only=True)
            try:
                row = None
                if resolved_tid > 0:
                    df = con.execute("SELECT * FROM dim_teams_master WHERE team_id = ? LIMIT 1", [resolved_tid]).df()
                    if not df.empty:
                        row = df.iloc[0].to_dict()
                if row is None and (tk_clean or resolved_name):
                    q_variants = {
                        v for v in (
                            tk_clean,
                            tk_clean.replace("_", "-"),
                            tk_clean.replace("_", " "),
                            resolved_name.lower(),
                        ) if v
                    }
                    df_all = con.execute("SELECT * FROM dim_teams_master").df()
                    for _, r in df_all.iterrows():
                        cand_vals = {
                            str(r.get("team_name") or "").strip().lower(),
                            str(r.get("short_name") or "").strip().lower(),
                            str(r.get("slug") or "").strip().lower(),
                            _slug_key(str(r.get("team_name") or "")),
                        }
                        if q_variants & cand_vals:
                            row = r.to_dict()
                            break
                if row is not None:
                    resolved_tid = resolved_tid or int(row.get("team_id") or 0)
                    resolved_name = resolved_name or str(row.get("team_name") or "")
                    resolved_slug = str(row.get("slug") or "")
                    if resolved_lid <= 0:
                        resolved_lid = int(row.get("primary_league_id") or 0)
                    if not resolved_lslug:
                        resolved_lslug = str(row.get("primary_league_slug") or "")
                    stad_name = str(row.get("stadium_name") or "")
                    stad_lat = float(row.get("stadium_lat") or 0.0)
                    stad_lon = float(row.get("stadium_lon") or 0.0)
                if resolved_lid > 0 and not resolved_lslug:
                    cdf = con.execute(
                        "SELECT competition_name FROM dim_competitions_master WHERE competition_id = ? LIMIT 1",
                        [resolved_lid],
                    ).df()
                    if not cdf.empty:
                        resolved_lslug = _slug_hyphen(str(cdf.iloc[0]["competition_name"] or ""))
            finally:
                con.close()
        except Exception:
            pass

    # 3. Dynamic lookup from L1 RawStore team_<id>.json
    if resolved_tid > 0 and (not resolved_name or resolved_lid <= 0 or (stad_lat == 0.0 and stad_lon == 0.0)):
        raw_t = get_fotmob_raw_dir("teams") / f"team_{resolved_tid}.json"
        if raw_t.exists():
            try:
                tdoc = json.loads(raw_t.read_text(encoding="utf-8"))
                det = tdoc.get("details") or {}
                resolved_name = resolved_name or str(det.get("name") or det.get("shortName") or "")
                if resolved_lid <= 0:
                    resolved_lid = int(det.get("primaryLeagueId") or 0)
                if not resolved_lslug and det.get("primaryLeagueName"):
                    resolved_lslug = _slug_hyphen(str(det.get("primaryLeagueName")))
                venue = ((tdoc.get("overview") or {}).get("venue") or {}).get("widget") or {}
                stad_name = stad_name or str(venue.get("name") or "")
                loc = venue.get("location") or []
                if isinstance(loc, (list, tuple)) and len(loc) >= 2 and stad_lat == 0.0 and stad_lon == 0.0:
                    stad_lat = float(loc[0] or 0.0)
                    stad_lon = float(loc[1] or 0.0)
            except Exception:
                pass

    # 4. Synthesize clean team config (strictly isolated team_key, never polluting another team's DB)
    final_name = resolved_name or (team_key.replace("_", " ").replace("-", " ").title() if team_key else f"Team {resolved_tid}")
    final_tk = tk_clean if (tk_clean and (req_tid <= 0 or not get_config_path(tk_clean).exists())) else _slug_key(final_name if resolved_name else f"team_{resolved_tid}")
    final_slug = resolved_slug or _slug_hyphen(final_name)

    # Check L0 stadiums.json if lat/lon still missing
    if stad_lat == 0.0 and stad_lon == 0.0:
        sdoc = load_reference_stadiums(reference_dir)
        for coords in (sdoc.get("leagues") or {}).values():
            if isinstance(coords, dict) and final_name in coords:
                c = coords[final_name]
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    stad_lat, stad_lon = float(c[0]), float(c[1])
                    break

    raw_cfg: Dict[str, Any] = {
        "team_key": final_tk,
        "team_name": final_name,
        "fotmob_team_id": int(resolved_tid),
        "fotmob_team_slug": final_slug,
        "fotmob_league_id": int(resolved_lid),
        "fotmob_league_slug": resolved_lslug or (f"league-{resolved_lid}" if resolved_lid > 0 else "global"),
        "home_stadium": {
            "name": stad_name or f"{final_name} Stadium",
            "lat": float(stad_lat),
            "lon": float(stad_lon),
        },
        "is_dynamic_config": True,
    }
    return merge_team_config(raw_cfg, reference_dir=reference_dir)

