from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from src.common.logging_setup import get_logger
from src.common.paths import get_legacy_data_dir, get_raw_root

logger = get_logger("storage.raw_store")


class RawStore:
    """
    L1 Bronze reusable immutable raw snapshot archive:
      <raw_root>/
        fotmob/
          leagues/league_<id>.json
          teams/team_<id>.json
          matches/match_<id>.json
        transfermarkt/
          injuries/club_<id>_<YYYYMMDD>.json & club_<id>_latest.json
    Automatically falls back on reads to legacy `data/raw/*.json` when un-migrated.
    """

    def __init__(self, raw_root: Optional[Path] = None, legacy_raw_dir: Optional[Path] = None):
        self.raw_root = Path(raw_root) if raw_root is not None else get_raw_root()
        self.legacy_raw_dir = Path(legacy_raw_dir) if legacy_raw_dir is not None else (get_legacy_data_dir() / "raw")
        self.fotmob_leagues_dir = self.raw_root / "fotmob" / "leagues"
        self.fotmob_standings_hist_dir = self.raw_root / "fotmob" / "standings_history"
        self.fotmob_teams_dir = self.raw_root / "fotmob" / "teams"
        self.fotmob_matches_dir = self.raw_root / "fotmob" / "matches"
        self.tm_injuries_dir = self.raw_root / "transfermarkt" / "injuries"
        for d in (
            self.fotmob_leagues_dir,
            self.fotmob_standings_hist_dir,
            self.fotmob_teams_dir,
            self.fotmob_matches_dir,
            self.tm_injuries_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def is_fresh(path: Optional[Path], ttl_seconds: int = 21600) -> bool:
        if path is None or not path.exists():
            return False
        return (time.time() - path.stat().st_mtime) < ttl_seconds

    def _resolve_read(self, primary: Path, legacy_name: str) -> Optional[Path]:
        if primary.exists():
            return primary
        # Support flat custom raw_root passed in tests (e.g., raw_dir/match_123.json)
        flat = self.raw_root / legacy_name
        if flat.exists():
            return flat
        legacy = self.legacy_raw_dir / legacy_name
        if legacy.exists():
            logger.debug("RawStore fallback hit in legacy archive: %s", legacy)
            return legacy
        return None

    # ---- FotMob Leagues ----
    def league_path(self, league_id: int) -> Path:
        return self.fotmob_leagues_dir / f"league_{int(league_id)}.json"

    def find_league_path(self, league_id: int) -> Optional[Path]:
        return self._resolve_read(self.league_path(league_id), f"league_{int(league_id)}.json")

    def save_league(self, league_id: int, data: Dict[str, Any]) -> Path:
        p = self.league_path(league_id)
        text = json.dumps(data, ensure_ascii=False, indent=2)
        p.write_text(text, encoding="utf-8")
        # Also keep a dated snapshot for historical standings time-series replay
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        hist = self.fotmob_standings_hist_dir / f"league_{int(league_id)}_{today}.json"
        if not hist.exists():
            hist.write_text(text, encoding="utf-8")
        return p

    def load_league(self, league_id: int, ttl_seconds: Optional[int] = None) -> Optional[Dict[str, Any]]:
        p = self.find_league_path(league_id)
        if p is None:
            return None
        if ttl_seconds is not None and not self.is_fresh(p, ttl_seconds):
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # ---- FotMob Teams ----
    def team_path(self, team_id: int) -> Path:
        return self.fotmob_teams_dir / f"team_{int(team_id)}.json"

    def find_team_path(self, team_id: int) -> Optional[Path]:
        return self._resolve_read(self.team_path(team_id), f"team_{int(team_id)}.json")

    def save_team(self, team_id: int, data: Dict[str, Any]) -> Path:
        p = self.team_path(team_id)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def load_team(self, team_id: int, ttl_seconds: Optional[int] = None) -> Optional[Dict[str, Any]]:
        p = self.find_team_path(team_id)
        if p is None:
            return None
        if ttl_seconds is not None and not self.is_fresh(p, ttl_seconds):
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # ---- FotMob Matches ----
    def match_path(self, match_id: int) -> Path:
        return self.fotmob_matches_dir / f"match_{int(match_id)}.json"

    def find_match_path(self, match_id: int) -> Optional[Path]:
        return self._resolve_read(self.match_path(match_id), f"match_{int(match_id)}.json")

    def save_match(self, match_id: int, data: Dict[str, Any]) -> Path:
        p = self.match_path(match_id)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def load_match(self, match_id: int) -> Optional[Dict[str, Any]]:
        p = self.find_match_path(match_id)
        if p is None:
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list_match_files(self) -> List[Path]:
        """List deduplicated archived match JSONs (categorized archive takes precedence over legacy)."""
        by_name: Dict[str, Path] = {}
        if self.legacy_raw_dir.exists():
            for p in sorted(self.legacy_raw_dir.glob("match_*.json")):
                by_name[p.name] = p
        for p in sorted(self.raw_root.glob("match_*.json")):
            by_name[p.name] = p
        for p in sorted(self.fotmob_matches_dir.glob("match_*.json")):
            by_name[p.name] = p
        return [by_name[k] for k in sorted(by_name.keys())]

    def list_league_files(self) -> List[Path]:
        by_name: Dict[str, Path] = {}
        if self.legacy_raw_dir.exists():
            for p in sorted(self.legacy_raw_dir.glob("league_*.json")):
                by_name[p.name] = p
        for p in sorted(self.raw_root.glob("league_*.json")):
            by_name[p.name] = p
        for p in sorted(self.fotmob_leagues_dir.glob("league_*.json")):
            by_name[p.name] = p
        return [by_name[k] for k in sorted(by_name.keys())]

    # ---- Transfermarkt Injuries ----
    def save_tm_injuries(self, club_id: int, rows: List[Dict[str, Any]]) -> Path:
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        payload = {
            "club_id": int(club_id),
            "captured_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "rows": rows,
        }
        dated = self.tm_injuries_dir / f"club_{int(club_id)}_{today}.json"
        latest = self.tm_injuries_dir / f"club_{int(club_id)}_latest.json"
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        dated.write_text(text, encoding="utf-8")
        latest.write_text(text, encoding="utf-8")
        return dated

    def load_latest_tm_injuries(self, club_id: int) -> Optional[List[Dict[str, Any]]]:
        latest = self.tm_injuries_dir / f"club_{int(club_id)}_latest.json"
        if not latest.exists():
            return None
        doc = json.loads(latest.read_text(encoding="utf-8"))
        return list(doc.get("rows") or [])

    def summary(self) -> Dict[str, Any]:
        return {
            "raw_root": str(self.raw_root),
            "fotmob_leagues": len(list(self.fotmob_leagues_dir.glob("*.json"))),
            "fotmob_teams": len(list(self.fotmob_teams_dir.glob("*.json"))),
            "fotmob_matches": len(self.list_match_files()),
            "transfermarkt_snapshots": len(list(self.tm_injuries_dir.glob("*.json"))),
        }
