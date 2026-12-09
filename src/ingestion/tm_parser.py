from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from bs4 import BeautifulSoup

from src.common.math_utils import normalize_name
from src.storage.repositories import StorageFacade

MUSCLE_KEYWORDS = ("muscle", "hamstring", "calf", "thigh", "groin", "adductor", "strain", "tear", "flexor")


def parse_tm_injuries_html(html: str, club_id: int) -> List[Dict[str, Any]]:
    """Pure offline Transfermarkt injury HTML table parser (zero httpx dependency)."""
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("table.items > tbody > tr")
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    parsed: List[Dict[str, Any]] = []
    for tr in rows:
        name_el = tr.select_one("td.hauptlink a")
        tds = tr.select("td")
        if not name_el or len(tds) < 4:
            continue
        pname = name_el.get_text(strip=True)
        injury_txt = tds[-2].get_text(strip=True) if len(tds) >= 5 else tds[-1].get_text(strip=True)
        is_muscle = any(k in injury_txt.lower() for k in MUSCLE_KEYWORDS)
        parsed.append({
            "player_name_norm": normalize_name(pname),
            "club_id": int(club_id),
            "muscle_injury_flag": 1 if is_muscle else 0,
            "impact_injury_flag": 0 if is_muscle else 1,
            "current_injury": injury_txt,
            "updated_utc": now_utc,
        })
    return parsed


def store_tm_injuries(conn, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    return StorageFacade(conn).injuries.upsert_injuries(rows)
