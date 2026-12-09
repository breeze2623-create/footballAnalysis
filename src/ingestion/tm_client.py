from __future__ import annotations

from typing import Optional

import httpx

from src.common.logging_setup import get_logger
from src.ingestion.tm_parser import parse_tm_injuries_html, store_tm_injuries
from src.storage.raw_store import RawStore

logger = get_logger("ingestion.tm_client")


def fetch_tm_injuries_html(club_id: int, slug: str, timeout: float = 15.0) -> Optional[str]:
    url = f"https://www.transfermarkt.com/{slug}/verletztespieler/verein/{club_id}"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    try:
        resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
        if resp.status_code != 200:
            logger.warning("TM degraded skip (club_id=%s): HTTP %s", club_id, resp.status_code)
            return None
        return resp.text
    except Exception as e:
        logger.warning("TM network degraded skip (club_id=%s): %s", club_id, e)
        return None


def sync_tm_injuries(conn, club_id: int, slug: str, raw_store: Optional[RawStore] = None) -> int:
    html = fetch_tm_injuries_html(club_id, slug)
    if not html:
        return 0
    rows = parse_tm_injuries_html(html, club_id)
    if raw_store is not None and rows:
        raw_store.save_tm_injuries(club_id, rows)
    count = store_tm_injuries(conn, rows)
    logger.info("Synced Transfermarkt injuries: club_id=%s, count=%d", club_id, count)
    return count
