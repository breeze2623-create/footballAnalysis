from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

from src.common.logging_setup import get_logger
from src.storage.raw_store import RawStore

logger = get_logger("ingestion.fotmob_client")


class FotMobFetcher:
    """
    Playwright single-session network interception + __NEXT_DATA__ dual-channel FotMob client.
    Lazy-imports Playwright inside `__enter__` so offline parsers & tests need zero browser runtime.
    Archives all responses into categorized `database/raw/fotmob/{leagues,teams,matches}/`.
    """

    def __init__(
        self,
        headless: bool = True,
        raw_dir: Optional[Path] = None,
        raw_store: Optional[RawStore] = None,
    ):
        self.headless = headless
        self.raw_store = raw_store if raw_store is not None else RawStore(raw_root=raw_dir)
        self.raw_dir = self.raw_store.raw_root
        self._pw = None
        self._browser = None
        self._context = None

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        self._context = self._browser.new_context(
            locale="en-US",
            viewport={"width": 1366, "height": 900},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        logger.info("Opened Playwright FotMob session (headless=%s)", self.headless)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()
        logger.info("Closed Playwright FotMob session")

    def _polite_sleep(self) -> None:
        time.sleep(random.uniform(1.1, 2.2))

    def _fetch_page_json(self, url: str, api_keywords: List[str], next_data_fn=None) -> Optional[Dict[str, Any]]:
        captured: Dict[str, Any] = {}
        page = self._context.new_page()

        def on_resp(r):
            if r.status == 200 and any(kw in r.url for kw in api_keywords):
                try:
                    j = r.json()
                    if isinstance(j, dict) and len(j) > 2:
                        captured["api"] = j
                except Exception:
                    pass

        page.on("response", on_resp)
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=35000)
            deadline = time.time() + 14.0
            while "api" not in captured and time.time() < deadline:
                page.wait_for_timeout(300)
            if "api" not in captured:
                nd = page.evaluate("() => window.__NEXT_DATA__?.props?.pageProps || null")
                if nd:
                    captured["api"] = next_data_fn(nd) if next_data_fn else nd
        except Exception as e:
            logger.warning("FotMob fetch error (%s): %s", url, e)
        finally:
            page.close()
        self._polite_sleep()
        return captured.get("api")

    def fetch_team_overview(self, team_id: int, slug: str = "team") -> Dict[str, Any]:
        url = f"https://www.fotmob.com/teams/{team_id}/fixtures/{slug}"
        raw = self._fetch_page_json(
            url,
            api_keywords=["/api/teams", "/api/data/teams"],
            next_data_fn=lambda nd: nd.get("fallback", {}).get(f"team-{team_id}") or nd,
        )
        if not raw:
            raise RuntimeError(f"熔断触发：无法获取球队 {team_id} 赛程数据。")
        self.raw_store.save_team(team_id, raw)
        return raw

    def fetch_league_table(self, league_id: int, slug: str) -> Optional[Dict[str, Any]]:
        url = f"https://www.fotmob.com/leagues/{league_id}/table/{slug}"
        raw = self._fetch_page_json(
            url,
            api_keywords=["/api/leagues", "/api/data/leagues", "/api/tltable"],
            next_data_fn=lambda nd: nd.get("fallback", {}).get(f"league-{league_id}") or nd,
        )
        if raw:
            self.raw_store.save_league(league_id, raw)
        return raw

    def fetch_match_details(self, match_id: int, page_url: Optional[str] = None, force: bool = False) -> Optional[Dict[str, Any]]:
        if not force:
            cached = self.raw_store.load_match(match_id)
            if cached is not None:
                return cached

        url = f"https://www.fotmob.com{page_url}" if page_url and page_url.startswith("/") else f"https://www.fotmob.com/matches/{match_id}"
        data = self._fetch_page_json(
            url,
            api_keywords=["matchDetails"],
            next_data_fn=lambda nd: nd if nd.get("general") else None,
        )
        if not data or not data.get("general") or not data.get("header"):
            logger.warning("Circuit breaker skipped match_id=%s (incomplete JSON)", match_id)
            return None
        self.raw_store.save_match(match_id, data)
        return data
