from datetime import datetime, timezone
import re
import httpx
from bs4 import BeautifulSoup
from src.db import upsert_row

MUSCLE_KEYWORDS = ("muscle", "hamstring", "calf", "thigh", "groin", "adductor", "strain", "tear", "flexor")

def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())

def sync_tm_injuries(conn, club_id: int, slug: str) -> int:
    url = f"https://www.transfermarkt.com/{slug}/sperrenundverletzungen/verein/{club_id}"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"}
    try:
        resp = httpx.get(url, headers=headers, timeout=15.0, follow_redirects=True)
        if resp.status_code != 200:
            print(f"[TM 降级跳过] HTTP {resp.status_code}")
            return 0
    except Exception as e:
        print(f"[TM 网络降级跳过] {e}")
        return 0

    soup = BeautifulSoup(resp.text, "html.parser")
    tbl = soup.select_one("table.items")
    rows = tbl.select("tbody > tr") if tbl else []
    count = 0
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    section = "injuries"
    for tr in rows:
        direct_tds = tr.find_all("td", recursive=False)
        if len(direct_tds) == 1:
            section = direct_tds[0].get_text(strip=True).lower()
            continue
        if "suspension" in section:
            continue
        name_el = tr.select_one("td.hauptlink a")
        if not name_el or len(direct_tds) < 3:
            continue
        pname = name_el.get_text(strip=True)
        injury_txt = direct_tds[2].get_text(strip=True)
        is_muscle = any(k in injury_txt.lower() for k in MUSCLE_KEYWORDS)
        upsert_row(conn, "fact_injuries_meta", {
            "player_name_norm": normalize_name(pname),
            "club_id": club_id,
            "muscle_injury_flag": 1 if is_muscle else 0,
            "impact_injury_flag": 0 if is_muscle else 1,
            "current_injury": injury_txt,
            "updated_utc": now_utc,
        })
        count += 1
    return count
