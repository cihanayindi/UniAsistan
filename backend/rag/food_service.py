"""
Food menu service — fetches ADÜ weekly menu from the university website.

Intentionally simple: TTL-cached HTTP fetch, no custom exceptions.
Called by the RAG service to bypass FAISS/LLM for food-related queries.
"""

import logging
import re
import time
from datetime import date, timedelta

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_URL = "https://www.adu.edu.tr/tr/yemek-listesi"

_CACHE_TTL = 6 * 3600  # 6 hours
_cache_data: list[dict] = []
_cache_fetched_at: float = 0.0

_TR_MAP = str.maketrans("ığüşöç", "igusoc")

_DAY_WEEKDAYS = {
    "pazartesi": 0,
    "sali": 1,
    "carsamba": 2,
    "persembe": 3,
    "cuma": 4,
    "cumartesi": 5,
    "pazar": 6,
}

_MONTH_MAP = {
    "ocak": 1, "subat": 2, "mart": 3, "nisan": 4, "mayis": 5, "haziran": 6,
    "temmuz": 7, "agustos": 8, "eylul": 9, "ekim": 10, "kasim": 11, "aralik": 12,
}

_months = "|".join(_MONTH_MAP)
# Matches "28 nisan" or "nisan 28" (with optional suffix like "da", "de", "ta", "te")
_DATE_PATTERN = re.compile(
    rf"(\d{{1,2}})\s*({_months})\w*|({_months})\w*\s*(\d{{1,2}})"
)


def _normalize(text: str) -> str:
    return text.lower().translate(_TR_MAP).strip()


def _parse_date(raw: str) -> tuple[str, str]:
    """'20.04.2026 Pazartesi' → ('2026-04-20', 'Pazartesi')"""
    parts = raw.strip().split()
    d, m, y = parts[0].split(".")
    day_name = parts[1] if len(parts) > 1 else ""
    return f"{y}-{m}-{d}", day_name


def _clean_items(raw_items: list[str]) -> list[str]:
    result = []
    for item in raw_items:
        if item.startswith("NOT:"):
            continue
        item = item.replace("&", " ve ").replace("/", " ve ").strip()
        if item:
            result.append(item)
    return result


def get_menu() -> list[dict]:
    """
    Fetch weekly menu from ADÜ website (TTL-cached for 6 hours).
    Returns list of dicts: [{"date": "YYYY-MM-DD", "day_name": str, "items": [str, ...]}]
    Returns stale cache (or []) on network/parse error.
    """
    global _cache_data, _cache_fetched_at
    if _cache_data and (time.time() - _cache_fetched_at) < _CACHE_TTL:
        return _cache_data

    try:
        res = requests.get(_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        soup = BeautifulSoup(res.text, "html.parser")

        days: list[dict] = []
        current: dict | None = None

        for el in soup.find_all(True):
            classes = el.get("class", [])
            if "badge" in classes:
                if current:
                    days.append(current)
                current = {"_raw_date": el.text.strip(), "_raw_items": []}
            elif "col-lg-6" in classes and current:
                text = el.text.strip()
                if text:
                    current["_raw_items"].append(text)

        if current:
            days.append(current)

        menu = []
        for day in days:
            if not day["_raw_items"]:
                continue
            iso_date, day_name = _parse_date(day["_raw_date"])
            items = _clean_items(day["_raw_items"])
            if items:
                menu.append({"date": iso_date, "day_name": day_name, "items": items})

        _cache_data = menu
        _cache_fetched_at = time.time()
        return menu

    except Exception as exc:
        logger.warning("Food service: menu fetch failed: %s", exc)
        return _cache_data  # stale data > empty list


def get_menu_for_date(iso_date: str) -> dict | None:
    """Return menu entry for the given ISO date, or None if not found."""
    for entry in get_menu():
        if entry["date"] == iso_date:
            return entry
    return None


def resolve_date(normalized_question: str) -> str | None:
    """
    Extract a target date from a normalized (lowercased, TR-mapped) question string.
    Handles: bugün, dün, yarın, Turkish day names, and "28 nisan" style explicit dates.
    Returns ISO date string or None if no date reference is found.
    """
    today = date.today()

    if "bugun" in normalized_question:
        return today.isoformat()

    if "yarin" in normalized_question:
        return (today + timedelta(days=1)).isoformat()

    if "dun" in normalized_question:
        return (today - timedelta(days=1)).isoformat()

    # "28 nisan" / "28 nisanda" / "nisan 28" style
    m = _DATE_PATTERN.search(normalized_question)
    if m:
        if m.group(1):  # "28 nisan..." form
            day, month_name = int(m.group(1)), m.group(2)
        else:           # "nisan... 28" form
            month_name, day = m.group(3), int(m.group(4))
        month_num = _MONTH_MAP[month_name]
        try:
            return date(today.year, month_num, day).isoformat()
        except ValueError:
            pass

    for day_name, weekday in _DAY_WEEKDAYS.items():
        if day_name in normalized_question:
            days_ahead = (weekday - today.weekday()) % 7
            return (today + timedelta(days=days_ahead)).isoformat()

    return None
