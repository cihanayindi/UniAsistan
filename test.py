import requests
from bs4 import BeautifulSoup
import json
from datetime import datetime, UTC
import unicodedata

URL = "https://www.adu.edu.tr/tr/yemek-listesi"

# -----------------------
# TEXT CLEANING
# -----------------------

def clean_text(text: str) -> str:
    return (
        text.replace("&", " ve ")
            .replace("/", " ve ")
            .strip()
    )

def clean_menu(menu_list):
    cleaned = []
    for item in menu_list:
        if item.startswith("NOT:"):
            continue
        cleaned.append(clean_text(item))
    return cleaned


# -----------------------
# DATE PARSE
# -----------------------

def parse_date(tr_date):
    # "20.04.2026 Pazartesi"
    parts = tr_date.split()
    
    date_part = parts[0]
    day_name = parts[1] if len(parts) > 1 else None

    day, month, year = date_part.split(".")

    return {
        "iso": f"{year}-{month}-{day}",
        "day_name": day_name
    }


# -----------------------
# RAG DOC FORMAT
# -----------------------

def to_rag_doc(day):
    parsed = parse_date(day["date"])
    date_iso = parsed["iso"]
    day_name = parsed["day_name"]

    menu = clean_menu(day["menu"])

    text = f"{date_iso} tarihinde yemekhanede çıkan yemekler: {', '.join(menu)}"

    return {
        "id": f"yemek_{date_iso}",
        "text": text,
        "metadata": {
            "date": date_iso,
            "day_name": day_name,
            "type": "yemek_listesi",
            "source": URL,
            "last_updated": datetime.now(UTC).isoformat()
        }
    }


# -----------------------
# SCRAPER
# -----------------------

def fetch_menu():
    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    res = requests.get(URL, headers=headers)
    soup = BeautifulSoup(res.text, "html.parser")

    days = []
    current_day = None

    # GLOBAL PARSE (en stabil yöntem)
    for el in soup.find_all(True):
        classes = el.get("class", [])

        # Gün başlat
        if "badge" in classes:
            if current_day:
                days.append(current_day)

            current_day = {
                "date": el.text.strip(),
                "menu": []
            }

        # Menü item
        elif "col-lg-6" in classes and current_day:
            text = el.text.strip()
            if text:
                current_day["menu"].append(text)

    if current_day:
        days.append(current_day)

    # RAG docs oluştur
    docs = [to_rag_doc(d) for d in days if d["menu"]]

    return docs


# -----------------------
# MAIN
# -----------------------

if __name__ == "__main__":
    docs = fetch_menu()

    with open("yemek_rag.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    print(f"{len(docs)} adet RAG document üretildi.")