import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends

from app.dependencies import get_current_user
from app.models.user import User

router = APIRouter()

_RAG_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "rag" / "data"
_GENEL_RAPOR = _RAG_DATA_DIR / "genel_rapor.json"

# Tüm belgeler startup'ta bir kez yüklenir, her istekte disk okuma olmaz
_ALL_DOCS: list[dict] = []


def _ensure_loaded() -> list[dict]:
    global _ALL_DOCS
    if _ALL_DOCS:
        return _ALL_DOCS
    docs = []
    for meta_path in _RAG_DATA_DIR.rglob("metadata.json"):
        try:
            with open(meta_path, encoding="utf-8") as f:
                items = json.load(f)
        except Exception:
            continue
        for item in items:
            docs.append({
                "unit_type": item.get("unit_type", ""),
                "unit_name": item.get("unit_name", ""),
                "link_text": item.get("link_text", ""),
                "source_url": item.get("source_url", ""),
                "file_type": item.get("file_type", ""),
            })
    docs.sort(key=lambda d: (d["unit_type"], d["unit_name"], d["link_text"]))
    _ALL_DOCS = docs
    return _ALL_DOCS


def _load_catalog() -> dict:
    with open(_GENEL_RAPOR, encoding="utf-8") as f:
        rapor = json.load(f)
    result: dict[str, list[str]] = {}
    for unit_type, info in rapor.get("detaylar", {}).items():
        result[unit_type] = list(info.get("birimler", {}).keys())
    return result


@router.get("/catalog")
def get_catalog(_: User = Depends(get_current_user)):
    return _load_catalog()


@router.get("")
def list_sources(
    unit_type: Optional[str] = None,
    unit_name: Optional[str] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 20,
    _: User = Depends(get_current_user),
):
    docs = _ensure_loaded()

    # Filtrele
    search_lower = search.lower().strip() if search else None
    filtered = [
        d for d in docs
        if (not unit_type or d["unit_type"] == unit_type)
        and (not unit_name or d["unit_name"] == unit_name)
        and (not search_lower or search_lower in d["link_text"].lower())
    ]

    total = len(filtered)
    page_items = filtered[skip : skip + limit]
    return {"total": total, "items": page_items}
