"""
Curated unit list for the faculty/unit filter dropdown.
Unit names must exactly match the unit_name field in FAISS metadata.
"""

from fastapi import APIRouter

router = APIRouter()

# Grouped unit list — names match FAISS metadata unit_name exactly
_UNITS: list[dict] = [
    {
        "type": "Fakülte",
        "units": [
            "Diş Hekimliği Fakültesi",
            "Eğitim Fakültesi",
            "Fen Fakültesi",
            "Hemşirelik Fakültesi",
            "İlahiyat Fakültesi",
            "İletişim Fakültesi",
            "İnsan ve Toplum Bilimleri Fakültesi",
            "Mühendislik Fakültesi",
            "Nazilli İktisadi ve İdari Bilimler Fakültesi",
            "Sağlık Bilimleri Fakültesi",
            "Siyasal Bilgiler Fakültesi",
            "Söke İşletme Fakültesi",
            "Spor Bilimleri Fakültesi",
            "Tıp Fakültesi",
            "Turizm Fakültesi",
            "Veteriner Fakültesi",
            "Ziraat Fakültesi",
        ],
    },
    {
        "type": "Enstitü",
        "units": [
            "Fen Bilimleri Enstitüsü",
            "Sağlık Bilimleri Enstitüsü",
            "Sosyal Bilimler Enstitüsü",
        ],
    },
    {
        "type": "Meslek Yüksekokulu",
        "units": [
            "Atça Meslek Yüksekokulu",
            "Aydın Meslek Yüksekokulu",
            "Aydın Sağlık Hizmetleri Meslek Yüksekokulu",
            "Bozdoğan Meslek Yüksekokulu",
            "Buharkent Meslek Yüksekokulu",
            "Çine Meslek Yüksekokulu",
            "Didim Meslek Yüksekokulu",
            "Germencik Yamantürk Meslek Yüksekokulu",
            "Karacasu Memnune İnci Meslek Yüksekokulu",
            "Koçarlı Meslek Yüksekokulu",
            "Köşk Meslek Yüksekokulu",
            "Kuşadası Davutlar Meslek Yüksekokulu",
            "Kuyucak Meslek Yüksekokulu",
            "Nazilli Meslek Yüksekokulu",
            "Nazilli Sağlık Hizmetleri Meslek Yüksekokulu",
            "Söke Meslek Yüksekokulu",
            "Söke Sağlık Hizmetleri Meslek Yüksekokulu",
            "Sultanhisar Meslek Yüksekokulu",
            "Yenipazar Meslek Yüksekokulu",
        ],
    },
    {
        "type": "Yüksekokul",
        "units": [
            "Yabancı Diller Yüksekokulu",
        ],
    },
    {
        "type": "Konservatuvar",
        "units": [
            "Devlet Konservatuarı",
        ],
    },
]


@router.get("", response_model=list[dict])
def list_units():
    """Return grouped unit list for the filter dropdown."""
    return _UNITS
