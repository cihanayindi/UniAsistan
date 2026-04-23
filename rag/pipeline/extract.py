"""
extract.py
data/ altındaki tüm klasörleri gezer, belgeleri okuyup
tek bir JSONL (university_raw.jsonl) dosyasında birleştirir.

Desteklenen kaynak tipleri:
  1. metadata.json tabanlı birim klasörleri  (mevcut yapı)
  2. Düz PDF klasörleri, metadata.json yok   (GorevTanimlari, Karar dizinleri)
  3. Hazır JSON kayıtları                    (HazirJsonlar)
"""

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import fitz  # PyMuPDF
import pdfplumber
from docx import Document

# ── Ayarlar ──────────────────────────────────────────────────────────────────

_RAG_ROOT     = Path(__file__).resolve().parent.parent
BASE_DATA_DIR = _RAG_ROOT / "data"
OUTPUT_FILE   = _RAG_ROOT / "output" / "chunks" / "university_raw.jsonl"

UNIVERSITY = "Adnan Menderes Üniversitesi"

# Yapısal PDF klasörleri — metadata.json içermez, filename'dan metadata türetilir
_GOREV_TANIMLARI_DIR       = BASE_DATA_DIR / "GorevTanimlari"
_SENATO_KARARLARI_DIR      = BASE_DATA_DIR / "SenatoKararlari"
_YONETIM_KURULU_DIR        = BASE_DATA_DIR / "YonetimKuruluKararlari"

# Hazır JSON kayıtları — zaten parse edilmiş, doğrudan raw JSONL'ye eklenir
_HAZIR_JSONLAR_DIR         = BASE_DATA_DIR / "HazirJsonlar"

# GorevTanimlari: filename stem → Türkçe etiket
_GOREV_LABELS: dict[str, str] = {
    "01_REKTOR":           "Rektör",
    "02_REKTOR_YARDIMCISI": "Rektör Yardımcısı",
    "03_SENATO":           "Senato",
    "04_YONETIM_KURULU":   "Yönetim Kurulu",
    "05_REKTOR_DANISMANI": "Rektör Danışmanı",
}


# ── Yardımcı: metin işleme ────────────────────────────────────────────────────

def extract_url_context(url: str) -> str:
    try:
        path = urlparse(url).path
        slug = path.rstrip("/").split("/")[-1]
        slug = re.sub(r"-\d+$", "", slug)
        return slug.replace("-", " ")
    except Exception:
        return ""

def is_text_broken(text: str) -> bool:
    if not text or len(text) < 50:
        return True
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return True
    vowels = [c for c in letters if c.lower() in "aeıioöuü"]
    return (len(vowels) / len(letters)) < 0.20

def extract_pdf_fitz(path: Path) -> str:
    try:
        doc = fitz.open(str(path))
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n\n".join(pages)
    except Exception:
        return ""

def extract_pdf_pdfplumber(path: Path) -> str:
    try:
        with pdfplumber.open(str(path)) as pdf:
            return "\n\n".join(p.extract_text() or "" for p in pdf.pages)
    except Exception:
        return ""

def extract_pdf(path: Path) -> tuple[str, str]:
    text = extract_pdf_fitz(path)
    if is_text_broken(text):
        fallback = extract_pdf_pdfplumber(path)
        if fallback and not is_text_broken(fallback):
            return fallback, "pdfplumber"
        return fallback or text, "pdfplumber(bozuk)"
    return text, "fitz"

def extract_docx(path: Path) -> str:
    try:
        doc = Document(str(path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception:
        return ""

def clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(\d+) */ *(\d+)", "", text)
    return text.strip()


# ── Yardımcı: kayıt yaz ──────────────────────────────────────────────────────

def _write_record(out, text: str, metadata: dict) -> None:
    out.write(json.dumps({"text": text, "metadata": metadata}, ensure_ascii=False) + "\n")


# ── Kaynak 1: metadata.json tabanlı birimler (mevcut) ────────────────────────

def _process_metadata_units(out, seen_dedup: set, stats: dict) -> None:
    metadata_files = list(BASE_DATA_DIR.rglob("metadata.json"))
    print(f"Toplam {len(metadata_files)} birimde metadata.json bulundu.")

    for meta_file in metadata_files:
        unit_dir  = meta_file.parent
        files_dir = unit_dir / "files"
        unit_name = unit_dir.name
        print(f"  -> {unit_name}")

        try:
            with open(meta_file, encoding="utf-8") as f:
                metadata_list = json.load(f)
        except Exception as e:
            print(f"  [HATA] {meta_file}: {e}")
            continue

        for meta in metadata_list:
            sha   = meta.get("sha256", "")
            fname = meta.get("file_name", "")
            key   = sha if sha else fname
            if key in seen_dedup:
                continue
            seen_dedup.add(key)

            file_type = meta.get("file_type", "").lower()
            file_path = files_dir / fname
            if not file_path.exists():
                stats["bulunamadi"] += 1
                continue

            if file_type == "pdf":
                raw, metod = extract_pdf(file_path)
                stats["fitz" if "fitz" in metod else "pdfplumber"] += 1
            elif file_type in ("docx", "doc"):
                raw = extract_docx(file_path)
            else:
                continue

            text = clean_text(raw)
            if not text or len(text) < 50:
                stats["bos"] += 1
                continue

            url_ctx = extract_url_context(meta.get("parent_page_url", ""))
            doc_ctx = " - ".join(p for p in [meta.get("unit_name", ""), url_ctx, meta.get("link_text", "")] if p)

            _write_record(out, text, {
                "university":       meta.get("university", ""),
                "unit_type":        meta.get("unit_type", ""),
                "unit_name":        meta.get("unit_name", ""),
                "document_context": doc_ctx,
                "link_text":        meta.get("link_text", ""),
                "file_name":        fname,
                "file_type":        file_type,
                "source_url":       meta.get("source_url", ""),
                "parent_page_url":  meta.get("parent_page_url", ""),
                "sha256":           sha,
            })
            stats["basarili"] += 1


# ── Kaynak 2: Düz PDF klasörleri ─────────────────────────────────────────────

def _label_gorev(stem: str) -> str:
    return _GOREV_LABELS.get(stem, stem.replace("_", " ").title())

def _label_karar(stem: str, birim: str) -> str:
    m = re.match(r"^(\d{4})-(\d+)$", stem)
    if m:
        return f"{birim} Kararı {m.group(1)}/{m.group(2)}"
    return stem

def _write_flat_pdf_dir(
    out,
    dir_path: Path,
    unit_type: str,
    unit_name: str,
    label_fn,          # (stem: str) -> str
    stats: dict,
    seen_dedup: set,
) -> None:
    if not dir_path.exists():
        print(f"  [ATLA] Klasör bulunamadı: {dir_path}")
        return

    pdfs = sorted(dir_path.glob("*.pdf"))
    print(f"  -> {dir_path.name}: {len(pdfs)} PDF")

    for pdf_path in pdfs:
        key = pdf_path.name
        if key in seen_dedup:
            continue
        seen_dedup.add(key)

        raw, metod = extract_pdf(pdf_path)
        stats["fitz" if "fitz" in metod else "pdfplumber"] += 1

        text = clean_text(raw)
        if not text or len(text) < 50:
            stats["bos"] += 1
            continue

        label   = label_fn(pdf_path.stem)
        doc_ctx = f"{unit_name} - {label}"

        _write_record(out, text, {
            "university":       UNIVERSITY,
            "unit_type":        unit_type,
            "unit_name":        unit_name,
            "document_context": doc_ctx,
            "link_text":        label,
            "file_name":        pdf_path.name,
            "file_type":        "pdf",
            "source_url":       "",
            "parent_page_url":  "",
            "sha256":           "",
        })
        stats["basarili"] += 1


# ── Kaynak 3: Hazır JSON kayıtları ───────────────────────────────────────────

_HAZIR_JSON_CONFIG = {
    "organizasyon_semasi.json": {
        "unit_type_field": "category",
        "unit_name_fn":    lambda m: m.get("unit") or m.get("role") or m.get("parent_group") or "Genel",
        "link_text":       "Organizasyon Şeması",
        "url_field":       "url",
    },
    "senato_data.json": {
        "unit_type_field": None,
        "unit_name_fn":    lambda _: "Senato",
        "link_text":       "Senato Üyeleri",
        "url_field":       "source",
    },
    "yonetim_kurulu_data.json": {
        "unit_type_field": None,
        "unit_name_fn":    lambda _: "Yönetim Kurulu",
        "link_text":       "Yönetim Kurulu Üyeleri",
        "url_field":       "source",
    },
}

def _write_hazir_jsonlar(out, seen_dedup: set) -> int:
    if not _HAZIR_JSONLAR_DIR.exists():
        print(f"  [ATLA] Klasör bulunamadı: {_HAZIR_JSONLAR_DIR}")
        return 0

    total = 0
    for fname, cfg in _HAZIR_JSON_CONFIG.items():
        fpath = _HAZIR_JSONLAR_DIR / fname
        if not fpath.exists():
            print(f"  [ATLA] {fname} bulunamadı")
            continue

        with open(fpath, encoding="utf-8") as f:
            records = json.load(f)

        count = 0
        for record in records:
            page_content = record.get("page_content", "").strip()
            if not page_content or len(page_content) < 10:
                continue

            key = f"hazir::{fname}::{page_content[:60]}"
            if key in seen_dedup:
                continue
            seen_dedup.add(key)

            meta     = record.get("metadata", {})
            unit_nm  = cfg["unit_name_fn"](meta)
            unit_tp  = meta.get(cfg["unit_type_field"], "yapisal") if cfg["unit_type_field"] else "yapisal"
            src_url  = meta.get(cfg["url_field"], "")
            link_txt = cfg["link_text"]
            doc_ctx  = f"{unit_nm} - {link_txt}"

            _write_record(out, page_content, {
                "university":       UNIVERSITY,
                "unit_type":        unit_tp,
                "unit_name":        unit_nm,
                "document_context": doc_ctx,
                "link_text":        link_txt,
                "file_name":        fname,
                "file_type":        "json",
                "source_url":       src_url,
                "parent_page_url":  "",
                "sha256":           "",
            })
            count += 1

        print(f"  -> {fname}: {count} kayıt")
        total += count

    return total


# ── Ana Fonksiyon ─────────────────────────────────────────────────────────────

def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    stats     = {"basarili": 0, "bos": 0, "bulunamadi": 0, "fitz": 0, "pdfplumber": 0}
    seen_dedup: set = set()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:

        # 1. metadata.json tabanlı birimler
        print("\n── Kaynak 1: metadata.json birimleri ──")
        _process_metadata_units(out, seen_dedup, stats)

        # 2. Görev Tanımları (düz PDF klasörü)
        print("\n── Kaynak 2: Yapısal PDF klasörleri ──")
        _write_flat_pdf_dir(
            out, _GOREV_TANIMLARI_DIR,
            unit_type="gorev_tanimi", unit_name="Rektörlük Görev Tanımları",
            label_fn=_label_gorev,
            stats=stats, seen_dedup=seen_dedup,
        )
        _write_flat_pdf_dir(
            out, _SENATO_KARARLARI_DIR,
            unit_type="karar", unit_name="Senato",
            label_fn=lambda stem: _label_karar(stem, "Senato"),
            stats=stats, seen_dedup=seen_dedup,
        )
        _write_flat_pdf_dir(
            out, _YONETIM_KURULU_DIR,
            unit_type="karar", unit_name="Yönetim Kurulu",
            label_fn=lambda stem: _label_karar(stem, "Yönetim Kurulu"),
            stats=stats, seen_dedup=seen_dedup,
        )

        # 3. Hazır JSON kayıtları
        print("\n── Kaynak 3: Hazır JSON kayıtları ──")
        json_count = _write_hazir_jsonlar(out, seen_dedup)
        stats["basarili"] += json_count

    print("\n── ÇIKARIM SONUCU ──")
    print(f"  Başarılı           : {stats['basarili']}")
    print(f"  Boş/Kısa           : {stats['bos']}")
    print(f"  Bulunamayan        : {stats['bulunamadi']}")
    print(f"  PyMuPDF            : {stats['fitz']}")
    print(f"  Pdfplumber         : {stats['pdfplumber']}")
    print(f"  Çıktı              : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
