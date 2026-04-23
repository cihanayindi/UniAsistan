"""
chunk.py
Raw JSONL'yi okur, belge tipine göre akıllı chunk'lar.
Çıktı: output/chunks/muhendislik_fakultesi_chunks.jsonl
"""

import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Ayarlar ───────────────────────────────────────────────────────────────────

_RAG_ROOT   = Path(__file__).resolve().parent.parent
INPUT_FILE  = _RAG_ROOT / "output" / "chunks" / "university_raw.jsonl"
OUTPUT_FILE = _RAG_ROOT / "output" / "chunks" / "university_chunks.jsonl"

# Yönetmelik tespiti için eşik
MADDE_THRESHOLD = 3

# Chunk boyutları
YONETMELIK_CHUNK_SIZE  = 1000   # madde başına genellikle uzun text
YONETMELIK_MAX_SIZE    = 1500   # çok uzun maddeyi tekrar böl
DUZMETIN_CHUNK_SIZE    = 800
DUZMETIN_OVERLAP       = 100


# ── Belge tipi tespiti ────────────────────────────────────────────────────────

YONETMELIK_LINK_KEYWORDS = [
    "yönetmelik", "yönerge", "tüzük", "mevzuat", "karar",
    "yönetim kurulu", "senato", "esaslar", "esası"
]

def detect_doc_type(text: str, link_text: str) -> str:
    """
    Önce link_text'e bak, sonra içeriğe.
    Dönüş: 'yonetmelik' | 'duz_metin'
    """
    lt = link_text.lower()
    if any(k in lt for k in YONETMELIK_LINK_KEYWORDS):
        return "yonetmelik"

    madde_count = len(re.findall(r"\bMADDE\s+\d+", text, re.IGNORECASE))
    bolum_count = len(re.findall(
        r"BİRİNCİ BÖLÜM|İKİNCİ BÖLÜM|ÜÇÜNCÜ BÖLÜM|DÖRDÜNCÜ BÖLÜM|"
        r"BEŞİNCİ BÖLÜM|ALTINCI BÖLÜM|BÖLÜM\s+\d+",
        text, re.IGNORECASE
    ))

    if madde_count >= MADDE_THRESHOLD or bolum_count >= 2:
        return "yonetmelik"

    return "duz_metin"


# ── Chunking fonksiyonları ────────────────────────────────────────────────────

def chunk_yonetmelik(text: str) -> list[str]:
    """
    Madde sınırlarında böl.
    Çok uzun maddeler recursive splitter ile tekrar bölünür.
    """
    # MADDE 1 — veya Madde 1- veya MADDE 1. gibi pattern'lerde split
    parts = re.split(
        r"(?=\bMADDE\s+\d+[\s\.\-—–])",
        text,
        flags=re.IGNORECASE
    )

    chunks = []
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=YONETMELIK_CHUNK_SIZE,
        chunk_overlap=50,
        separators=["\n\n", "\n", " "]
    )

    for part in parts:
        part = part.strip()
        if not part or len(part) < 30:
            continue

        if len(part) > YONETMELIK_MAX_SIZE:
            # Çok uzun maddeyi tekrar böl
            sub_chunks = fallback_splitter.split_text(part)
            chunks.extend(sub_chunks)
        else:
            chunks.append(part)

    # Hiç madde bulunamadıysa fallback
    if not chunks:
        chunks = fallback_splitter.split_text(text)

    return chunks


def chunk_duz_metin(text: str) -> list[str]:
    """
    Fixed-size recursive chunking.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DUZMETIN_CHUNK_SIZE,
        chunk_overlap=DUZMETIN_OVERLAP,
        separators=["\n\n", "\n", ". ", " "]
    )
    return splitter.split_text(text)


# ── Prefix oluştur (embedding kalitesi için) ──────────────────────────────────

def build_chunk_text(chunk_text: str, meta: dict) -> str:
    """
    Embedding'e giren metne kaynak prefix'i ekle.
    Bu sayede 'dekan görev tanımı' gibi sorgular daha iyi eşleşir.
    """
    prefix = f"Kaynak: {meta['document_context']}\n\n"
    return prefix + chunk_text


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────

def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"Okundu: {len(records)} belge")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "toplam_chunk": 0,
        "yonetmelik_belge": 0,
        "duz_metin_belge": 0,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for record in records:
            text     = record["text"]
            meta     = record["metadata"]
            link_text = meta.get("link_text", "")

            # Belge tipini tespit et
            doc_type = detect_doc_type(text, link_text)

            # Chunk'la
            if doc_type == "yonetmelik":
                chunks = chunk_yonetmelik(text)
                stats["yonetmelik_belge"] += 1
            else:
                chunks = chunk_duz_metin(text)
                stats["duz_metin_belge"] += 1

            # Her chunk'ı kaydet
            for i, chunk in enumerate(chunks):
                chunk_record = {
                    # Embedding'e girecek text (prefix'li)
                    "text": build_chunk_text(chunk, meta),

                    # Kullanıcıya gösterilecek ham text
                    "text_display": chunk,

                    "metadata": {
                        **meta,
                        "doc_type":     doc_type,
                        "chunk_index":  i,
                        "total_chunks": len(chunks),
                    }
                }
                out.write(json.dumps(chunk_record, ensure_ascii=False) + "\n")
                stats["toplam_chunk"] += 1

    print("\n── Sonuç ──")
    print(f"  Yönetmelik belgesi : {stats['yonetmelik_belge']}")
    print(f"  Düz metin belgesi  : {stats['duz_metin_belge']}")
    print(f"  Toplam chunk       : {stats['toplam_chunk']}")
    print(f"  Çıktı              : {OUTPUT_FILE}")

    # Örnek chunk göster
    print("\n── Örnek chunk (ilk kayıt) ──")
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        ornek = json.loads(f.readline())
    print(f"  doc_type    : {ornek['metadata']['doc_type']}")
    print(f"  chunk_index : {ornek['metadata']['chunk_index']} / {ornek['metadata']['total_chunks']}")
    print(f"  text[:200]  :\n{ornek['text'][:200]}")


if __name__ == "__main__":
    main()