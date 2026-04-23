"""
test_filter.py
FAISS veritabanında "Metadata Filtering (Üstveri Filtreleme)" yeteneğini test eder.
Raporlama için özel olarak hazırlanmıştır.
"""

import time
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ── Ayarlar ───────────────────────────────────────────────────────────────────
FAISS_DIR = Path(__file__).resolve().parent.parent / "output" / "faiss"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

def main():
    print(f"Model yükleniyor: {EMBEDDING_MODEL}")
    
    # Ekran kartı (CUDA) ile modeli hızlıca yüklüyoruz
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("FAISS Vektör Veritabanı okunuyor (Hafızaya alınıyor)...")
    # allow_dangerous_deserialization=True parametresi LangChain'in yeni sürümlerinde 
    # kendi oluşturduğumuz yerel pkl dosyalarını okumak için zorunludur.
    db = FAISS.load_local(
        str(FAISS_DIR), 
        embeddings, 
        allow_dangerous_deserialization=True
    )

    query = "dekanın görevleri nelerdir"
    print(f"\nSorgu: '{query}'\n")

    # ── TEST 1: Filtresiz Arama (Tüm Üniversite) ──
    print("=" * 70)
    print("TEST 1: FİLTRESİZ ARAMA (Tüm Üniversitede Aranıyor...)")
    print("=" * 70)
    
    start_time = time.time()
    results_unfiltered = db.similarity_search(query, k=3)
    elapsed = time.time() - start_time
    
    print(f"Arama Süresi: {elapsed:.3f} saniye\n")
    for i, r in enumerate(results_unfiltered, 1):
        unit = r.metadata.get("unit_name", "Bilinmiyor")
        print(f"{i}. [BİRİM]: {unit}")
        print(f"   [BAĞLAM]: {r.page_content[:150].strip().replace(chr(10), ' ')}...\n")


    # ── TEST 2: Filtreli Arama (Sadece Mühendislik Fakültesi) ──
    print("=" * 70)
    print("TEST 2: METADATA FİLTRELİ ARAMA (Sadece Mühendislik Fakültesi Aranıyor...)")
    print("=" * 70)
    
    start_time = time.time()
    # FAISS veritabanına sadece "unit_name" değeri "Mühendislik Fakültesi" olanları getir diyoruz.
    results_filtered = db.similarity_search(
        query, 
        k=3, 
        filter={"unit_name": "Mühendislik Fakültesi"},
        fetch_k=500
    )
    elapsed = time.time() - start_time
    
    print(f"Arama Süresi: {elapsed:.3f} saniye\n")
    if not results_filtered:
        print("  Belge bulunamadı!")
    else:
        for i, r in enumerate(results_filtered, 1):
            unit = r.metadata.get("unit_name", "Bilinmiyor")
            print(f"{i}. [BİRİM]: {unit}")
            print(f"   [BAĞLAM]: {r.page_content[:150].strip().replace(chr(10), ' ')}...\n")

if __name__ == "__main__":
    main()