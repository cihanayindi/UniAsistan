"""
embed.py
Chunk JSONL'yi okur, embed eder, FAISS index'e kaydeder.
Çıktı: output/faiss/index.faiss + index.pkl

Performans notu:
  LangChain embed_documents() her batch'te .tolist() çağırarak 59k×1024
  Python float nesnesi biriktirir → GC baskısı → progressive slowdown.
  Çözüm: SentenceTransformer.encode() ile tek seferde numpy array alıp
  doğrudan faiss.IndexFlatIP'e ekliyoruz; Python float nesnesi yaratılmıyor.
"""

import json
import pickle
import time
import uuid
from pathlib import Path

import faiss as faiss_lib
import numpy as np
from tqdm import tqdm
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

# ── Ayarlar ───────────────────────────────────────────────────────────────────

_RAG_ROOT  = Path(__file__).resolve().parent.parent
INPUT_FILE = _RAG_ROOT / "output" / "chunks" / "university_chunks.jsonl"
FAISS_DIR  = _RAG_ROOT / "output" / "faiss"

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# SentenceTransformer encode batch boyutu
# RTX 3060 12GB'de e5-large için 48 güvenli ve verimli
BATCH_SIZE = 48 if DEVICE == "cuda" else 16


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────

def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"Toplam chunk: {len(records)}")

    texts     = ["passage: " + r["text"] for r in records]
    metadatas = [r["metadata"] for r in records]

    if DEVICE == "cuda":
        import torch
        print(f"\nCihaz: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print("\nCihaz: cpu  ⚠️  CUDA bulunamadı, çok yavaş olacak")

    print(f"Batch boyutu: {BATCH_SIZE}")

    # ── 1. Encode: pre-allocated numpy array, biriktirme yok ────────────────
    print(f"\nModel yükleniyor: {EMBEDDING_MODEL}\n")
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)

    print("Encoding başlıyor...")
    start = time.time()

    import torch
    with torch.inference_mode():
        # Tek çağrı — sonuçlar GPU'da birikir, Python'a geçmez.
        # convert_to_tensor=True: her batch GPU tensor döner, torch.stack ile birleşir.
        # En sona tek cpu().numpy() — progressive slowdown yok.
        vectors_tensor = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=True,
        )

    vectors: np.ndarray = vectors_tensor.cpu().numpy().astype("float32")

    encode_elapsed = time.time() - start
    print(f"\nEncoding tamamlandı: {encode_elapsed:.1f}s  |  shape: {vectors.shape}")

    # ── 2. FAISS index oluştur ────────────────────────────────────────────────
    print("\nFAISS index oluşturuluyor...")
    dimension = vectors.shape[1]
    index = faiss_lib.IndexFlatIP(dimension)      # Inner Product = cosine (normalize edilmiş)
    index.add(vectors.astype("float32"))
    print(f"Index'e eklendi: {index.ntotal} vektör")

    # ── 3. LangChain uyumlu docstore kur (load_local ile okunabilsin) ─────────
    index_to_docstore_id: dict[int, str] = {i: str(uuid.uuid4()) for i in range(len(texts))}
    docstore_dict: dict[str, Document] = {
        index_to_docstore_id[i]: Document(page_content=texts[i], metadata=metadatas[i])
        for i in range(len(texts))
    }

    # Query zamanında embedding için LangChain wrapper (tek sorgu, yük yok)
    embedding_fn = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    db = FAISS(
        embedding_function=embedding_fn,
        index=index,
        docstore=InMemoryDocstore(docstore_dict),
        index_to_docstore_id=index_to_docstore_id,
    )

    # ── 4. Kaydet ─────────────────────────────────────────────────────────────
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    db.save_local(str(FAISS_DIR))

    total_elapsed = time.time() - start
    print(f"\nFAISS index kaydedildi: {FAISS_DIR}/")
    print(f"Toplam süre: {total_elapsed:.1f} saniye")

    # ── 5. Test sorguları ─────────────────────────────────────────────────────
    print("\n── Test Sorguları ──")
    test_queries = [
        "dekanın görevleri nelerdir",
        "staj başvurusu nasıl yapılır",
        "mazeret sınavı için ne yapmalıyım",
        "yatay geçiş şartları neler",
    ]

    for query in test_queries:
        print(f"\nSoru: {query}")
        results = db.similarity_search(query, k=3)
        for i, r in enumerate(results):
            ctx = r.metadata.get("document_context", "")
            chunk_i = r.metadata.get("chunk_index", "?")
            print(f"  {i+1}. [{r.metadata.get('doc_type','?')}] {ctx} (chunk {chunk_i})")
            print(f"     {r.page_content[:120].strip()}")


if __name__ == "__main__":
    main()
