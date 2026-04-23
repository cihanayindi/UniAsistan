"""
run_evaluation.py
-----------------
1. dataset.json'daki sorular üzerinde RAG pipeline'ı koşar → results.json
2. RAGAS metrikleri hesaplar → report.csv + konsol özeti

Kullanım:
    cd rag/evaluation
    python run_evaluation.py

Bağımlılıklar (backend venv'e kur):
    pip install ragas langchain-google-genai
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

# ── Proje yolları ──────────────────────────────────────────────────────────────
_EVAL_DIR = Path(__file__).resolve().parent
_BACKEND  = _EVAL_DIR.parent.parent / "backend"
_ENV_FILE = _BACKEND / ".env"
sys.path.insert(0, str(_BACKEND))


def _load_env() -> dict:
    env = {}
    if not _ENV_FILE.exists():
        return env
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env


_ENV = _load_env()
_GEMINI_MODEL    = _ENV.get("GEMINI_MODEL", "gemini-1.5-flash")
_VERTEX_PROJECT  = _ENV.get("VERTEX_PROJECT", "")
_VERTEX_LOCATION = _ENV.get("VERTEX_LOCATION", "us-central1")

_DATASET_FILE = _EVAL_DIR / "dataset.json"
_RESULTS_FILE = _EVAL_DIR / "results.json"
_REPORT_FILE  = _EVAL_DIR / "report.csv"

SLEEP_BETWEEN_RAG   = 2.0   # RAG sorguları arası bekleme
SLEEP_BETWEEN_RAGAS = 3.0   # RAGAS metrik hesaplamaları arası bekleme


# ── Bölüm A: RAG Pipeline ─────────────────────────────────────────────────────

def run_rag_pipeline(dataset: list[dict]) -> list[dict]:
    """Her soru için RAG pipeline'ı koşar, answer + contexts döndürür."""
    # Import burada yapılıyor — FAISS index'in yüklenmesi zaman alır
    from rag.retriever import search
    from rag.service import query

    results = []
    print(f"\n{'─'*60}")
    print(f"Bölüm A: RAG Pipeline ({len(dataset)} soru)")
    print(f"{'─'*60}")

    for i, item in enumerate(dataset, 1):
        q = item["question"]
        print(f"[{i:2d}/{len(dataset)}] {q[:70]}")

        try:
            chunks   = search(q, top_k=5)
            contexts = [c["text"] for c in chunks]
            result   = query(q)
            answer   = result.get("answer", "")
        except Exception as exc:
            print(f"  [HATA] {exc}")
            contexts = []
            answer   = ""

        results.append({
            "question":     q,
            "ground_truth": item["ground_truth"],
            "answer":       answer,
            "contexts":     contexts,
            # Ek metadata (rapor için, RAGAS kullanmaz)
            "source_unit_type": item.get("source_unit_type", ""),
            "source_unit_name": item.get("source_unit_name", ""),
            "source_doc_type":  item.get("source_doc_type", ""),
        })

        if i < len(dataset):
            time.sleep(SLEEP_BETWEEN_RAG)

    return results


# ── Bölüm B: RAGAS Metrikleri ─────────────────────────────────────────────────

def run_ragas(results: list[dict]) -> dict:
    """RAGAS metrikleri hesaplar, her soru için skoru döndürür."""
    try:
        from datasets import Dataset
        from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        print(f"\nEksik paket: {e}")
        print("Lütfen şunu çalıştır: pip install ragas langchain-google-vertexai")
        sys.exit(1)

    print(f"\n{'─'*60}")
    print(f"Bölüm B: RAGAS Metrikleri")
    print(f"{'─'*60}")

    # RAGAS için LLM ve embedding kur (Vertex AI)
    llm = LangchainLLMWrapper(
        ChatVertexAI(
            model_name=_GEMINI_MODEL,
            project=_VERTEX_PROJECT,
            location=_VERTEX_LOCATION,
            temperature=0,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        VertexAIEmbeddings(
            model_name="text-multilingual-embedding-002",
            project=_VERTEX_PROJECT,
            location=_VERTEX_LOCATION,
        )
    )

    # RAGAS Dataset formatı
    ragas_data = {
        "question":   [r["question"]     for r in results],
        "answer":     [r["answer"]        for r in results],
        "contexts":   [r["contexts"]      for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    }
    ds = Dataset.from_dict(ragas_data)

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    print("RAGAS değerlendirmesi çalışıyor (birkaç dakika sürebilir)...")
    print(f"Sorgular arası {SLEEP_BETWEEN_RAGAS}s bekleme uygulanıyor.")

    # RAGAS'ın kendi içindeki çağrılar için rate limit uyarısı
    os.environ["RAGAS_DO_NOT_USE_OPENAI"] = "true"

    eval_result = evaluate(
        dataset=ds,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    return eval_result


# ── Raporlama ──────────────────────────────────────────────────────────────────

def save_report(results: list[dict], eval_result) -> None:
    """results.json ve report.csv dosyalarını yazar, özeti ekrana basar."""

    # results.json
    with open(_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nresults.json kaydedildi: {_RESULTS_FILE}")

    # RAGAS sonuçlarını dict listesine çevir
    scores_df = eval_result.to_pandas()

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    available   = [c for c in metric_cols if c in scores_df.columns]

    # report.csv
    with open(_REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["question", "source_unit_type", "source_doc_type"] + available
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in scores_df.iterrows():
            rec = {
                "question":         results[i]["question"],
                "source_unit_type": results[i].get("source_unit_type", ""),
                "source_doc_type":  results[i].get("source_doc_type", ""),
            }
            for col in available:
                val = row.get(col, "")
                rec[col] = f"{val:.4f}" if isinstance(val, float) else val
            writer.writerow(rec)
    print(f"report.csv kaydedildi: {_REPORT_FILE}")

    # Konsol özeti
    print(f"\n{'='*60}")
    print("RAGAS Değerlendirme Sonuçları")
    print(f"{'='*60}")
    total = 0.0
    for col in available:
        avg = scores_df[col].mean()
        total += avg
        print(f"  {col:<25}: {avg:.4f}")
    if available:
        print(f"  {'─'*35}")
        print(f"  {'Ortalama':<25}: {total/len(available):.4f}")
    print(f"  {'Soru sayısı':<25}: {len(results)}")
    print("=" * 60)


# ── Ana akış ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("RAGAS Değerlendirme Scripti")
    print("=" * 60)

    if not _DATASET_FILE.exists():
        print(f"HATA: {_DATASET_FILE} bulunamadı.")
        print("Önce generate_dataset.py'yi çalıştır.")
        sys.exit(1)

    with open(_DATASET_FILE, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Dataset yüklendi: {len(dataset)} soru")

    # --- Bölüm A ---
    results = run_rag_pipeline(dataset)
    # Ara kayıt (RAGAS başlamadan önce RAG sonuçlarını koru)
    with open(_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Ara kayıt: results.json ({len(results)} sonuç)")

    # --- Bölüm B ---
    eval_result = run_ragas(results)

    # --- Rapor ---
    save_report(results, eval_result)


if __name__ == "__main__":
    main()
