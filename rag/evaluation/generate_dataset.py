"""
generate_dataset.py
-------------------
university_chunks.jsonl dosyasından dengeli örnekleme yaparak
Gemini ile Türkçe soru + ground_truth çiftleri üretir.

Çıktı: dataset.json
Kullanım:
    cd rag/evaluation
    python generate_dataset.py
"""

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── Proje yolları ──────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND = _ROOT / "backend"
_CHUNKS_FILE = _ROOT / "rag" / "output" / "chunks" / "university_chunks.jsonl"
_OUT_FILE = Path(__file__).resolve().parent / "dataset.json"
_ENV_FILE = _BACKEND / ".env"


def _load_env() -> dict:
    """backend/.env dosyasını okur, KEY=VALUE çiftlerini döndürür."""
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
GEMINI_MODEL    = _ENV.get("GEMINI_MODEL", "gemini-1.5-flash")
VERTEX_PROJECT  = _ENV.get("VERTEX_PROJECT", "")
VERTEX_LOCATION = _ENV.get("VERTEX_LOCATION", "us-central1")

import vertexai  # noqa: E402
from vertexai.generative_models import GenerativeModel  # noqa: E402

# ── Ayarlar ────────────────────────────────────────────────────────────────────
TARGET_TOTAL      = 40    # üretilecek toplam soru sayısı
MAX_PER_UNIT_TYPE = 8     # her unit_type başına maksimum soru
MIN_TEXT_LEN      = 200   # çok kısa chunk'ları ele
SLEEP_BETWEEN     = 2.5   # Gemini rate limit için bekleme (saniye)
RANDOM_SEED       = 42

random.seed(RANDOM_SEED)

# ── Vertex AI client ──────────────────────────────────────────────────────────
vertexai.init(project=VERTEX_PROJECT, location=VERTEX_LOCATION)
_model = GenerativeModel(GEMINI_MODEL)


def ask_gemini(text_display: str) -> dict | None:
    """Verilen chunk metni için {"soru": ..., "cevap": ...} döndürür."""
    prompt = (
        "Aşağıdaki Türkçe üniversite belgesi parçasına dayanarak, bir üniversite "
        "öğrencisinin sorabiliceği bir soru ve yalnızca bu paragraftan elde edilebilen "
        "kısa ve net bir cevap üret.\n"
        "Sadece JSON döndür, başka hiçbir şey yazma.\n"
        'Format: {"soru": "...", "cevap": "..."}\n\n'
        f"Paragraf:\n{text_display}"
    )
    try:
        response = _model.generate_content(prompt)
        raw = response.text.strip()
        # JSON bloğunu temizle (bazen ```json ... ``` içinde gelir)
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        return json.loads(raw)
    except Exception as exc:
        print(f"  [UYARI] Gemini hatası: {exc}")
        return None


# ── Chunk'ları oku ve örnekle ──────────────────────────────────────────────────

def load_candidate_chunks() -> list[dict]:
    """Yeterince uzun olan tüm chunk'ları yükler."""
    candidates = []
    with open(_CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            text_display = rec.get("text_display", rec.get("text", ""))
            if len(text_display.strip()) >= MIN_TEXT_LEN:
                candidates.append({
                    "text_display": text_display.strip(),
                    "metadata": rec.get("metadata", {}),
                })
    print(f"Toplam aday chunk: {len(candidates)}")
    return candidates


def sample_balanced(candidates: list[dict]) -> list[dict]:
    """unit_type başına dengeli örnekleme yapar."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        ut = c["metadata"].get("unit_type", "Diğer")
        by_type[ut].append(c)

    print(f"\nUnit type dağılımı (aday):")
    for ut, items in sorted(by_type.items(), key=lambda x: -len(x[1])):
        print(f"  {ut}: {len(items)} chunk")

    sampled = []
    for ut, items in by_type.items():
        n = min(MAX_PER_UNIT_TYPE, len(items))
        sampled.extend(random.sample(items, n))

    # Toplam TARGET_TOTAL'ı aşıyorsa rasgele kırp
    if len(sampled) > TARGET_TOTAL:
        sampled = random.sample(sampled, TARGET_TOTAL)

    print(f"\nSeçilen chunk sayısı: {len(sampled)}")
    return sampled


# ── Ana akış ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("RAGAS Evaluation Dataset Üretici")
    print("=" * 60)

    if not VERTEX_PROJECT:
        print("HATA: VERTEX_PROJECT bulunamadı. backend/.env dosyasına VERTEX_PROJECT=<proje-id> ekle.")
        sys.exit(1)

    candidates = load_candidate_chunks()
    sampled    = sample_balanced(candidates)

    dataset = []
    print(f"\nSoru üretimi başlıyor ({len(sampled)} chunk)...\n")

    for i, chunk in enumerate(sampled, 1):
        meta = chunk["metadata"]
        print(f"[{i:2d}/{len(sampled)}] {meta.get('unit_name','?')} — {meta.get('doc_type','?')}")

        result = ask_gemini(chunk["text_display"])

        if result and result.get("soru") and result.get("cevap"):
            dataset.append({
                "question":          result["soru"].strip(),
                "ground_truth":      result["cevap"].strip(),
                "source_unit_type":  meta.get("unit_type", ""),
                "source_unit_name":  meta.get("unit_name", ""),
                "source_doc_type":   meta.get("doc_type", ""),
                "source_chunk_index": meta.get("chunk_index", 0),
            })
            print(f"  ✓ Soru: {result['soru'][:80]}")
        else:
            print("  ✗ Atlandı (geçersiz yanıt)")

        if i < len(sampled):
            time.sleep(SLEEP_BETWEEN)

    _OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Dataset kaydedildi: {_OUT_FILE}")
    print(f"Toplam soru: {len(dataset)}")
    print("Lütfen dataset.json dosyasını gözden geçirip düşük kaliteli")
    print("soruları silmeden önce run_evaluation.py'yi çalıştırmayın.")
    print("=" * 60)


if __name__ == "__main__":
    main()
