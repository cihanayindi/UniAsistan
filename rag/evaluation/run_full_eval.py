"""
run_full_eval.py
----------------
Kapsamli RAG degerlendirme: retrieval + cevap kalitesi + latency + RAGAS.
Kaynak: rag/test_set/test_questions.json (50 soru, kolay/orta/zor)

Kullanim:
    python run_full_eval.py                  # tum 50 soru
    python run_full_eval.py --limit 10       # ilk 10 soru (hizli test)
    python run_full_eval.py --zorluk zor     # sadece zor sorular
    python run_full_eval.py --skip-llm       # sadece retrieval, LLM cagrisi yok
    python run_full_eval.py --ragas          # + RAGAS metrikleri (Vertex AI gerekir)

Cikti dosyalari:
    full_eval_results.json  — soru bazli ham veri (tez eki)
    full_eval_summary.json  — agregat istatistikler + grafik verisi
    full_eval_report.csv    — Excel/pandas uyumlu tablo
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ── Proje yollari ─────────────────────────────────────────────────────────────
_EVAL_DIR       = Path(__file__).resolve().parent
_BACKEND        = _EVAL_DIR.parent.parent / "backend"
_TEST_QUESTIONS = _EVAL_DIR.parent / "test_set" / "test_questions.json"
_RESULTS_FILE   = _EVAL_DIR / "full_eval_results.json"
_SUMMARY_FILE   = _EVAL_DIR / "full_eval_summary.json"
_REPORT_FILE    = _EVAL_DIR / "full_eval_report.csv"

sys.path.insert(0, str(_BACKEND))

_ENV_FILE = _BACKEND / ".env"


def _load_env() -> None:
    if not _ENV_FILE.exists():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key not in os.environ:
            os.environ[key] = val


_load_env()

SLEEP_BETWEEN_QUERIES = 2.0
SEMANTIC_THRESHOLD    = 0.82  # cosine similarity esigi

_NO_CONTEXT_MARKERS = [
    "bulunamadi", "bulunamadı",
    "belgelerimde bilgi", "bilgi bulunamad",
    "erisilemir", "erişilemir",
]


# ── Yardimci metrik fonksiyonlari ─────────────────────────────────────────────

def _keyword_hit(text: str, keywords: list[str]) -> tuple[bool | None, float | None]:
    if not keywords:
        return None, None
    text_lower = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in text_lower)
    ratio = hits / len(keywords)
    return ratio == 1.0, round(ratio, 4)


def _semantic_hit(
    text: str,
    keywords: list[str],
    threshold: float = SEMANTIC_THRESHOLD,
) -> tuple[bool | None, float | None]:
    """multilingual-e5-large ile cosine similarity hesapla."""
    if not keywords:
        return None, None
    from rag.retriever import embed_texts
    keyword_text  = "; ".join(keywords)
    text_truncated = text[:1000]
    try:
        vecs = embed_texts([keyword_text, text_truncated])
        sim  = float(np.dot(vecs[0], vecs[1]))  # normalize edilmis vektorler
        return sim >= threshold, round(sim, 4)
    except Exception:
        return None, None


def _is_negative_correct(answer: str) -> bool:
    a = answer.lower().replace("ı", "i").replace("ş", "s").replace("ü", "u")
    return any(m in a for m in _NO_CONTEXT_MARKERS)


def _percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    s   = sorted(data)
    idx = (len(s) - 1) * p / 100
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def _stats(values: list[float]) -> dict:
    if not values:
        return {"avg": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "n": 0}
    return {
        "avg": round(sum(values) / len(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "n":   len(values),
    }


def _hit_rate(items: list[dict], field: str) -> tuple[float | None, int, int]:
    valid = [r for r in items if r.get(field) is not None]
    if not valid:
        return None, 0, 0
    hits = sum(1 for r in valid if r[field] is True)
    return round(hits / len(valid) * 100, 1), hits, len(valid)


# ── Ana degerlendirme dongusu ─────────────────────────────────────────────────

def run_evaluation(questions: list[dict], skip_llm: bool) -> list[dict]:
    from rag.retriever import preload, search

    print("Model ve index yukleniyor (warmup)...")
    preload()
    try:
        search("test", top_k=1)
    except Exception:
        pass
    print("Hazir.\n")

    results: list[dict] = []
    total = len(questions)

    for i, item in enumerate(questions, 1):
        qid         = item["id"]
        soru        = item["soru"]
        zorluk      = item["zorluk"]
        kategori    = item["kategori"]
        anahtar     = item.get("anahtar_bilgiler", [])
        belgede_var = item.get("cevap_belgede_var", True)

        print(f"[{i:2d}/{total}] (#{qid} {zorluk}) {soru[:65]}")

        rec: dict = {
            # ── Kimlik
            "id":               qid,
            "zorluk":           zorluk,
            "kategori":         kategori,
            "soru":             soru,
            "anahtar_bilgiler": anahtar,
            "ground_truth":     "; ".join(anahtar) if anahtar else "",
            "cevap_belgede_var": belgede_var,
            # ── Retrieval
            "n_chunks_retrieved":  0,
            "retrieval_hit":       None,
            "retrieval_hit_ratio": None,
            "contexts":            [],      # chunk metinleri (RAGAS icin)
            "context_metadata":    [],      # chunk metadata (inceleme icin)
            # ── Cevap kalitesi
            "answer_full":          "",
            "answer_hit":           None,
            "answer_hit_ratio":     None,
            "answer_semantic_hit":  None,
            "answer_semantic_score": None,
            "negative_correct":     None,
            # ── RAGAS (doldurulursa)
            "ragas_faithfulness":       None,
            "ragas_answer_relevancy":   None,
            "ragas_context_precision":  None,
            "ragas_context_recall":     None,
            # ── Latency
            "retrieval_ms": None,
            "llm_ms":       None,
            "total_ms":     None,
        }

        # ── Retrieval fazi ────────────────────────────────────────────────────
        chunks: list[dict] = []
        try:
            t0     = time.perf_counter()
            chunks = search(soru, top_k=5)
            ext_retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

            rec["n_chunks_retrieved"] = len(chunks)
            rec["contexts"]           = [c["text"][:500] for c in chunks]
            rec["context_metadata"]   = [c["metadata"] for c in chunks]

            if skip_llm:
                rec["retrieval_ms"] = ext_retrieval_ms

            if anahtar and belgede_var and chunks:
                chunks_text = " ".join(c["text"] for c in chunks)
                hit, ratio  = _keyword_hit(chunks_text, anahtar)
                rec["retrieval_hit"]       = hit
                rec["retrieval_hit_ratio"] = ratio
                print(f"       retrieval : {len(chunks)} chunk | hit={hit} ({ratio:.0%}) | {ext_retrieval_ms:.0f}ms")
            elif not belgede_var:
                print(f"       retrieval : {len(chunks)} chunk | {ext_retrieval_ms:.0f}ms [negatif test]")
            else:
                print(f"       retrieval : {len(chunks)} chunk | {ext_retrieval_ms:.0f}ms")

        except Exception as exc:
            print(f"       [HATA retrieval] {exc}")

        if skip_llm:
            results.append(rec)
            if i < total:
                time.sleep(0.1)
            continue

        # ── Query fazi (LLM) ──────────────────────────────────────────────────
        try:
            from rag.service import query
            result = query(soru, bypass_cache=True, include_timing=True)
            answer = result.get("answer", "")

            rec["answer_full"]  = answer
            rec["retrieval_ms"] = result.get("retrieval_ms")
            rec["llm_ms"]       = result.get("llm_ms")
            rec["total_ms"]     = result.get("total_ms")

            if anahtar and belgede_var:
                kw_hit,  kw_ratio  = _keyword_hit(answer, anahtar)
                sem_hit, sem_score = _semantic_hit(answer, anahtar)
                rec["answer_hit"]            = kw_hit
                rec["answer_hit_ratio"]      = kw_ratio
                rec["answer_semantic_hit"]   = sem_hit
                rec["answer_semantic_score"] = sem_score

            if not belgede_var:
                rec["negative_correct"] = _is_negative_correct(answer)

            llm_ms   = rec["llm_ms"]   or 0.0
            total_ms = rec["total_ms"] or 0.0
            kw_str   = f"{rec['answer_hit_ratio']:.0%}"  if rec["answer_hit_ratio"]      is not None else "n/a"
            sem_str  = f"{rec['answer_semantic_score']:.2f}" if rec["answer_semantic_score"] is not None else "n/a"
            print(
                f"       answer    : kw={rec['answer_hit']} ({kw_str}) | "
                f"sem={rec['answer_semantic_hit']} ({sem_str}) | "
                f"ret={rec['retrieval_ms']:.0f}ms llm={llm_ms:.0f}ms total={total_ms:.0f}ms"
            )

        except Exception as exc:
            print(f"       [HATA query] {exc}")

        results.append(rec)
        if i < total:
            time.sleep(SLEEP_BETWEEN_QUERIES)

    return results


# ── RAGAS entegrasyonu ────────────────────────────────────────────────────────

def run_ragas(results: list[dict]) -> list[dict]:
    """
    RAGAS metrikleri hesaplar ve results listesini gunceller.
    Sadece belgede_var=True ve answer_full dolu olan sorular dahil edilir.
    """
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
        print(f"\n[RAGAS] Eksik paket: {e}")
        print("Kurmak icin: pip install ragas datasets langchain-google-vertexai")
        return results

    from rag.config import GEMINI_MODEL
    vertex_project  = os.environ.get("VERTEX_PROJECT", "")
    vertex_location = os.environ.get("VERTEX_LOCATION", "us-central1")

    if not vertex_project:
        print("[RAGAS] HATA: VERTEX_PROJECT env degiskeni ayarli degil.")
        return results

    # Sadece gercek sorular (negatifler ve bos cevaplar haric)
    ragas_items = [
        r for r in results
        if r["cevap_belgede_var"] and r.get("answer_full") and r.get("ground_truth")
    ]

    if not ragas_items:
        print("[RAGAS] Degerlendirilebilecek soru bulunamadi.")
        return results

    print(f"\n[RAGAS] {len(ragas_items)} soru icin degerlendirme basliyor...")
    print(f"[RAGAS] Model: {GEMINI_MODEL} | Project: {vertex_project}")

    llm = LangchainLLMWrapper(
        ChatVertexAI(
            model_name=GEMINI_MODEL,
            project=vertex_project,
            location=vertex_location,
            temperature=0,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        VertexAIEmbeddings(
            model_name="text-multilingual-embedding-002",
            project=vertex_project,
            location=vertex_location,
        )
    )

    ds = Dataset.from_dict({
        "question":    [r["soru"]         for r in ragas_items],
        "answer":      [r["answer_full"]  for r in ragas_items],
        "contexts":    [r["contexts"]     for r in ragas_items],
        "ground_truth":[r["ground_truth"] for r in ragas_items],
    })

    os.environ["RAGAS_DO_NOT_USE_OPENAI"] = "true"

    try:
        eval_result = evaluate(
            dataset=ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )
    except Exception as exc:
        print(f"[RAGAS] Degerlendirme hatasi: {exc}")
        return results

    df = eval_result.to_pandas()
    metric_map = {
        "faithfulness":       "ragas_faithfulness",
        "answer_relevancy":   "ragas_answer_relevancy",
        "context_precision":  "ragas_context_precision",
        "context_recall":     "ragas_context_recall",
    }

    # Sonuclari results listesine geri yaz (id ile eslestir)
    id_to_result = {r["id"]: r for r in results}
    for idx, row in df.iterrows():
        rid = ragas_items[idx]["id"]
        if rid in id_to_result:
            for col, field in metric_map.items():
                val = row.get(col)
                id_to_result[rid][field] = round(float(val), 4) if val == val else None  # NaN check

    print("[RAGAS] Tamamlandi.")
    return results


# ── Ozet hesaplama ────────────────────────────────────────────────────────────

def compute_summary(results: list[dict], skip_llm: bool) -> dict:
    by_zorluk:   dict[str, list[dict]] = {}
    by_kategori: dict[str, list[dict]] = {}
    for r in results:
        by_zorluk.setdefault(r["zorluk"], []).append(r)
        by_kategori.setdefault(r["kategori"], []).append(r)

    def tstats(items: list[dict], field: str) -> dict:
        return _stats([r[field] for r in items if r.get(field) is not None])

    def avg_score(items: list[dict], field: str) -> float | None:
        vals = [r[field] for r in items if r.get(field) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary: dict = {
        "meta": {
            "timestamp":          datetime.now(timezone.utc).isoformat(),
            "n_questions":        len(results),
            "semantic_threshold": SEMANTIC_THRESHOLD,
            "model_embedding":    "intfloat/multilingual-e5-large",
        },
        "retrieval": {
            "keyword_hit": {
                "genel":      _hit_rate(results, "retrieval_hit"),
                "by_zorluk":  {z: _hit_rate(v, "retrieval_hit") for z, v in by_zorluk.items()},
                "by_kategori":{k: _hit_rate(v, "retrieval_hit") for k, v in by_kategori.items()},
            },
        },
        "latency": {
            "retrieval_ms": tstats(results, "retrieval_ms"),
            "by_zorluk":   {z: {"retrieval_ms": tstats(v, "retrieval_ms")} for z, v in by_zorluk.items()},
        },
        # Grafik icin ham skorlar
        "raw": {
            "retrieval_ms":    [r["retrieval_ms"]    for r in results if r.get("retrieval_ms")    is not None],
            "semantic_scores": [r["answer_semantic_score"] for r in results if r.get("answer_semantic_score") is not None],
        },
    }

    if not skip_llm:
        neg = [r for r in results if not r["cevap_belgede_var"]]

        summary["answer"] = {
            "keyword_hit": {
                "genel":      _hit_rate(results, "answer_hit"),
                "by_zorluk":  {z: _hit_rate(v, "answer_hit") for z, v in by_zorluk.items()},
                "by_kategori":{k: _hit_rate(v, "answer_hit") for k, v in by_kategori.items()},
            },
            "semantic_hit": {
                "genel":      _hit_rate(results, "answer_semantic_hit"),
                "by_zorluk":  {z: _hit_rate(v, "answer_semantic_hit") for z, v in by_zorluk.items()},
                "by_kategori":{k: _hit_rate(v, "answer_semantic_hit") for k, v in by_kategori.items()},
                "avg_score":  avg_score(results, "answer_semantic_score"),
                "avg_score_by_zorluk": {
                    z: avg_score(v, "answer_semantic_score") for z, v in by_zorluk.items()
                },
                "avg_score_by_kategori": {
                    k: avg_score(v, "answer_semantic_score") for k, v in by_kategori.items()
                },
            },
        }

        # RAGAS — sadece hesaplandiysa ekle
        ragas_fields = ["ragas_faithfulness", "ragas_answer_relevancy",
                        "ragas_context_precision", "ragas_context_recall"]
        ragas_computed = any(r.get(f) is not None for r in results for f in ragas_fields)
        if ragas_computed:
            summary["ragas"] = {}
            for field in ragas_fields:
                key = field.replace("ragas_", "")
                summary["ragas"][key] = {
                    "genel":           avg_score(results, field),
                    "by_zorluk":      {z: avg_score(v, field) for z, v in by_zorluk.items()},
                    "by_kategori":    {k: avg_score(v, field) for k, v in by_kategori.items()},
                }
            # Ham RAGAS skorlari grafik icin
            for field in ragas_fields:
                key = field.replace("ragas_", "")
                summary["raw"][f"ragas_{key}"] = [
                    r[field] for r in results if r.get(field) is not None
                ]
            summary["meta"]["ragas_n"] = sum(
                1 for r in results if r.get("ragas_faithfulness") is not None
            )

        summary["negative_accuracy"] = _hit_rate(neg, "negative_correct")

        summary["latency"]["llm_ms"]   = tstats(results, "llm_ms")
        summary["latency"]["total_ms"] = tstats(results, "total_ms")
        for z, v in by_zorluk.items():
            summary["latency"]["by_zorluk"][z]["llm_ms"]   = tstats(v, "llm_ms")
            summary["latency"]["by_zorluk"][z]["total_ms"] = tstats(v, "total_ms")
        summary["latency"]["by_kategori"] = {
            k: {
                "retrieval_ms": tstats(v, "retrieval_ms"),
                "llm_ms":       tstats(v, "llm_ms"),
                "total_ms":     tstats(v, "total_ms"),
            }
            for k, v in by_kategori.items()
        }

        summary["raw"]["llm_ms"]   = [r["llm_ms"]   for r in results if r.get("llm_ms")   is not None]
        summary["raw"]["total_ms"] = [r["total_ms"] for r in results if r.get("total_ms") is not None]

    return summary


# ── Konsol ozeti ──────────────────────────────────────────────────────────────

def print_summary(summary: dict, skip_llm: bool) -> None:
    W = 64
    print("\n" + "=" * W)
    print("RAG DEGERLENDIRME SONUCLARI")
    print("=" * W)

    # Retrieval
    print("\nRETRIEVAL KALITESI (keyword exact-match)")
    pct, hits, total = summary["retrieval"]["keyword_hit"]["genel"]
    if pct is not None:
        print(f"  Genel          : {pct}% ({hits}/{total})")
    for z, (p, h, t) in sorted(summary["retrieval"]["keyword_hit"]["by_zorluk"].items()):
        if p is not None:
            print(f"  {z:<14} : {p}% ({h}/{t})")

    if not skip_llm:
        print("\nCEVAP KALITESI — Keyword (exact match)")
        pct, hits, total = summary["answer"]["keyword_hit"]["genel"]
        if pct is not None:
            print(f"  Genel          : {pct}% ({hits}/{total})")
        for z, (p, h, t) in sorted(summary["answer"]["keyword_hit"]["by_zorluk"].items()):
            if p is not None:
                print(f"  {z:<14} : {p}% ({h}/{t})")

        print(f"\nCEVAP KALITESI — Semantic (cosine >= {SEMANTIC_THRESHOLD})")
        spct, shits, stotal = summary["answer"]["semantic_hit"]["genel"]
        if spct is not None:
            avg_sc = summary["answer"]["semantic_hit"]["avg_score"]
            print(f"  Genel          : {spct}% ({shits}/{stotal}) | ort. skor: {avg_sc:.4f}")
        for z, (p, h, t) in sorted(summary["answer"]["semantic_hit"]["by_zorluk"].items()):
            if p is not None:
                sc = summary["answer"]["semantic_hit"]["avg_score_by_zorluk"].get(z)
                sc_str = f" | ort: {sc:.4f}" if sc is not None else ""
                print(f"  {z:<14} : {p}% ({h}/{t}){sc_str}")

        if "ragas" in summary:
            print("\nCEVAP KALITESI — RAGAS")
            labels = {
                "faithfulness":      "Faithfulness      ",
                "answer_relevancy":  "Answer Relevancy  ",
                "context_precision": "Context Precision ",
                "context_recall":    "Context Recall    ",
            }
            for key, label in labels.items():
                if key in summary["ragas"]:
                    val = summary["ragas"][key]["genel"]
                    if val is not None:
                        by_z = " | ".join(
                            f"{z}: {v:.2f}"
                            for z, v in sorted(summary["ragas"][key]["by_zorluk"].items())
                            if v is not None
                        )
                        print(f"  {label}: {val:.4f}   ({by_z})")

        neg_pct, neg_hits, neg_total = summary["negative_accuracy"]
        if neg_pct is not None:
            print(f"\n  Negatif test   : {neg_pct}% ({neg_hits}/{neg_total})")

    print("\nLATENCY (ms)")
    print(f"  {'Metrik':<18} {'Ort':>7} {'Min':>7} {'Max':>7} {'P50':>7} {'P95':>7}  (n)")
    print("  " + "-" * 58)
    for key in ("retrieval_ms", "llm_ms", "total_ms"):
        if key in summary["latency"]:
            s = summary["latency"][key]
            if s["n"] > 0:
                print(
                    f"  {key:<18} {s['avg']:>7.1f} {s['min']:>7.1f} "
                    f"{s['max']:>7.1f} {s['p50']:>7.1f} {s['p95']:>7.1f}  ({s['n']})"
                )

    if "total_ms" in summary["latency"] and "by_zorluk" in summary["latency"]:
        parts = [
            f"{z}: {v['total_ms']['avg']:.0f}ms"
            for z, v in sorted(summary["latency"]["by_zorluk"].items())
            if v.get("total_ms", {}).get("n", 0) > 0
        ]
        if parts:
            print("  total_ms by zorluk: " + " | ".join(parts))

    print("=" * W)


# ── Dosya ciktilari ───────────────────────────────────────────────────────────

def save_results_json(results: list[dict]) -> None:
    with open(_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"full_eval_results.json : {_RESULTS_FILE}")


def save_summary_json(summary: dict) -> None:
    with open(_SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"full_eval_summary.json : {_SUMMARY_FILE}")


def save_csv(results: list[dict]) -> None:
    fields = [
        "id", "zorluk", "kategori", "soru", "ground_truth",
        "n_chunks_retrieved",
        "retrieval_hit", "retrieval_hit_ratio",
        "answer_hit", "answer_hit_ratio",
        "answer_semantic_hit", "answer_semantic_score",
        "ragas_faithfulness", "ragas_answer_relevancy",
        "ragas_context_precision", "ragas_context_recall",
        "negative_correct",
        "retrieval_ms", "llm_ms", "total_ms",
        "answer_full",
    ]
    with open(_REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = dict(r)
            # Listeler CSV'e yazilmaz — cikar
            row.pop("contexts", None)
            row.pop("context_metadata", None)
            row.pop("anahtar_bilgiler", None)
            writer.writerow(row)
    print(f"full_eval_report.csv   : {_REPORT_FILE}")


# ── Giris noktasi ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="UniAsistan RAG Degerlendirme")
    parser.add_argument("--limit",    type=int,   default=None,                       help="Ilk N soru")
    parser.add_argument("--zorluk",   choices=["kolay", "orta", "zor"], default=None, help="Sadece bu zorluk")
    parser.add_argument("--skip-llm", action="store_true",                            help="Sadece retrieval")
    parser.add_argument("--ragas",    action="store_true",                            help="RAGAS metrikleri ekle (Vertex AI)")
    args = parser.parse_args()

    if not _TEST_QUESTIONS.exists():
        print(f"HATA: {_TEST_QUESTIONS} bulunamadi.")
        sys.exit(1)

    with open(_TEST_QUESTIONS, encoding="utf-8") as f:
        data = json.load(f)

    questions: list[dict] = data["sorular"]
    if args.zorluk:
        questions = [q for q in questions if q["zorluk"] == args.zorluk]
    if args.limit:
        questions = questions[: args.limit]

    mode = "RETRIEVAL ONLY" if args.skip_llm else ("TAM + RAGAS" if args.ragas else "TAM")
    print("=" * 64)
    print(f"UniAsistan RAG Degerlendirme -- {mode}")
    print(f"Soru sayisi     : {len(questions)}")
    print(f"Semantic esik   : {SEMANTIC_THRESHOLD}")
    if not args.skip_llm:
        est = len(questions) * (SLEEP_BETWEEN_QUERIES + 2.5) / 60
        print(f"Tahmini sure    : ~{est:.0f} dakika" + (" (RAGAS ek sure ekler)" if args.ragas else ""))
    print("=" * 64)

    results = run_evaluation(questions, skip_llm=args.skip_llm)

    if args.ragas and not args.skip_llm:
        results = run_ragas(results)

    summary = compute_summary(results, skip_llm=args.skip_llm)

    print()
    save_results_json(results)
    save_summary_json(summary)
    save_csv(results)
    print_summary(summary, skip_llm=args.skip_llm)


if __name__ == "__main__":
    main()
