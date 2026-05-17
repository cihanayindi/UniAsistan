"""
run_full_eval.py
----------------
Kapsamli RAG degerlendirme: retrieval kalitesi + cevap kalitesi + latency.
Kaynak: rag/test_set/test_questions.json (50 soru, kolay/orta/zor)

Kullanim:
    python run_full_eval.py                 # tum 50 soru
    python run_full_eval.py --limit 10      # ilk 10 soru (hizli test)
    python run_full_eval.py --zorluk zor    # sadece zor sorular
    python run_full_eval.py --skip-llm      # sadece retrieval, LLM cagrisi yok
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# ── Proje yollari ─────────────────────────────────────────────────────────────
_EVAL_DIR = Path(__file__).resolve().parent
_BACKEND = _EVAL_DIR.parent.parent / "backend"
_TEST_QUESTIONS = _EVAL_DIR.parent / "test_set" / "test_questions.json"
_RESULTS_FILE = _EVAL_DIR / "full_eval_results.json"
_REPORT_FILE = _EVAL_DIR / "full_eval_report.csv"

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
SEMANTIC_THRESHOLD = 0.70  # cosine similarity esigi — tunable

_NO_CONTEXT_MARKERS = [
    "bulunamadi",
    "bulunamadı",
    "belgelerimde bilgi",
    "bilgi bulunamad",
    "erisilemir",
    "erişilemir",
]


# ── Metrik hesaplama yardimcilari ─────────────────────────────────────────────

def _keyword_hit(text: str, keywords: list[str]) -> tuple[bool | None, float | None]:
    """Her anahtar kelimenin metinde gecip gecmedigini kontrol eder."""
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
    """
    Embed keywords ve text'i multilingual-e5-large ile karsilastir.
    Cosine similarity >= threshold ise semantic hit sayilir.
    Prefix yok — simetrik benzerlik icin daha uygun.
    """
    if not keywords:
        return None, None
    from rag.retriever import embed_texts

    keyword_text = "; ".join(keywords)
    # Cok uzun cevaplari kirp (model max 512 token)
    text_truncated = text[:1000]
    try:
        vecs = embed_texts([keyword_text, text_truncated])
        # Vektorler normalize edilmis — dot product = cosine similarity
        sim = float(np.dot(vecs[0], vecs[1]))
        return sim >= threshold, round(sim, 4)
    except Exception:
        return None, None


def _is_negative_correct(answer: str) -> bool:
    """Cevap_belgede_var=False sorularda sistemin 'bilgi yok' demesi beklenir."""
    answer_lower = answer.lower()
    # Turkce karakter normalize
    answer_lower = answer_lower.replace("ı", "i").replace("ş", "s").replace("ü", "u")
    return any(m in answer_lower for m in _NO_CONTEXT_MARKERS)


def _percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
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
        "n": len(values),
    }


# ── Ana degerlendirme dongusu ─────────────────────────────────────────────────

def run_evaluation(questions: list[dict], skip_llm: bool) -> list[dict]:
    from rag.retriever import preload, search

    print("Model ve index yukleniyor (warmup)...")
    preload()
    # Warmup: BM25 ilk cagri daha yavas olabilir
    try:
        search("test", top_k=1)
    except Exception:
        pass
    print("Hazir.\n")

    if not skip_llm:
        from rag.service import query  # noqa: F401 — import once, outside loop

    results: list[dict] = []
    total = len(questions)

    for i, item in enumerate(questions, 1):
        qid      = item["id"]
        soru     = item["soru"]
        zorluk   = item["zorluk"]
        kategori = item["kategori"]
        anahtar  = item.get("anahtar_bilgiler", [])
        belgede_var = item.get("cevap_belgede_var", True)

        print(f"[{i:2d}/{total}] (#{qid} {zorluk}) {soru[:65]}")

        rec: dict = {
            "id": qid,
            "zorluk": zorluk,
            "kategori": kategori,
            "soru": soru,
            "anahtar_bilgiler": anahtar,
            "cevap_belgede_var": belgede_var,
            "n_chunks_retrieved": 0,
            "retrieval_hit": None,
            "retrieval_hit_ratio": None,
            "answer_hit": None,
            "answer_hit_ratio": None,
            "answer_semantic_hit": None,
            "answer_semantic_score": None,
            "negative_correct": None,
            "retrieval_ms": None,
            "llm_ms": None,
            "total_ms": None,
            "answer_preview": "",
        }

        # ── Retrieval fazı ────────────────────────────────────────────────────
        chunks: list[dict] = []
        try:
            t0 = time.perf_counter()
            chunks = search(soru, top_k=5)
            ext_retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

            rec["n_chunks_retrieved"] = len(chunks)

            if skip_llm:
                rec["retrieval_ms"] = ext_retrieval_ms

            if anahtar and belgede_var and chunks:
                chunks_text = " ".join(c["text"] for c in chunks)
                hit, ratio = _keyword_hit(chunks_text, anahtar)
                rec["retrieval_hit"] = hit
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

        # ── Query fazı (LLM) ──────────────────────────────────────────────────
        try:
            from rag.service import query
            result = query(soru, bypass_cache=True, include_timing=True)
            answer = result.get("answer", "")

            rec["retrieval_ms"] = result.get("retrieval_ms")
            rec["llm_ms"]       = result.get("llm_ms")
            rec["total_ms"]     = result.get("total_ms")
            rec["answer_preview"] = answer[:150]

            if anahtar and belgede_var:
                hit, ratio = _keyword_hit(answer, anahtar)
                rec["answer_hit"]       = hit
                rec["answer_hit_ratio"] = ratio
                sem_hit, sem_score = _semantic_hit(answer, anahtar)
                rec["answer_semantic_hit"]   = sem_hit
                rec["answer_semantic_score"] = sem_score

            if not belgede_var:
                rec["negative_correct"] = _is_negative_correct(answer)

            llm_ms   = rec["llm_ms"]   or 0.0
            total_ms = rec["total_ms"] or 0.0
            ratio_str = f"{rec['answer_hit_ratio']:.0%}" if rec['answer_hit_ratio'] is not None else "n/a"
            sem_str   = f"{rec['answer_semantic_score']:.2f}" if rec['answer_semantic_score'] is not None else "n/a"
            print(
                f"       answer    : kw={rec['answer_hit']} ({ratio_str}) | "
                f"sem={rec['answer_semantic_hit']} ({sem_str}) | "
                f"ret={rec['retrieval_ms']:.0f}ms llm={llm_ms:.0f}ms total={total_ms:.0f}ms"
            )

        except Exception as exc:
            print(f"       [HATA query] {exc}")

        results.append(rec)
        if i < total:
            time.sleep(SLEEP_BETWEEN_QUERIES)

    return results


# ── Ozet hesaplama ────────────────────────────────────────────────────────────

def _hit_rate(items: list[dict], field: str) -> tuple[float | None, int, int]:
    valid = [r for r in items if r.get(field) is not None]
    if not valid:
        return None, 0, 0
    hits = sum(1 for r in valid if r[field] is True)
    return round(hits / len(valid) * 100, 1), hits, len(valid)


def compute_summary(results: list[dict], skip_llm: bool) -> dict:
    by_zorluk: dict[str, list[dict]] = {}
    for r in results:
        by_zorluk.setdefault(r["zorluk"], []).append(r)

    def timing_stats(items: list[dict], field: str) -> dict:
        vals = [r[field] for r in items if r.get(field) is not None]
        return _stats(vals)

    summary: dict = {
        "total": len(results),
        "retrieval": {
            "genel": _hit_rate(results, "retrieval_hit"),
            "by_zorluk": {z: _hit_rate(v, "retrieval_hit") for z, v in by_zorluk.items()},
        },
        "latency": {
            "retrieval_ms": timing_stats(results, "retrieval_ms"),
        },
    }

    if not skip_llm:
        neg = [r for r in results if not r["cevap_belgede_var"]]
        summary["answer"] = {
            "genel": _hit_rate(results, "answer_hit"),
            "by_zorluk": {z: _hit_rate(v, "answer_hit") for z, v in by_zorluk.items()},
        }
        summary["answer_semantic"] = {
            "genel": _hit_rate(results, "answer_semantic_hit"),
            "by_zorluk": {z: _hit_rate(v, "answer_semantic_hit") for z, v in by_zorluk.items()},
            "avg_score": round(
                sum(r["answer_semantic_score"] for r in results if r.get("answer_semantic_score") is not None)
                / max(1, sum(1 for r in results if r.get("answer_semantic_score") is not None)),
                4,
            ),
        }
        summary["negative_accuracy"] = _hit_rate(neg, "negative_correct")
        summary["latency"]["llm_ms"]   = timing_stats(results, "llm_ms")
        summary["latency"]["total_ms"] = timing_stats(results, "total_ms")
        summary["latency"]["total_ms_by_zorluk"] = {
            z: timing_stats(v, "total_ms") for z, v in by_zorluk.items()
        }

    return summary


# ── Konsol ozeti ──────────────────────────────────────────────────────────────

def print_summary(summary: dict, skip_llm: bool) -> None:
    W = 62
    print("\n" + "=" * W)
    print("RAG DEGERLENDIRME SONUCLARI")
    print("=" * W)

    # Retrieval
    print("\nRETRIEVAL KALITESI (keyword hit rate)")
    pct, hits, total = summary["retrieval"]["genel"]
    if pct is not None:
        print(f"  Genel          : {pct}% ({hits}/{total} soru tam hit)")
    for z, (p, h, t) in sorted(summary["retrieval"]["by_zorluk"].items()):
        if p is not None:
            print(f"  {z:<14} : {p}% ({h}/{t})")

    if not skip_llm:
        print("\nCEVAP KALITESI — Keyword (exact match)")
        pct, hits, total = summary["answer"]["genel"]
        if pct is not None:
            print(f"  Genel          : {pct}% ({hits}/{total} soru tam hit)")
        for z, (p, h, t) in sorted(summary["answer"]["by_zorluk"].items()):
            if p is not None:
                print(f"  {z:<14} : {p}% ({h}/{t})")

        print(f"\nCEVAP KALITESI — Semantic (cosine >= {SEMANTIC_THRESHOLD})")
        spct, shits, stotal = summary["answer_semantic"]["genel"]
        if spct is not None:
            avg_sc = summary["answer_semantic"]["avg_score"]
            print(f"  Genel          : {spct}% ({shits}/{stotal}) | ort. skor: {avg_sc:.4f}")
        for z, (p, h, t) in sorted(summary["answer_semantic"]["by_zorluk"].items()):
            if p is not None:
                print(f"  {z:<14} : {p}% ({h}/{t})")

        neg_pct, neg_hits, neg_total = summary["negative_accuracy"]
        if neg_pct is not None:
            print(f"\n  Negatif test   : {neg_pct}% ({neg_hits}/{neg_total})")

    print("\nLATENCY (ms)")
    print(f"  {'Metrik':<18} {'Ort':>7} {'Min':>7} {'Max':>7} {'P50':>7} {'P95':>7}  (n)")
    print("  " + "-" * 58)
    for key, label in [("retrieval_ms", "retrieval_ms"), ("llm_ms", "llm_ms"), ("total_ms", "total_ms")]:
        if key in summary["latency"]:
            s = summary["latency"][key]
            if s["n"] > 0:
                print(
                    f"  {label:<18} {s['avg']:>7.1f} {s['min']:>7.1f} "
                    f"{s['max']:>7.1f} {s['p50']:>7.1f} {s['p95']:>7.1f}  ({s['n']})"
                )

    if not skip_llm and "total_ms_by_zorluk" in summary["latency"]:
        parts = [
            f"{z}: {s['avg']:.0f}ms"
            for z, s in sorted(summary["latency"]["total_ms_by_zorluk"].items())
            if s["n"] > 0
        ]
        if parts:
            print("  total_ms by zorluk: " + " | ".join(parts))

    print("=" * W)


# ── Dosya ciktilari ───────────────────────────────────────────────────────────

def save_json(results: list[dict]) -> None:
    with open(_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nfull_eval_results.json kayit: {_RESULTS_FILE}")


def save_csv(results: list[dict]) -> None:
    fields = [
        "id", "zorluk", "kategori", "soru",
        "n_chunks_retrieved",
        "retrieval_hit", "retrieval_hit_ratio",
        "answer_hit", "answer_hit_ratio",
        "answer_semantic_hit", "answer_semantic_score",
        "negative_correct",
        "retrieval_ms", "llm_ms", "total_ms",
        "answer_preview",
    ]
    with open(_REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"full_eval_report.csv kayit    : {_REPORT_FILE}")


# ── Giris noktasi ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="UniAsistan RAG Degerlendirme")
    parser.add_argument("--limit",   type=int,   default=None,                      help="Ilk N soru (test icin)")
    parser.add_argument("--zorluk",  choices=["kolay", "orta", "zor"], default=None, help="Sadece bu zorluk seviyesi")
    parser.add_argument("--skip-llm", action="store_true",                           help="Sadece retrieval, LLM cagrisi yok")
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

    mode = "RETRIEVAL ONLY (--skip-llm)" if args.skip_llm else "TAM (Retrieval + LLM)"
    print("=" * 62)
    print(f"UniAsistan RAG Degerlendirme -- {mode}")
    print(f"Soru sayisi: {len(questions)}")
    if not args.skip_llm:
        est = len(questions) * (SLEEP_BETWEEN_QUERIES + 2.5) / 60
        print(f"Tahmini sure: ~{est:.0f} dakika")
    print("=" * 62)

    results  = run_evaluation(questions, skip_llm=args.skip_llm)
    summary  = compute_summary(results, skip_llm=args.skip_llm)

    save_json(results)
    save_csv(results)
    print_summary(summary, skip_llm=args.skip_llm)


if __name__ == "__main__":
    main()
