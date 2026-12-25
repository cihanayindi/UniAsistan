"""
RAG query service — public API for the backend.

The messages endpoint calls only this function.  All retrieval, prompt
construction, and LLM interaction is encapsulated here.
"""

import logging
import re
import time
from collections import OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path

from . import food_service, llm, prompt_builder, retriever
from .config import TOP_K
from .grounding import add_grounding
from app.core.config import settings

logger = logging.getLogger(__name__)

# ── Structured query logger (separate file) ───────────────────────────────────
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)

_qlogger = logging.getLogger("rag.queries")
if not _qlogger.handlers:
    _qlogger.setLevel(logging.DEBUG)
    _qlogger.propagate = False
    _fh = logging.FileHandler(_LOG_DIR / "rag_queries.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(message)s"))
    _qlogger.addHandler(_fh)

# ── Fallback answers ──────────────────────────────────────────────────────────
_FALLBACK_ANSWER = (
    "Üzgünüm, şu anda bilgi tabanına erişilemiyor. "
    "Lütfen daha sonra tekrar deneyin."
)
_NO_CONTEXT_ANSWER = (
    "Bu konu hakkında güncel belgelerimde bilgi bulunamadı. "
    "Lütfen üniversitenin ilgili birimiyle iletişime geçin."
)

# ── Small-talk bypass ─────────────────────────────────────────────────────────
_SMALL_TALK_PATTERNS = {
    "merhaba", "merhabalar", "selam", "selamlar", "hey", "hi", "hello",
    "nasılsın", "nasılsınız", "nasıl gidiyor", "naber", "ne haber",
    "teşekkür", "teşekkürler", "teşekkür ederim", "teşekkür ederiz",
    "sağol", "sağolun", "sağ ol", "eyvallah",
    "tamam", "peki", "anladım", "anladık", "harika", "süper", "güzel",
    "iyi günler", "günaydın", "tünaydın", "iyi akşamlar", "iyi geceler",
    "görüşürüz", "görüşmek üzere", "hoşça kal", "hoşçakal", "bay bay",
    "bye", "bb",
}

_SMALL_TALK_RESPONSE = (
    "Merhaba! Ben UniAsistan'ım, Adnan Menderes Üniversitesi belgeleriyle çalışan, resmi olmayan bir yapay zeka asistanıyım. "
    "Üniversite yönetmelikleri, akademik takvim, fakülteler, bölümler ve diğer "
    "üniversite birimleri hakkındaki sorularınızı yanıtlamaktan memnuniyet duyarım. "
    "Size nasıl yardımcı olabilirim?"
)


def _is_small_talk(text: str) -> bool:
    normalized = text.lower().strip().rstrip("!?. ")
    return normalized in _SMALL_TALK_PATTERNS


# ── Abbreviation expansion ───────────────────────────────────────────────────
_ABBR: dict[str, str] = {
    "çap":  "çift anadal programı",
    "yap":  "yandal programı",
    "dgs":  "dikey geçiş sınavı",
    "ösym": "öğrenci seçme ve yerleştirme merkezi",
    "yök":  "yükseköğretim kurulu",
    "yks":  "yükseköğretim kurumları sınavı",
    "aöf":  "açıköğretim fakültesi",
    "sks":  "sağlık kültür spor",
    "bap":  "bilimsel araştırma projeleri",
    "kyk":  "kredi yurtlar kurumu",
    "agno": "ağırlıklı genel not ortalaması",
    "gno":  "genel not ortalaması",
    "öbs":  "öğrenci bilgi sistemi",
    "obs":  "öğrenci bilgi sistemi",
}

# Regex: kelime sınırlarına dikkat, büyük/küçük harf bağımsız
_ABBR_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in _ABBR) + r')\b',
    flags=re.IGNORECASE,
)


def _expand_abbreviations(text: str) -> str:
    return _ABBR_PATTERN.sub(lambda m: _ABBR[m.group(0).lower()], text)


# ── Food menu intent ──────────────────────────────────────────────────────────
_FOOD_KEYWORDS = frozenset({
    "yemek", "yemekte", "yemegi", "yemeginde",
    "yemekhane", "yemekhanede", "tabldot",
    "menu", "menude", "hafta",
})

_FOOD_SOURCES_BASE = {"items": [{
    "unit_name": "ADÜ Yemekhane",
    "link_text": "Yemek Listesi",
    "document_context": "Haftalık yemek menüsü",
    "source_url": "https://www.adu.edu.tr/tr/yemek-listesi",
}]}


def _is_food_query(text: str) -> bool:
    normalized = _normalize(text)
    return any(kw in normalized for kw in _FOOD_KEYWORDS)


def _answer_food_query(question: str) -> tuple[str, dict]:
    """Returns (answer_text, sources_dict) for food queries."""
    normalized = _normalize(question)

    if "hafta" in normalized:
        menu = food_service.get_menu()
        if menu:
            answer = "Bu haftanın yemek menüsü:"
            sources = {**_FOOD_SOURCES_BASE, "food_menu": {"type": "weekly", "entries": menu}}
        else:
            answer = (
                "Bu haftanın yemek listesi bulunamadı. "
                "https://www.adu.edu.tr/tr/yemek-listesi adresini kontrol edebilirsiniz."
            )
            sources = _FOOD_SOURCES_BASE
        return answer, sources

    iso_date = food_service.resolve_date(normalized)
    target = iso_date or date.today().isoformat()
    entry = food_service.get_menu_for_date(target)
    if entry:
        answer = f"{entry['day_name']} ({entry['date']}) yemek menüsü:"
        sources = {**_FOOD_SOURCES_BASE, "food_menu": {"type": "daily", "entries": [entry]}}
    else:
        answer = (
            "Bu tarihe ait yemek listesi bulunamadı. "
            "https://www.adu.edu.tr/tr/yemek-listesi adresini kontrol edebilirsiniz."
        )
        sources = _FOOD_SOURCES_BASE
    return answer, sources


# ── In-memory LRU cache (query() only) ───────────────────────────────────────
_CACHE_MAX = 200
_cache: OrderedDict[tuple, dict] = OrderedDict()

_TR_MAP = str.maketrans('ığüşöç', 'igusoc')


def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(_TR_MAP)           # ı→i, ğ→g, ü→u, ş→s, ö→o, ç→c
    text = re.sub(r'[^\w\s]', '', text)     # noktalama kaldır
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _cache_key(question: str, unit_filter: str | None) -> tuple:
    return (_normalize(question), unit_filter)

_SEP = "=" * 80
_DIV = "-" * 80


def _log_query(
    question: str,
    chunks: list[dict],
    answer: str,
    retrieval_ms: float,
    llm_ms: float,
) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        _SEP,
        f"[{ts}]  QUERY",
        f"  Soru       : {question}",
        f"  Retrieval  : {retrieval_ms:.1f} ms  ({len(chunks)} chunk)",
        f"  LLM        : {llm_ms:.1f} ms",
        _DIV,
        "  CHUNKS:",
    ]
    for i, c in enumerate(chunks, 1):
        m = c.get("metadata", {})
        unit = m.get("unit_name", "?")
        utype = m.get("doc_type", m.get("unit_type", "?"))
        idx = m.get("chunk_index", "?")
        preview = c.get("text", "").replace("\n", " ").strip()[:120]
        lines.append(f"    [{i}] [{utype} | {unit}] (chunk {idx})")
        lines.append(f"        {preview}")
    lines += [
        _DIV,
        "  LLM YANITI:",
        *[f"    {ln}" for ln in answer.splitlines()],
        _SEP,
        "",
    ]
    _qlogger.info("\n".join(lines))


# ── Public API ────────────────────────────────────────────────────────────────

def query_stream(question: str, unit_filter: str | None = None, bypass_cache: bool = False):
    """
    Retrieves context and returns (sources_dict, token_iterator).
    The token_iterator is a wrapper that measures LLM time and logs on completion.
    Returns (None, None) when no context is found or retrieval fails.
    """
    if _is_small_talk(question):
        logger.info("Small-talk detected, bypassing RAG: %s", question)
        response = _SMALL_TALK_RESPONSE

        def _static_stream():
            yield response

        return None, _static_stream()

    if _is_food_query(question):
        logger.info("Food query detected, bypassing RAG: %s", question)
        answer, food_sources = _answer_food_query(question)

        def _food_stream():
            yield answer

        return food_sources, _food_stream()

    key = _cache_key(question, unit_filter)
    if not bypass_cache and key in _cache:
        _cache.move_to_end(key)
        cached = _cache[key]
        logger.info("Cache hit (stream): %s", question[:60])

        def _cached_stream():
            yield cached["answer"]

        return cached["sources"], _cached_stream()

    t0 = time.perf_counter()
    try:
        chunks = retriever.search(_expand_abbreviations(question).lower(), top_k=TOP_K, unit_filter=unit_filter)
    except Exception as exc:
        logger.error("Retriever error: %s", exc)
        return None, None
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not chunks:
        logger.info("No chunks found for: %s", question)
        return None, None

    prompt = prompt_builder.build_prompt(question, chunks)
    sources = prompt_builder.build_sources(chunks)

    def _timed_stream():
        full_text = ""
        completed = False
        t1 = time.perf_counter()
        try:
            for token in llm.generate_stream(prompt):
                full_text += token
                yield token
            completed = True
        finally:
            llm_ms = (time.perf_counter() - t1) * 1000
            _log_query(question, chunks, full_text or "(boş)", retrieval_ms, llm_ms)
            if completed and full_text and full_text not in (_FALLBACK_ANSWER, _NO_CONTEXT_ANSWER):
                logger.info("ENABLE_GROUNDING=%s (stream)", settings.enable_grounding)
                if settings.enable_grounding:
                    grounding = add_grounding(full_text, chunks)
                    logger.info("Grounding result (stream): %d item(s)", len(grounding))
                    if grounding:
                        sources["grounding"] = grounding
                if len(_cache) >= _CACHE_MAX:
                    _cache.popitem(last=False)
                _cache[key] = {"answer": full_text, "sources": sources}
                _cache.move_to_end(key)

    return sources, _timed_stream()


def query(
    question: str,
    unit_filter: str | None = None,
    bypass_cache: bool = False,
    include_timing: bool = False,
) -> dict:
    """
    Run the full RAG pipeline for a user question.

    Returns:
        {
            "answer": str,
            "sources": dict | None,
            # only when include_timing=True:
            "retrieval_ms": float,
            "llm_ms": float,
            "total_ms": float,
        }
    """
    if _is_small_talk(question):
        logger.info("Small-talk detected, bypassing RAG: %s", question)
        return {"answer": _SMALL_TALK_RESPONSE, "sources": None}

    if _is_food_query(question):
        logger.info("Food query detected, bypassing RAG: %s", question)
        answer, food_sources = _answer_food_query(question)
        return {"answer": answer, "sources": food_sources}

    key = _cache_key(question, unit_filter)
    if not bypass_cache and key in _cache:
        _cache.move_to_end(key)
        logger.info("Cache hit: %s", question[:60])
        return _cache[key]

    t0 = time.perf_counter()
    try:
        chunks = retriever.search(_expand_abbreviations(question).lower(), top_k=TOP_K, unit_filter=unit_filter)
    except RuntimeError as exc:
        logger.error("Retriever error: %s", exc)
        return {"answer": _FALLBACK_ANSWER, "sources": None}
    except Exception as exc:
        logger.exception("Unexpected retriever error: %s", exc)
        return {"answer": _FALLBACK_ANSWER, "sources": None}
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not chunks:
        result = {"answer": _NO_CONTEXT_ANSWER, "sources": None}
        if include_timing:
            result["retrieval_ms"] = round(retrieval_ms, 2)
            result["llm_ms"] = 0.0
            result["total_ms"] = round(retrieval_ms, 2)
        return result

    prompt = prompt_builder.build_prompt(question, chunks)

    t1 = time.perf_counter()
    try:
        answer = llm.generate(prompt)
    except RuntimeError as exc:
        logger.error("LLM error: %s", exc)
        return {"answer": _FALLBACK_ANSWER, "sources": None}
    except Exception as exc:
        logger.exception("Unexpected LLM error: %s", exc)
        return {"answer": _FALLBACK_ANSWER, "sources": None}
    llm_ms = (time.perf_counter() - t1) * 1000

    if not answer:
        answer = _NO_CONTEXT_ANSWER

    sources = prompt_builder.build_sources(chunks)
    _log_query(question, chunks, answer, retrieval_ms, llm_ms)

    logger.info("ENABLE_GROUNDING=%s", settings.enable_grounding)
    if settings.enable_grounding and answer not in (_FALLBACK_ANSWER, _NO_CONTEXT_ANSWER):
        grounding = add_grounding(answer, chunks)
        logger.info("Grounding result: %d item(s)", len(grounding))
        if grounding:
            sources["grounding"] = grounding

    result = {"answer": answer, "sources": sources}
    if include_timing:
        result["retrieval_ms"] = round(retrieval_ms, 2)
        result["llm_ms"] = round(llm_ms, 2)
        result["total_ms"] = round(retrieval_ms + llm_ms, 2)
    if answer not in (_FALLBACK_ANSWER, _NO_CONTEXT_ANSWER) and sources:
        if len(_cache) >= _CACHE_MAX:
            _cache.popitem(last=False)
        _cache[key] = result
        _cache.move_to_end(key)
    return result
