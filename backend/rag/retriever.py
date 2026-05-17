"""
Lazy-loaded FAISS + BM25 hybrid retriever (Reciprocal Rank Fusion).

Embedding model and FAISS index are loaded once on first query and kept
in memory for subsequent requests.  BM25 index is built from the same
chunks JSONL at first query (adds ~1-2s startup, ~50MB RAM).
"""

import json
import logging
import re
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from .config import EMBEDDING_DEVICE, EMBEDDING_MODEL, FAISS_DIR, FETCH_K, SCORE_THRESHOLD, TOP_K

logger = logging.getLogger(__name__)

_embeddings: Optional[HuggingFaceEmbeddings] = None
_db: Optional[FAISS] = None
_bm25: Optional[BM25Okapi] = None
_bm25_corpus: Optional[list[dict]] = None


def _load() -> FAISS:
    """Load embedding model and FAISS index (idempotent)."""
    global _embeddings, _db

    if _db is not None:
        return _db

    if not FAISS_DIR.exists():
        raise RuntimeError(
            f"FAISS index not found at '{FAISS_DIR}'. "
            "Run the offline pipeline first: cd rag/pipeline && python run_pipeline.py"
        )

    logger.info("Loading embedding model: %s (device=%s)", EMBEDDING_MODEL, EMBEDDING_DEVICE)
    _embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("Loading FAISS index from: %s", FAISS_DIR)
    _db = FAISS.load_local(
        str(FAISS_DIR),
        _embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("FAISS index ready")
    return _db


def _load_bm25() -> None:
    """Build BM25 index from chunks JSONL (idempotent)."""
    global _bm25, _bm25_corpus

    chunks_path = FAISS_DIR.parent / "chunks" / "university_chunks.jsonl"
    if not chunks_path.exists():
        logger.warning("BM25 chunks file not found at '%s' — BM25 disabled", chunks_path)
        return

    logger.info("Building BM25 index from: %s", chunks_path)
    with open(chunks_path, encoding="utf-8") as f:
        _bm25_corpus = [json.loads(line) for line in f]

    tokenized = [_tokenize_tr(c.get("text_display") or c["text"]) for c in _bm25_corpus]
    _bm25 = BM25Okapi(tokenized)
    logger.info("BM25 index ready: %d chunks", len(_bm25_corpus))


def _tokenize_tr(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def _chunk_uid(meta: dict) -> str:
    return f"{meta.get('file_name', '')}_{meta.get('chunk_index', 0)}"


def _rrf_merge(
    faiss_chunks: list[dict],
    bm25_chunks: list[dict],
    top_k: int,
    k: int = 60,
) -> list[dict]:
    """Reciprocal Rank Fusion: combine FAISS and BM25 ranked lists."""
    scores: dict[str, float] = {}
    id_to_chunk: dict[str, dict] = {}

    for rank, chunk in enumerate(faiss_chunks):
        uid = _chunk_uid(chunk["metadata"])
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank + 1)
        id_to_chunk[uid] = chunk

    for rank, chunk in enumerate(bm25_chunks):
        uid = _chunk_uid(chunk["metadata"])
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank + 1)
        if uid not in id_to_chunk:
            id_to_chunk[uid] = chunk

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [id_to_chunk[uid] for uid in sorted_ids[:top_k]]


def preload() -> None:
    """Eagerly load the embedding model, FAISS index, and BM25 index at startup."""
    try:
        _load()
        _load_bm25()
    except Exception as exc:
        logger.warning("Preload failed (RAG unavailable): %s", exc)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the loaded model (reuses existing instance)."""
    _load()
    return _embeddings.embed_documents(texts)


def search(query: str, top_k: int = TOP_K, unit_filter: str | None = None) -> list[dict]:
    """
    Hybrid FAISS + BM25 search with Reciprocal Rank Fusion.

    Returns a list of dicts:
        {"text": str, "metadata": dict}
    """
    db = _load()
    if _bm25 is None:
        _load_bm25()

    # FAISS: fetch wide candidate pool, filter by score threshold
    faiss_kwargs: dict = {"k": FETCH_K}
    if unit_filter:
        faiss_kwargs["filter"] = {"unit_name": unit_filter}
    docs_and_scores = db.similarity_search_with_score("query: " + query, **faiss_kwargs)
    _log_retrieval(query, docs_and_scores)
    faiss_chunks = [
        {"text": doc.page_content, "metadata": doc.metadata}
        for doc, score in docs_and_scores
        if score >= SCORE_THRESHOLD
    ]

    # BM25: skip if index unavailable or all scores are zero
    bm25_chunks: list[dict] = []
    if _bm25 is not None and _bm25_corpus is not None:
        tokens = _tokenize_tr(query)
        bm25_scores = _bm25.get_scores(tokens)
        bm25_top_indices = bm25_scores.argsort()[::-1][:FETCH_K]
        for i in bm25_top_indices:
            if bm25_scores[i] <= 0:
                break
            c = _bm25_corpus[i]
            if unit_filter and c["metadata"].get("unit_name") != unit_filter:
                continue
            bm25_chunks.append({"text": c["text"], "metadata": c["metadata"]})

    # If BM25 is unavailable, fall back to FAISS-only result (capped at top_k)
    if not bm25_chunks:
        return faiss_chunks[:top_k]

    return _rrf_merge(faiss_chunks, bm25_chunks, top_k=top_k)


def _log_retrieval(query: str, docs_and_scores: list) -> None:
    lines = [f"[RETRIEVAL] query='{query}' | {len(docs_and_scores)} chunk(s)"]
    for i, (doc, score) in enumerate(docs_and_scores, 1):
        m = doc.metadata
        doc_type  = m.get("doc_type", m.get("unit_type", "?"))
        unit_name = m.get("unit_name", "?")
        chunk_idx = m.get("chunk_index", "?")
        preview   = doc.page_content.replace("\n", " ").strip()[:120]
        lines.append(
            f"  [{i}] score={score:.4f} | {doc_type} | {unit_name} | chunk {chunk_idx}"
        )
        lines.append(f"       {preview}")
    logger.info("\n".join(lines))
