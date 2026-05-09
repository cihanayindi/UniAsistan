"""
Lazy-loaded FAISS retriever.

The embedding model and FAISS index are loaded once on first query and kept
in memory for subsequent requests.  This avoids a ~30-second reload penalty
on every request while keeping the startup fast.
"""

import logging
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from .config import EMBEDDING_DEVICE, EMBEDDING_MODEL, FAISS_DIR, FETCH_K, SCORE_THRESHOLD, TOP_K

logger = logging.getLogger(__name__)

_embeddings: Optional[HuggingFaceEmbeddings] = None
_db: Optional[FAISS] = None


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


def preload() -> None:
    """Eagerly load the embedding model and FAISS index at startup."""
    try:
        _load()
    except Exception as exc:
        logger.warning("Preload failed (RAG unavailable): %s", exc)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the loaded model (reuses existing instance)."""
    _load()
    return _embeddings.embed_documents(texts)


def search(query: str, top_k: int = TOP_K, unit_filter: str | None = None) -> list[dict]:
    """
    Run semantic similarity search against the FAISS index.

    Returns a list of dicts:
        {"text": str, "metadata": dict}
    where text is the chunk content (with embedding prefix) and metadata
    contains the structured source fields from the offline pipeline.
    """
    db = _load()
    kwargs: dict = {"k": top_k, "fetch_k": FETCH_K}
    if unit_filter:
        kwargs["filter"] = {"unit_name": unit_filter}
    docs_and_scores = db.similarity_search_with_score("query: " + query, **kwargs)

    _log_retrieval(query, docs_and_scores)

    return [
        {"text": doc.page_content, "metadata": doc.metadata}
        for doc, score in docs_and_scores
        if score >= SCORE_THRESHOLD
    ]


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
