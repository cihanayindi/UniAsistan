"""
Answer grounding: maps each sentence in the LLM answer to the most relevant
retrieved chunk. Enabled only when ENABLE_GROUNDING=true.

Uses the same embedding model as the retriever — no extra model loaded.
"""

import logging
import re

import numpy as np

from .config import GROUNDING_MAX_SENTENCES
from .retriever import embed_texts

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r'(?<=[.!?\n])\s+')


def _split_sentences(text: str, max_n: int = GROUNDING_MAX_SENTENCES) -> list[str]:
    parts = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()][:max_n]


def _chunk_preview(text: str, max_len: int = 150) -> str:
    # Strip e5 passage prefix if present
    stripped = text.strip()
    if stripped.lower().startswith("passage:"):
        stripped = stripped[len("passage:"):].strip()
    return stripped[:max_len]


def add_grounding(answer: str, chunks: list[dict]) -> list[dict]:
    """
    Returns a list of grounding entries for the first N sentences of `answer`.
    Each entry: { sentence, source_url, preview }
    Returns empty list on any error so callers are never interrupted.
    """
    if not answer or not chunks:
        logger.debug("Grounding skipped: answer=%s chunks=%d", bool(answer), len(chunks))
        return []

    sentences = _split_sentences(answer)
    if not sentences:
        return []

    logger.info("Grounding: %d sentence(s) × %d chunk(s)", len(sentences), len(chunks))

    try:
        chunk_texts = [c["text"] for c in chunks]
        all_texts = sentences + chunk_texts
        embeddings = embed_texts(all_texts)

        sent_embs = np.array(embeddings[: len(sentences)], dtype=np.float32)
        chunk_embs = np.array(embeddings[len(sentences) :], dtype=np.float32)

        # Embeddings are already normalized (normalize_embeddings=True in retriever)
        sims = sent_embs @ chunk_embs.T  # (n_sentences, n_chunks)

        result = []
        for i, sentence in enumerate(sentences):
            best_idx = int(np.argmax(sims[i]))
            meta = chunks[best_idx].get("metadata", {})
            result.append({
                "sentence": sentence,
                "source_url": meta.get("source_url", ""),
                "preview": _chunk_preview(chunks[best_idx]["text"]),
            })
        return result

    except Exception as exc:
        logger.warning("Grounding failed (non-fatal): %s", exc)
        return []
