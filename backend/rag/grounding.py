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

_SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')
_ENDS_WITH_PUNCT = re.compile(r'[.!?]$')


def _split_sentences(text: str, max_n: int = GROUNDING_MAX_SENTENCES) -> list[str]:
    parts = _SENTENCE_RE.split(text.strip())
    result = []
    for s in parts:
        s = s.strip()
        if len(s) < 20:
            continue
        if not _ENDS_WITH_PUNCT.search(s):
            continue
        result.append(s)
        if len(result) == max_n:
            break
    return result


def _chunk_preview(text: str, max_len: int = 110) -> str:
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
        seen_urls: set[str] = set()
        seen_sentences: set[str] = set()
        for i, sentence in enumerate(sentences):
            if sentence in seen_sentences:
                continue
            seen_sentences.add(sentence)

            best_idx = int(np.argmax(sims[i]))
            meta = chunks[best_idx].get("metadata", {})
            source_url = meta.get("source_url", "")

            if source_url and source_url in seen_urls:
                continue
            if source_url:
                seen_urls.add(source_url)

            result.append({
                "sentence": sentence,
                "source_url": source_url,
                "preview": _chunk_preview(chunks[best_idx]["text"]),
            })
        return result

    except Exception as exc:
        logger.warning("Grounding failed (non-fatal): %s", exc)
        return []
