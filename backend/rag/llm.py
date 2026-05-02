"""
Gemini LLM client — google-genai SDK (API key tabanlı, Vertex AI gerektirmez).
"""

import logging
from typing import Optional

from google import genai

from app.core.config import settings

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    global _client
    if _client is not None:
        return _client

    if not settings.GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. "
            "backend/.env dosyasına GOOGLE_API_KEY=<api-key> ekle."
        )

    _client = genai.Client(api_key=settings.GOOGLE_API_KEY)
    logger.info("Gemini client initialised: model=%s", settings.GEMINI_MODEL)
    return _client


def generate(prompt: str) -> str:
    client = _get_client()
    try:
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        )
        return response.text or ""
    except Exception:
        logger.warning("Gemini response was blocked or empty")
        return ""


def generate_stream(prompt: str):
    """Yields text tokens via Gemini streaming."""
    client = _get_client()
    try:
        for chunk in client.models.generate_content_stream(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        ):
            if chunk.text:
                yield chunk.text
    except Exception as exc:
        logger.warning("Streaming failed (%s) — falling back to non-streaming", exc)
        full = generate(prompt)
        if not full:
            return
        words = full.split(" ")
        for i, word in enumerate(words):
            yield ("" if i == 0 else " ") + word
