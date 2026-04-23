"""
Gemini LLM client — Vertex AI SDK.
Kimlik doğrulama GCP Application Default Credentials ile yapılır
(gcloud auth application-default login veya GOOGLE_APPLICATION_CREDENTIALS).
"""

import logging
from typing import Optional

import vertexai
from vertexai.generative_models import GenerativeModel

from app.core.config import settings

logger = logging.getLogger(__name__)

_model: Optional[GenerativeModel] = None


def _get_model() -> GenerativeModel:
    global _model
    if _model is not None:
        return _model

    if not settings.VERTEX_PROJECT:
        raise RuntimeError(
            "VERTEX_PROJECT is not set. "
            "backend/.env dosyasına VERTEX_PROJECT=<gcp-project-id> ekle."
        )

    vertexai.init(
        project=settings.VERTEX_PROJECT,
        location=settings.VERTEX_LOCATION,
    )
    _model = GenerativeModel(settings.GEMINI_MODEL)
    logger.info(
        "Vertex AI model initialised: %s (project=%s, location=%s)",
        settings.GEMINI_MODEL,
        settings.VERTEX_PROJECT,
        settings.VERTEX_LOCATION,
    )
    return _model


def generate(prompt: str) -> str:
    model = _get_model()
    try:
        response = model.generate_content(prompt)
        return response.text or ""
    except ValueError:
        logger.warning("Vertex AI response was blocked or empty")
        return ""


def generate_stream(prompt: str):
    """Yields text tokens via Vertex AI streaming."""
    model = _get_model()
    try:
        for chunk in model.generate_content(prompt, stream=True):
            try:
                if chunk.text:
                    yield chunk.text
            except (ValueError, AttributeError):
                pass
    except Exception as exc:
        logger.warning("Streaming failed (%s) — falling back to non-streaming", exc)
        full = generate(prompt)
        if not full:
            return
        words = full.split(" ")
        for i, word in enumerate(words):
            yield ("" if i == 0 else " ") + word
