"""
RAG runtime configuration.
All tuneable constants live here — nothing is hardcoded in the modules.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env so os.getenv picks up values set there
# (pydantic-settings reads .env into its own model but does NOT export to os.environ)
_ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(_ENV_FILE, override=False)

try:
    import torch
    _auto_device = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    _auto_device = "cpu"

# ── FAISS index location ──────────────────────────────────────────────────────
# Override via FAISS_INDEX_PATH env var; default: project root / rag / output / faiss
_default_faiss = (
    Path(__file__).resolve().parent.parent.parent / "rag" / "output" / "faiss"
)
FAISS_DIR: Path = Path(os.getenv("FAISS_INDEX_PATH", str(_default_faiss)))

# ── Embedding model ───────────────────────────────────────────────────────────
# Must match the model used when building the FAISS index (embed.py).
EMBEDDING_MODEL: str = "intfloat/multilingual-e5-large"
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", _auto_device)

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = 5          # number of chunks to retrieve per query
FETCH_K: int = 50       # candidate pool for FAISS (higher → better recall)
SCORE_THRESHOLD: float = 0.45  # min cosine similarity — chunks below this are discarded

# ── LLM ──────────────────────────────────────────────────────────────────────
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ── Grounding ─────────────────────────────────────────────────────────────────
# Set ENABLE_GROUNDING=true to enable sentence→source mapping post-processing.
ENABLE_GROUNDING: bool = os.getenv("ENABLE_GROUNDING", "false").lower() == "true"
GROUNDING_MAX_SENTENCES: int = 3
