from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Mutlak yol — CWD'den bağımsız çalışır (backend dışından import edilince de)
_ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    DATABASE_URL: str
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Phase 3 — RAG
    GOOGLE_API_KEY: str = ""       # AI Studio (artık kullanılmıyor)
    FAISS_INDEX_PATH: str = ""     # Leave empty to use default project path
    GEMINI_MODEL: str = "gemini-1.5-flash"

    # Vertex AI
    VERTEX_PROJECT: str = ""       # GCP project id
    VERTEX_LOCATION: str = "us-central1"

    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    # Demo koruma — 0 = sınırsız
    DEMO_QUERY_LIMIT: int = 0
    ADMIN_EMAIL: str = ""  # Bu email limit'ten muaf

    enable_grounding: bool = False
    grounding_max_sentences: int = 3

    model_config = SettingsConfigDict(env_file=str(_ENV_FILE))


settings = Settings()
