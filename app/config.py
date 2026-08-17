"""
Central configuration. Every other module imports `settings` from here —
nothing else should read os.environ directly.

Reads backend/.env automatically via pydantic-settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/  (config.py -> app/ -> backend/)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------- Groq LLM ----------------
    groq_api_key: str = Field(..., description="Groq API key")
    groq_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # ---------------- Embeddings ----------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"

    # ---------------- Chunking ----------------
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # ---------------- Retrieval ----------------
    retriever_k: int = 5
    retriever_fetch_k: int = 20

    # ---------------- Vector store ----------------
    vector_backend: Literal["chroma", "qdrant"] = "chroma"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    collection_name: str = "rag_docs"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    # ---------------- Paths ----------------
    upload_dir: Path = BASE_DIR / "data" / "uploads"

    # ---------------- Server ----------------
    cors_origins: str = "http://localhost:5173"

    # ---------------- Derived / validation ----------------
    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_smaller_than_chunk(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 1000)
        if v >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        """Create the local data folders if they don't exist yet."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.vector_backend == "chroma":
            self.chroma_dir.mkdir(parents=True, exist_ok=True)

    def validate_backend(self) -> None:
        if self.vector_backend == "qdrant" and not self.qdrant_url:
            raise ValueError("VECTOR_BACKEND=qdrant requires QDRANT_URL to be set")


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is parsed once per process."""
    s = Settings()
    s.validate_backend()
    s.ensure_dirs()
    return s


settings = get_settings()


if __name__ == "__main__":
    # Quick sanity check:  python -m app.config
    print(f"model        : {settings.groq_model}")
    print(f"embeddings   : {settings.embedding_model} on {settings.embedding_device}")
    print(f"backend      : {settings.vector_backend}")
    print(f"chroma dir   : {settings.chroma_dir}")
    print(f"key loaded   : {'yes' if settings.groq_api_key.startswith('gsk_') else 'NO'}")