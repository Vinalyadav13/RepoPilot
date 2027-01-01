"""Typed application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Central configuration for RepoPilot backend."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # AI settings (validated strictly when LLM features run on Day 3)
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    # Optional GitHub token for higher API rate limits (5000 vs 60 req/hr)
    github_token: str | None = Field(default=None)

    # Storage paths
    sqlite_db_path: str = Field(default="./data/repopilot.db")
    chroma_persist_dir: str = Field(default="./data/chroma")
    temp_dir: str = Field(default="./data/tmp")

    # Safety & ingestion limits
    max_repo_size_mb: int = Field(default=25, ge=1, le=200)
    max_uncompressed_mb: int = Field(default=50, ge=1, le=500)
    max_files_per_repo: int = Field(default=500, ge=1, le=5000)
    max_file_size_kb: int = Field(default=200, ge=1, le=2048)
    github_timeout_seconds: float = Field(default=30.0, gt=0, le=120)

    # Embedding & vector settings (Gemini only)
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    embedding_output_dim: int = Field(default=768, ge=128, le=3072)
    embedding_batch_size: int = Field(default=4, ge=1, le=128)
    embedding_batch_delay_seconds: float = Field(default=5.0, ge=0.0, le=60.0)
    embedding_max_rpm: int = Field(default=60, ge=1, le=1000)
    embedding_max_tpm: int = Field(default=20000, ge=100, le=1000000)
    max_cosine_distance: float = Field(default=0.75, ge=0.0, le=2.0)

    # Chunking settings (Day 2)
    chunk_max_lines: int = Field(default=120, ge=20, le=400)
    chunk_window_lines: int = Field(default=100, ge=20, le=300)
    chunk_overlap_lines: int = Field(default=15, ge=0, le=100)

    # RAG & Gemini settings (Day 3)
    top_k_results: int = Field(default=8, ge=1, le=30)
    gemini_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)
    max_question_length: int = Field(default=2000, ge=10, le=8000)
    max_context_chars: int = Field(default=24000, ge=1000, le=100000)
    max_history_messages: int = Field(default=6, ge=0, le=20)
    max_history_chars: int = Field(default=4000, ge=200, le=16000)
    max_overview_context_chars: int = Field(default=20000, ge=1000, le=80000)
    max_overview_chunks: int = Field(default=10, ge=1, le=30)

    # Networking
    cors_origins: str = Field(default="http://localhost:5173")

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_repo_size_bytes(self) -> int:
        return self.max_repo_size_mb * 1024 * 1024

    @property
    def max_uncompressed_bytes(self) -> int:
        return self.max_uncompressed_mb * 1024 * 1024

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_kb * 1024

    @property
    def has_gemini_key(self) -> bool:
        val = self.gemini_api_key.strip()
        return bool(val) and val != "your_gemini_api_key_here"

    @property
    def active_embedding_model(self) -> str:
        return self.gemini_embedding_model.strip()

    @property
    def active_embedding_dim(self) -> int:
        return self.embedding_output_dim


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
