"""Repository-scoped semantic retrieval service."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import (
    InvalidQuestionError,
    InvalidRepoIdError,
    RepoNotFoundError,
    RepoNotReadyError,
)
from app.db.repository import get_repository_by_id
from app.services.embedder import Embedder, get_embedder
from app.services.vector_store import SearchResult, VectorStore

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_repo_id(repo_id: str) -> str:
    """Validate repository ID format before database or vector lookup."""
    cleaned = repo_id.strip()
    if not _REPO_ID_RE.match(cleaned):
        raise InvalidRepoIdError("Invalid repository ID format.")
    return cleaned


@dataclass(frozen=True)
class RetrievalResult:
    """Verified repository metadata paired with ranked ChromaDB search hits."""

    repository: dict[str, Any]
    question: str
    chunks: list[SearchResult]


class RetrievalService:
    """Retrieves relevant code chunks for a single ready repository."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder or get_embedder(self._settings)
        self._vector_store = vector_store or VectorStore(
            self._settings.chroma_persist_dir,
            embedding_model=self._settings.active_embedding_model,
            embedding_dim=self._settings.active_embedding_dim,
        )

    def retrieve(self, repo_id: str, question: str) -> RetrievalResult:
        """Validate repo/question, embed query, and search only that repo's vectors."""
        valid_repo_id = validate_repo_id(repo_id)

        cleaned_question = question.strip() if isinstance(question, str) else ""
        if not cleaned_question:
            raise InvalidQuestionError("Question cannot be empty.")
        if len(cleaned_question) > self._settings.max_question_length:
            raise InvalidQuestionError(
                f"Question exceeds maximum length of {self._settings.max_question_length} characters."
            )

        repo = get_repository_by_id(self._settings.sqlite_db_path, valid_repo_id)
        if repo is None:
            raise RepoNotFoundError("Repository not found.")

        status = repo.get("status")
        if status != "ready":
            raise RepoNotReadyError(
                f"Repository is not ready for questions (current status: {status})."
            )

        if not repo.get("commit_sha"):
            raise RepoNotReadyError(
                "Repository is missing pinned commit metadata. Please re-index."
            )

        query_embedding = self._embedder.embed_query(cleaned_question)
        chunks = self._vector_store.query(
            valid_repo_id,
            query_embedding,
            top_k=self._settings.top_k_results,
            max_distance=self._settings.max_cosine_distance,
        )
        # Defensive sort: lowest cosine distance = highest similarity.
        chunks.sort(key=lambda hit: hit.distance)

        return RetrievalResult(
            repository=repo,
            question=cleaned_question,
            chunks=chunks,
        )


def get_retrieval_service() -> RetrievalService:
    """FastAPI dependency returning RetrievalService bound to current settings."""
    return RetrievalService()
