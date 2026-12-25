"""Conversation persistence, history retrieval, and bounded continuity service."""

from __future__ import annotations

import re
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import (
    InvalidMessageIdError,
    MessageNotFoundError,
    RepoNotFoundError,
)
from app.db.repository import (
    get_message_by_id,
    get_recent_session_messages,
    get_repository_by_id,
    list_messages_for_repo,
    save_conversation_exchange,
)
from app.models.schemas import (
    AskQuestionResponse,
    CitationResponse,
    MessageHistoryResponse,
    MessageResponse,
)
from app.services.rag_service import RAGService, validate_session_id
from app.services.retrieval import validate_repo_id

_MESSAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_message_id(message_id: str) -> str:
    """Validate message ID format before querying SQLite."""
    cleaned = message_id.strip()
    if not _MESSAGE_ID_RE.match(cleaned):
        raise InvalidMessageIdError("Invalid message ID format.")
    return cleaned


def _db_citation_to_schema(repo_id: str, row: dict[str, Any]) -> CitationResponse:
    return CitationResponse(
        source_id=row["citation_id"],
        repository_id=repo_id,
        file_path=row["file_path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        language=row.get("language") or "text",
        symbol_name=row.get("symbol_name"),
        distance=row.get("distance"),
        similarity=row.get("score"),
        url=row["github_url"],
        snippet=row.get("snippet"),
    )


def _db_message_to_schema(repo_id: str, row: dict[str, Any]) -> MessageResponse:
    citations = [_db_citation_to_schema(repo_id, c) for c in row.get("citations", [])]
    return MessageResponse(
        id=row["id"],
        repository_id=row["repo_id"],
        session_id=row.get("session_id") or "default",
        role=row["role"],
        content=row["content"],
        commit_sha=row.get("commit_sha"),
        grounded=row.get("grounded"),
        model=row.get("model"),
        created_at=row["created_at"],
        citations=citations,
    )


class ConversationService:
    """Coordinates RAG calls with transactional SQLite conversation storage."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        rag_service: RAGService | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._rag_service = rag_service or RAGService(settings=self._settings)

    def ask_and_persist(
        self,
        repo_id: str,
        question: str,
        *,
        session_id: str = "default",
    ) -> AskQuestionResponse:
        """Answer a question with bounded session continuity and atomically save exchange.

        If retrieval or Gemini generation fails, nothing is written to SQLite.
        """
        valid_repo_id = validate_repo_id(repo_id)
        valid_session_id = validate_session_id(session_id)
        db_path = self._settings.sqlite_db_path

        repo = get_repository_by_id(db_path, valid_repo_id)
        history_messages: list[dict[str, Any]] = []
        if repo is not None and repo.get("status") == "ready":
            history_messages = get_recent_session_messages(
                db_path,
                valid_repo_id,
                valid_session_id,
                max_messages=self._settings.max_history_messages,
            )

        # Runs validation, retrieval, Gemini call, and citation verification.
        # Exceptions bubble out cleanly before any DB write happens.
        response = self._rag_service.answer_question(
            valid_repo_id,
            question,
            session_id=valid_session_id,
            history_messages=history_messages,
        )

        # Refresh commit SHA from repo row (if available in SQLite).
        commit_sha = repo.get("commit_sha") if repo is not None else None
        user_msg_id, assistant_msg_id = save_conversation_exchange(
            db_path,
            repo_id=response.repository_id,
            session_id=valid_session_id,
            commit_sha=commit_sha,
            question=response.question,
            answer=response.answer,
            citations=[c.model_dump() for c in response.citations],
            grounded=response.grounded,
            model=response.model,
        )
        return response.model_copy(
            update={
                "session_id": valid_session_id,
                "user_message_id": user_msg_id,
                "assistant_message_id": assistant_msg_id,
            }
        )

    def get_history(
        self,
        repo_id: str,
        *,
        session_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> MessageHistoryResponse:
        """Return chronological conversation history strictly for one repository."""
        valid_repo_id = validate_repo_id(repo_id)
        valid_session_id = validate_session_id(session_id) if session_id is not None else None
        db_path = self._settings.sqlite_db_path

        if get_repository_by_id(db_path, valid_repo_id) is None:
            raise RepoNotFoundError("Repository not found.")

        rows, total = list_messages_for_repo(
            db_path,
            valid_repo_id,
            session_id=valid_session_id,
            limit=limit,
            offset=offset,
        )
        return MessageHistoryResponse(
            repository_id=valid_repo_id,
            session_id=valid_session_id,
            messages=[_db_message_to_schema(valid_repo_id, row) for row in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_message(self, repo_id: str, message_id: str) -> MessageResponse:
        """Retrieve a single message only if it belongs to repo_id."""
        valid_repo_id = validate_repo_id(repo_id)
        valid_message_id = validate_message_id(message_id)
        db_path = self._settings.sqlite_db_path

        if get_repository_by_id(db_path, valid_repo_id) is None:
            raise RepoNotFoundError("Repository not found.")

        row = get_message_by_id(db_path, valid_repo_id, valid_message_id)
        if row is None:
            raise MessageNotFoundError("Message not found for this repository.")
        return _db_message_to_schema(valid_repo_id, row)
