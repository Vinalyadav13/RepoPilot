"""Tests for repository-scoped semantic retrieval service."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import (
    InvalidQuestionError,
    InvalidRepoIdError,
    RepoNotFoundError,
    RepoNotReadyError,
    RepoPilotError,
)
from app.db.repository import create_repository, mark_repository_ready, update_repository_fields
from app.db.sqlite import init_db
from app.services.chunker import CodeChunk
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStore

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[index] = 1.0
    return vec


def _diag_vec(i: int, j: int) -> list[float]:
    v = [0.0] * EMBEDDING_DIMENSION
    val = 1.0 / math.sqrt(2.0)
    v[i] = val
    v[j] = val
    return v


def _make_chunk(repo_id: str, idx: int, content: str, file_path: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=f"{repo_id}_c{idx}",
        repo_id=repo_id,
        file_path=file_path,
        language="python",
        symbol_name=f"fn_{idx}",
        symbol_type="function",
        start_line=10 + idx,
        end_line=20 + idx,
        chunk_index=idx,
        content=content,
    )


def _setup_env(tmp_path: Path, *, query_vec: list[float] | None = None, top_k: int = 8):
    settings = Settings(
        sqlite_db_path=str(tmp_path / "r.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
        top_k_results=top_k,
        max_cosine_distance=0.75,
    )
    init_db(settings.sqlite_db_path)
    store = VectorStore(settings.chroma_persist_dir)
    q_vec = query_vec or _unit_vec(0)

    class _FakeEmbedClient:
        def __init__(self) -> None:
            self.queries: list[str] = []
            self.models = self

        def embed_content(self, *, contents: list[str], **_kwargs) -> object:
            self.queries.extend(contents)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=q_vec) for _ in contents]
            )

    fake_model = _FakeEmbedClient()
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: fake_model,
    )
    service = RetrievalService(settings=settings, embedder=embedder, vector_store=store)
    return settings, store, service, fake_model


def test_retrieval_orders_by_distance_applies_threshold_and_isolates_repos(tmp_path: Path) -> None:
    settings, store, service, fake_model = _setup_env(tmp_path, query_vec=_unit_vec(0))
    try:
        create_repository(settings.sqlite_db_path, repo_id="repo_a", repo_url="https://github.com/o/a", owner="o", name="a")
        update_repository_fields(settings.sqlite_db_path, "repo_a", commit_sha=COMMIT_A)
        mark_repository_ready(settings.sqlite_db_path, "repo_a", file_count=1, chunk_count=3, skipped_file_count=0, file_tree_text="a.py")

        create_repository(settings.sqlite_db_path, repo_id="repo_b", repo_url="https://github.com/o/b", owner="o", name="b")
        update_repository_fields(settings.sqlite_db_path, "repo_b", commit_sha=COMMIT_B)
        mark_repository_ready(settings.sqlite_db_path, "repo_b", file_count=1, chunk_count=1, skipped_file_count=0, file_tree_text="b.py")

        # Repo A has exact match, 45-deg match, and orthogonal (above 0.75 distance threshold).
        store.upsert_chunks(
            "repo_a",
            [
                _make_chunk("repo_a", 0, "unrelated orthogonal", "ortho.py"),
                _make_chunk("repo_a", 1, "partial match", "partial.py"),
                _make_chunk("repo_a", 2, "best match", "best.py"),
            ],
            [_unit_vec(1), _diag_vec(0, 1), _unit_vec(0)],
        )
        # Repo B has an exact match that MUST NOT leak into repo_a results.
        store.upsert_chunks(
            "repo_b",
            [_make_chunk("repo_b", 0, "secret repo_b match", "other_repo.py")],
            [_unit_vec(0)],
        )

        result = service.retrieve("repo_a", "  Find best match?  ")
        assert fake_model.queries == ["Find best match?"]
        assert result.question == "Find best match?"
        assert [c.metadata["file_path"] for c in result.chunks] == ["best.py", "partial.py"]
        assert result.chunks[0].distance < result.chunks[1].distance
        assert result.chunks[0].similarity > result.chunks[1].similarity
        assert all(c.distance <= 0.75 for c in result.chunks)
        assert all(c.metadata["repo_id"] == "repo_a" for c in result.chunks)
    finally:
        store.close()


def test_empty_retrieval_returns_empty_list(tmp_path: Path) -> None:
    settings, store, service, _fake = _setup_env(tmp_path, query_vec=_unit_vec(0))
    try:
        create_repository(settings.sqlite_db_path, repo_id="empty1", repo_url="https://github.com/o/e", owner="o", name="e")
        update_repository_fields(settings.sqlite_db_path, "empty1", commit_sha=COMMIT_A)
        mark_repository_ready(settings.sqlite_db_path, "empty1", file_count=1, chunk_count=1, skipped_file_count=0, file_tree_text="e.py")

        # Only orthogonal vector -> filtered out by max_distance=0.75.
        store.upsert_chunks("empty1", [_make_chunk("empty1", 0, "far", "far.py")], [_unit_vec(5)])
        result = service.retrieve("empty1", "anything")
        assert result.chunks == []
    finally:
        store.close()


def test_missing_repo_not_ready_and_invalid_inputs(tmp_path: Path) -> None:
    settings, store, service, _fake = _setup_env(tmp_path)
    try:
        with pytest.raises(InvalidRepoIdError):
            service.retrieve("../evil", "hello")

        with pytest.raises(InvalidQuestionError):
            service.retrieve("repo_a", "   ")

        with pytest.raises(RepoNotFoundError):
            service.retrieve("missing_repo", "hello")

        create_repository(settings.sqlite_db_path, repo_id="pending1", repo_url="https://github.com/o/p", owner="o", name="p")
        with pytest.raises(RepoNotReadyError):
            service.retrieve("pending1", "hello")
    finally:
        store.close()


def test_vector_store_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, store, service, _fake = _setup_env(tmp_path)
    try:
        create_repository(settings.sqlite_db_path, repo_id="err1", repo_url="https://github.com/o/err", owner="o", name="err")
        update_repository_fields(settings.sqlite_db_path, "err1", commit_sha=COMMIT_A)
        mark_repository_ready(settings.sqlite_db_path, "err1", file_count=1, chunk_count=1, skipped_file_count=0, file_tree_text="e.py")

        def _boom(*_args, **_kwargs):
            raise RepoPilotError("Chroma failed", error_code="VECTOR_STORE_ERROR")

        monkeypatch.setattr(store, "query", _boom)
        with pytest.raises(RepoPilotError) as exc_info:
            service.retrieve("err1", "question?")
        assert exc_info.value.error_code == "VECTOR_STORE_ERROR"
    finally:
        store.close()
