"""Tests for OverviewService caching, commit invalidation, validation, and errors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import (
    GeminiRateLimitError,
    GeminiServiceError,
    OverviewNotFoundError,
    RepoNotFoundError,
    RepoNotReadyError,
)
from app.db.repository import (
    create_repository,
    get_repository_by_id,
    mark_repository_ready,
    save_repository_overview,
    update_repository_fields,
)
from app.db.sqlite import init_db
from app.services.chunker import CodeChunk
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.overview_service import OverviewService
from app.services.vector_store import VectorStore

SHA_V1 = "1" * 40
SHA_V2 = "2" * 40


def _valid_overview_json(*, sufficient: bool = True, fenced: bool = False) -> str:
    payload = {
        "purpose": "Validates Python data structures against declarative schemas.",
        "primary_languages": ["Python"],
        "important_directories": ["schema/ - core validation module"],
        "key_components": [
            {
                "name": "Schema",
                "type": "class",
                "responsibility": "Performs schema validation.",
                "file_path": "schema/__init__.py",
            }
        ],
        "architecture": "Single-module library with validation classes and tests.",
        "implementation_details": ["Uses recursive validation methods."],
        "notable_dependencies": [],
        "context_sufficient": sufficient,
    }
    text = json.dumps(payload)
    return f"```json\n{text}\n```" if fenced else text


class _FakeEmbedClient:
    def __init__(self) -> None:
        self.models = self

    def embed_content(self, *, contents: list[str], **_kwargs) -> object:
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1))
                for _ in contents
            ]
        )


class _FakeGemini:
    def __init__(self, outcomes: list[str | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.model_name = "gemini-3.5-flash-lite"
        self.calls: list[dict] = []

    def generate_response(
        self,
        *,
        system_instruction: str,
        question: str,
        context: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1500,
    ) -> str:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "question": question,
                "context": context,
            }
        )
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _setup(tmp_path: Path, gemini_outcomes: list[str | Exception]):
    settings = Settings(
        sqlite_db_path=str(tmp_path / "ov.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
    )
    init_db(settings.sqlite_db_path)
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    gemini = _FakeGemini(gemini_outcomes)
    service = OverviewService(
        settings=settings,
        embedder=embedder,
        vector_store=store,
        gemini_service=gemini,
    )
    return settings, store, gemini, service


def _seed_repo(
    settings: Settings,
    store: VectorStore,
    repo_id: str = "ov1",
    *,
    commit_sha: str = SHA_V1,
    file_tree_text: str = "README.md\nschema/__init__.py",
    with_chunk: bool = True,
) -> None:
    create_repository(
        settings.sqlite_db_path,
        repo_id=repo_id,
        repo_url=f"https://github.com/keleshev/{repo_id}",
        owner="keleshev",
        name=repo_id,
    )
    update_repository_fields(
        settings.sqlite_db_path,
        repo_id,
        default_branch="main",
        commit_sha=commit_sha,
        description="Schema validation library",
        primary_language="Python",
    )
    mark_repository_ready(
        settings.sqlite_db_path,
        repo_id,
        file_count=2,
        chunk_count=1 if with_chunk else 0,
        skipped_file_count=0,
        file_tree_text=file_tree_text,
    )
    if with_chunk:
        store.upsert_chunks(
            repo_id,
            [
                CodeChunk(
                    chunk_id=f"{repo_id}_c0",
                    repo_id=repo_id,
                    file_path="schema/__init__.py",
                    language="python",
                    symbol_name="Schema",
                    symbol_type="class",
                    start_line=1,
                    end_line=20,
                    chunk_index=0,
                    content="class Schema:\n    pass",
                )
            ],
            [[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)],
        )


def test_generate_cache_and_commit_invalidation(tmp_path: Path) -> None:
    settings, store, gemini, service = _setup(
        tmp_path,
        [
            _valid_overview_json(fenced=True),
            _valid_overview_json(fenced=False),
        ],
    )
    try:
        _seed_repo(settings, store, commit_sha=SHA_V1)

        # Before generation, GET returns 404 without calling Gemini.
        with pytest.raises(OverviewNotFoundError):
            service.get_saved_overview("ov1")
        assert gemini.calls == []

        # Generate overview (parses fenced JSON, stores in SQLite).
        created = service.generate_overview("ov1")
        assert created.cached is False
        assert created.commit_sha == SHA_V1
        assert created.repository_name == "keleshev/ov1"
        assert created.context_sufficient is True
        assert len(gemini.calls) == 1
        ctx = gemini.calls[0]["context"]
        assert "Schema validation library" in ctx
        assert "schema/__init__.py" in ctx
        assert "class Schema:" in ctx
        assert "<untrusted_repo_code>" in ctx

        # Second POST returns cached overview with zero extra Gemini calls.
        again = service.generate_overview("ov1")
        assert again.cached is True
        assert again.commit_sha == SHA_V1
        assert len(gemini.calls) == 1

        # GET returns cached overview without calling Gemini.
        fetched = service.get_saved_overview("ov1")
        assert fetched.cached is True
        assert fetched.purpose == created.purpose
        assert len(gemini.calls) == 1

        # Simulate repo re-indexed at a new commit SHA -> old overview invalidated!
        update_repository_fields(settings.sqlite_db_path, "ov1", commit_sha=SHA_V2)
        with pytest.raises(OverviewNotFoundError):
            service.get_saved_overview("ov1")

        # POST regenerates for SHA_V2.
        regenerated = service.generate_overview("ov1")
        assert regenerated.cached is False
        assert regenerated.commit_sha == SHA_V2
        assert len(gemini.calls) == 2
    finally:
        store.close()


def test_malformed_cached_json_and_malformed_gemini_output(tmp_path: Path) -> None:
    settings, store, _gemini, service = _setup(tmp_path, ["not valid json {"])
    try:
        _seed_repo(settings, store)
        save_repository_overview(settings.sqlite_db_path, "ov1", "{corrupt json")

        # Corrupted cache treated as missing on GET.
        with pytest.raises(OverviewNotFoundError):
            service.get_saved_overview("ov1")

        # Bad Gemini JSON rejected cleanly and never saved.
        with pytest.raises(GeminiServiceError) as exc_info:
            service.generate_overview("ov1")
        assert exc_info.value.error_code == "INVALID_OVERVIEW_OUTPUT"
        row = get_repository_by_id(settings.sqlite_db_path, "ov1")
        assert row["overview_json"] == "{corrupt json"
    finally:
        store.close()


def test_insufficient_context_and_error_cases(tmp_path: Path) -> None:
    settings, store, _gemini, service = _setup(
        tmp_path,
        [
            _valid_overview_json(sufficient=False),
            GeminiRateLimitError("Rate limited"),
        ],
    )
    try:
        _seed_repo(settings, store, repo_id="empty_ov", file_tree_text="", with_chunk=False)
        res = service.generate_overview("empty_ov")
        assert res.context_sufficient is False

        _seed_repo(settings, store, repo_id="err_ov")
        with pytest.raises(GeminiRateLimitError):
            service.generate_overview("err_ov")

        with pytest.raises(RepoNotFoundError):
            service.generate_overview("missing_repo")

        create_repository(
            settings.sqlite_db_path,
            repo_id="pending_ov",
            repo_url="https://github.com/o/pending_ov",
            owner="o",
            name="pending_ov",
        )
        with pytest.raises(RepoNotReadyError):
            service.generate_overview("pending_ov")
        with pytest.raises(RepoNotReadyError):
            service.get_saved_overview("pending_ov")
    finally:
        store.close()
