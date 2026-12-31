"""API tests for POST /api/repos/{repo_id}/ask."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.ask import get_rag_service
from app.core.config import Settings, get_settings
from app.core.errors import GeminiRateLimitError
from app.db.repository import create_repository, mark_repository_ready, update_repository_fields
from app.db.sqlite import init_db
from app.main import create_app
from app.services.chunker import CodeChunk
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.rag_service import RAGService
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStore

COMMIT_SHA = "d" * 40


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
    def __init__(self, result: str | Exception) -> None:
        self._result = result
        self.model_name = "gemini-2.5-flash"

    def generate_response(self, *, system_instruction: str, question: str, context: str) -> str:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def _setup_app(tmp_path: Path, gemini_result: str | Exception):
    settings = Settings(
        sqlite_db_path=str(tmp_path / "ask.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
    )
    init_db(settings.sqlite_db_path)
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    retrieval = RetrievalService(settings=settings, embedder=embedder, vector_store=store)
    rag = RAGService(
        settings=settings,
        retrieval_service=retrieval,
        gemini_service=_FakeGemini(gemini_result),
    )

    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_rag_service] = lambda: rag
    return app, settings, store


def _seed_ready_repo(settings: Settings, store: VectorStore, repo_id: str = "ready1") -> None:
    create_repository(
        settings.sqlite_db_path,
        repo_id=repo_id,
        repo_url=f"https://github.com/octocat/{repo_id}",
        owner="octocat",
        name=repo_id,
    )
    update_repository_fields(settings.sqlite_db_path, repo_id, commit_sha=COMMIT_SHA)
    mark_repository_ready(
        settings.sqlite_db_path,
        repo_id,
        file_count=1,
        chunk_count=1,
        skipped_file_count=0,
        file_tree_text="schema/__init__.py",
    )
    store.upsert_chunks(
        repo_id,
        [
            CodeChunk(
                chunk_id=f"{repo_id}_c0",
                repo_id=repo_id,
                file_path="schema/__init__.py",
                language="python",
                symbol_name="Schema.is_valid",
                symbol_type="method",
                start_line=417,
                end_line=426,
                chunk_index=0,
                content="def is_valid(self, data):\n    return True",
            )
        ],
        [[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)],
    )


def test_ask_endpoint_success_and_citations(tmp_path: Path) -> None:
    app, settings, store = _setup_app(
        tmp_path,
        "Dictionary validation uses `Schema.is_valid()` [S1].",
    )
    _seed_ready_repo(settings, store)
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/repos/ready1/ask",
                json={"question": "  How does validation work?  "},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["repository_id"] == "ready1"
        assert body["question"] == "How does validation work?"
        assert body["grounded"] is True
        assert body["model"] == "gemini-2.5-flash"
        assert len(body["citations"]) == 1
        cit = body["citations"][0]
        assert cit["source_id"] == "S1"
        assert cit["file_path"] == "schema/__init__.py"
        assert cit["start_line"] == 417
        assert cit["end_line"] == 426
        assert cit["symbol_name"] == "Schema.is_valid"
        assert cit["url"] == (
            f"https://github.com/octocat/ready1/blob/{COMMIT_SHA}/schema/__init__.py#L417-L426"
        )
    finally:
        store.close()
        get_settings.cache_clear()


def test_ask_endpoint_validation_and_error_responses(tmp_path: Path) -> None:
    app, settings, store = _setup_app(tmp_path, "Unused")
    create_repository(
        settings.sqlite_db_path,
        repo_id="pending1",
        repo_url="https://github.com/octocat/pending1",
        owner="octocat",
        name="pending1",
    )
    try:
        with TestClient(app) as client:
            # Empty / whitespace question -> 422
            empty = client.post("/api/repos/pending1/ask", json={"question": "   "})
            assert empty.status_code == 422
            assert empty.json()["error_code"] == "VALIDATION_ERROR"

            # Overlong question -> 422
            too_long = client.post("/api/repos/pending1/ask", json={"question": "x" * 2001})
            assert too_long.status_code == 422
            assert too_long.json()["error_code"] == "VALIDATION_ERROR"

            # Missing repository -> 404
            missing = client.post("/api/repos/missing99/ask", json={"question": "Hi?"})
            assert missing.status_code == 404
            assert missing.json()["error_code"] == "REPO_NOT_FOUND"

            # Repository not ready -> 409 (direct call without lifespan recovering pending1)
            direct_client = TestClient(app)
            not_ready = direct_client.post("/api/repos/pending1/ask", json={"question": "Hi?"})
            assert not_ready.status_code == 409
            assert not_ready.json()["error_code"] == "REPO_NOT_READY"
    finally:
        store.close()
        get_settings.cache_clear()


def test_ask_endpoint_maps_gemini_rate_limit_to_429(tmp_path: Path) -> None:
    app, settings, store = _setup_app(
        tmp_path,
        GeminiRateLimitError("Gemini API rate limit reached. Please retry shortly."),
    )
    _seed_ready_repo(settings, store)
    try:
        with TestClient(app) as client:
            resp = client.post("/api/repos/ready1/ask", json={"question": "Hello?"})
        assert resp.status_code == 429
        assert resp.json()["error_code"] == "GEMINI_RATE_LIMIT"
    finally:
        store.close()
        get_settings.cache_clear()
