"""End-to-end backend integration tests for Day 3 Part 2 APIs and re-index consistency."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.ask import get_rag_service
from app.api.messages import get_messages_service
from app.api.overview import get_overview_service
from app.api.repos import get_vector_store
from app.core.config import Settings, get_settings
from app.db.sqlite import init_db
from app.main import create_app
from app.services.conversation_service import ConversationService
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.github_client import RepoMetadata
from app.services.ingestion import IngestionService, get_ingestion_service
from app.services.overview_service import OverviewService
from app.services.rag_service import RAGService
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStore

SHA_V1 = "1" * 40
SHA_V2 = "2" * 40


class _FakeGitHub:
    def __init__(self) -> None:
        self.sha = SHA_V1

    def fetch_repo_metadata(self, ref) -> RepoMetadata:
        return RepoMetadata(
            owner=ref.owner,
            name=ref.name,
            repo_url=ref.canonical_url,
            default_branch="main",
            description="End-to-end test repo",
            primary_language="Python",
            size_kb=4,
            stargazers_count=10,
        )

    def resolve_commit_sha(self, _ref, _branch: str) -> str:
        return self.sha

    def download_zipball(self, _ref, _sha: str, dest_path: Path) -> int:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("octocat-e2e-sha/README.md", "# E2E Repo\nValidates data.")
            zf.writestr(
                "octocat-e2e-sha/validator.py",
                "def check_dict(value):\n    return isinstance(value, dict)\n",
            )
        data = buf.getvalue()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return len(data)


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
    def __init__(self) -> None:
        self.model_name = "gemini-3.5-flash-lite"
        self.ask_calls = 0
        self.overview_calls = 0
        self.last_context = ""

    def generate_response(
        self,
        *,
        system_instruction: str,
        question: str,
        context: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1500,
    ) -> str:
        self.last_context = context
        if "structured JSON overview" in question:
            self.overview_calls += 1
            return json.dumps(
                {
                    "purpose": "Checks dictionary payloads.",
                    "primary_languages": ["Python"],
                    "important_directories": ["root"],
                    "key_components": [
                        {
                            "name": "check_dict",
                            "type": "function",
                            "responsibility": "Validates dict type.",
                            "file_path": "validator.py",
                        }
                    ],
                    "architecture": "Minimal Python module with validator function.",
                    "implementation_details": ["Uses isinstance check."],
                    "notable_dependencies": [],
                    "context_sufficient": True,
                }
            )
        self.ask_calls += 1
        return f"Answer #{self.ask_calls} uses `check_dict` [S1]."


def test_full_backend_workflow_and_reindex_consistency(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=str(tmp_path / "e2e.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
    )
    init_db(settings.sqlite_db_path)

    gh = _FakeGitHub()
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    gemini = _FakeGemini()
    ingestion = IngestionService(settings=settings, github_client=gh, embedder=embedder, vector_store=store)
    retrieval = RetrievalService(settings=settings, embedder=embedder, vector_store=store)
    rag = RAGService(settings=settings, retrieval_service=retrieval, gemini_service=gemini)
    conv = ConversationService(settings=settings, rag_service=rag)
    overview = OverviewService(settings=settings, embedder=embedder, vector_store=store, gemini_service=gemini)

    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_messages_service] = lambda: conv
    app.dependency_overrides[get_overview_service] = lambda: overview

    try:
        with TestClient(app) as client:
            # 1. Existing health check works.
            assert client.get("/api/health").status_code == 200

            # 2. Ingest repo at SHA_V1.
            ing = client.post("/api/repos/ingest", json={"repo_url": "https://github.com/octocat/e2e"})
            assert ing.status_code == 202
            repo_id = ing.json()["id"]
            assert client.get(f"/api/repos/{repo_id}").json()["commit_sha"] == SHA_V1

            # 3. Ask question #1 -> saves user + assistant + verified citation.
            ask1 = client.post(
                f"/api/repos/{repo_id}/ask",
                json={"question": "How are dicts checked?", "session_id": "main_chat"},
            )
            assert ask1.status_code == 200
            a1 = ask1.json()
            assert a1["grounded"] is True
            assert a1["session_id"] == "main_chat"
            assert a1["user_message_id"] is not None
            assert a1["assistant_message_id"] is not None
            assert SHA_V1 in a1["citations"][0]["url"]

            # 4. Ask follow-up question #2 in same session -> continuity injected.
            ask2 = client.post(
                f"/api/repos/{repo_id}/ask",
                json={"question": "Tell me more about it.", "session_id": "main_chat"},
            )
            assert ask2.status_code == 200
            assert "How are dicts checked?" in gemini.last_context

            # 5. Retrieve full conversation history chronologically.
            hist = client.get(f"/api/repos/{repo_id}/messages", params={"session_id": "main_chat"})
            assert hist.status_code == 200
            hbody = hist.json()
            assert hbody["total"] == 4
            assert [m["role"] for m in hbody["messages"]] == ["user", "assistant", "user", "assistant"]
            assert hbody["messages"][1]["commit_sha"] == SHA_V1
            assert len(hbody["messages"][1]["citations"]) == 1

            # 6. Retrieve individual message.
            single = client.get(f"/api/repos/{repo_id}/messages/{a1['assistant_message_id']}")
            assert single.status_code == 200
            assert single.json()["id"] == a1["assistant_message_id"]
            assert client.get(f"/api/repos/{repo_id}/messages/nope_id").status_code == 404

            # 7. GET overview before generation -> 404 (no Gemini call).
            assert client.get(f"/api/repos/{repo_id}/overview").status_code == 404
            assert gemini.overview_calls == 0

            # 8. POST overview generates + persists.
            ov_post = client.post(f"/api/repos/{repo_id}/overview")
            assert ov_post.status_code == 200
            assert ov_post.json()["cached"] is False
            assert ov_post.json()["commit_sha"] == SHA_V1
            assert gemini.overview_calls == 1

            # 9. GET overview returns cached without extra Gemini call.
            ov_get = client.get(f"/api/repos/{repo_id}/overview")
            assert ov_get.status_code == 200
            assert ov_get.json()["cached"] is True
            assert gemini.overview_calls == 1

            # 10. Re-index at SHA_V2 -> invalidates overview, keeps old messages tagged SHA_V1.
            gh.sha = SHA_V2
            reing = client.post(
                "/api/repos/ingest",
                json={"repo_url": "https://github.com/octocat/e2e", "reindex": True},
            )
            assert reing.status_code == 202
            assert client.get(f"/api/repos/{repo_id}").json()["commit_sha"] == SHA_V2
            assert client.get(f"/api/repos/{repo_id}/overview").status_code == 404

            # 11. New question cites SHA_V2 while old history still shows SHA_V1.
            ask3 = client.post(
                f"/api/repos/{repo_id}/ask",
                json={"question": "Any change?", "session_id": "main_chat"},
            )
            assert ask3.status_code == 200
            assert SHA_V2 in ask3.json()["citations"][0]["url"]

            hist_after = client.get(f"/api/repos/{repo_id}/messages").json()
            assert hist_after["total"] == 6
            assert hist_after["messages"][1]["commit_sha"] == SHA_V1
            assert hist_after["messages"][5]["commit_sha"] == SHA_V2
    finally:
        store.close()
        get_settings.cache_clear()
