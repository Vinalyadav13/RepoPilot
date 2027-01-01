"""API endpoint tests for /api/repos/* endpoints."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.repos import get_vector_store
from app.core.config import Settings, get_settings
from app.db.repository import create_repository
from app.db.sqlite import init_db
from app.main import create_app
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.github_client import RepoMetadata
from app.services.ingestion import IngestionService, get_ingestion_service
from app.services.vector_store import VectorStore

SAMPLE_SHA = "c" * 40


class _FakeGitHub:
    def fetch_repo_metadata(self, ref) -> RepoMetadata:
        return RepoMetadata(
            owner=ref.owner,
            name=ref.name,
            repo_url=ref.canonical_url,
            default_branch="main",
            description="Test API repo",
            primary_language="Python",
            size_kb=2,
            stargazers_count=3,
        )

    def resolve_commit_sha(self, _ref, _branch: str) -> str:
        return SAMPLE_SHA

    def download_zipball(self, _ref, _sha: str, dest_path: Path) -> int:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("octocat-api-ccc/main.py", "def hello():\n    return 'hi'\n")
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


def _make_client(tmp_path: Path):
    settings = Settings(
        sqlite_db_path=str(tmp_path / "api.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
        embedding_batch_size=16,
    )
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHub(),
        embedder=embedder,
        vector_store=store,
    )

    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ingestion_service] = lambda: service
    return app, settings, store


def test_atomic_claim_prevents_concurrent_retry_jobs(tmp_path: Path) -> None:
    import threading
    from app.db.repository import mark_repository_failed, reset_repository_for_reindex

    settings = Settings(sqlite_db_path=str(tmp_path / "race.db"))
    init_db(settings.sqlite_db_path)
    create_repository(
        settings.sqlite_db_path,
        repo_id="repo_race",
        repo_url="https://github.com/octocat/race",
        owner="octocat",
        name="race",
    )
    mark_repository_failed(settings.sqlite_db_path, "repo_race", "429 rate limit")

    barrier = threading.Barrier(2)
    results: list[dict | None] = []
    lock = threading.Lock()

    def _claim() -> None:
        barrier.wait()
        claimed = reset_repository_for_reindex(
            settings.sqlite_db_path,
            "repo_race",
            preserve_progress=True,
            require_not_in_progress=True,
        )
        with lock:
            results.append(claimed)

    t1 = threading.Thread(target=_claim)
    t2 = threading.Thread(target=_claim)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    winners = [r for r in results if r is not None]
    losers = [r for r in results if r is None]
    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0]["status"] == "pending"


def test_ingest_list_get_reindex_and_delete_flow(tmp_path: Path) -> None:
    app, settings, store = _make_client(tmp_path)
    init_db(settings.sqlite_db_path)
    try:
        with TestClient(app) as client:
            # Invalid URL -> 400
            bad = client.post("/api/repos/ingest", json={"repo_url": "http://evil.com/a/b"})
            assert bad.status_code == 400
            assert bad.json()["error_code"] == "INVALID_REPO_URL"

            # Valid ingest -> 202 (TestClient runs BackgroundTasks synchronously before returning)
            resp = client.post(
                "/api/repos/ingest",
                json={"repo_url": "https://github.com/octocat/api"},
            )
            assert resp.status_code == 202
            repo_id = resp.json()["id"]
            assert resp.json()["status"] == "pending"

            # Get status -> ready
            detail = client.get(f"/api/repos/{repo_id}")
            assert detail.status_code == 200
            body = detail.json()
            assert body["status"] == "ready"
            assert body["commit_sha"] == SAMPLE_SHA
            assert body["chunk_count"] >= 1
            assert store.count(repo_id) == body["chunk_count"]

            # Duplicate without reindex -> 200 already indexed
            dup = client.post(
                "/api/repos/ingest",
                json={"repo_url": "https://github.com/octocat/api", "reindex": False},
            )
            assert dup.status_code == 200
            assert dup.json()["id"] == repo_id

            # Reindex=true -> 202 rebuilds cleanly
            reindex = client.post(
                "/api/repos/ingest",
                json={"repo_url": "https://github.com/octocat/api", "reindex": True},
            )
            assert reindex.status_code == 202
            assert reindex.json()["id"] == repo_id
            assert client.get(f"/api/repos/{repo_id}").json()["status"] == "ready"

            # List repos
            listing = client.get("/api/repos")
            assert listing.status_code == 200
            assert listing.json()["total"] == 1

            # Delete repo removes SQLite row and Chroma collection
            deleted = client.delete(f"/api/repos/{repo_id}")
            assert deleted.status_code == 204
            assert store.collection_exists(repo_id) is False
            assert client.get(f"/api/repos/{repo_id}").status_code == 404
            assert client.delete(f"/api/repos/{repo_id}").status_code == 404
    finally:
        store.close()
        get_settings.cache_clear()


def test_conflict_when_ingesting_or_deleting_active_repo(tmp_path: Path) -> None:
    app, settings, store = _make_client(tmp_path)
    init_db(settings.sqlite_db_path)
    create_repository(
        settings.sqlite_db_path,
        repo_id="busy1",
        repo_url="https://github.com/octocat/busy",
        owner="octocat",
        name="busy",
    )
    try:
        # Use direct dependency test WITHOUT triggering lifespan recovery of busy1.
        client = TestClient(app)
        ingest_conflict = client.post(
            "/api/repos/ingest",
            json={"repo_url": "https://github.com/octocat/busy"},
        )
        assert ingest_conflict.status_code == 409

        del_conflict = client.delete("/api/repos/busy1")
        assert del_conflict.status_code == 409
    finally:
        store.close()
        get_settings.cache_clear()


def test_startup_recovery_cleans_stuck_job_and_partial_chroma(tmp_path: Path, monkeypatch) -> None:
    db_file = str(tmp_path / "recover.db")
    chroma_dir = str(tmp_path / "chroma_recover")
    temp_dir = str(tmp_path / "tmp_recover")

    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("CHROMA_PERSIST_DIR", chroma_dir)
    monkeypatch.setenv("TEMP_DIR", temp_dir)
    get_settings.cache_clear()

    init_db(db_file)
    create_repository(
        db_file,
        repo_id="stuck1",
        repo_url="https://github.com/octocat/stuck",
        owner="octocat",
        name="stuck",
    )
    # Seed a partial Chroma collection left behind by a crashed process.
    pre_store = VectorStore(chroma_dir)
    from app.services.chunker import CodeChunk

    pre_store.upsert_chunks(
        "stuck1",
        [
            CodeChunk(
                chunk_id="c1",
                repo_id="stuck1",
                file_path="a.py",
                language="python",
                symbol_name="f",
                symbol_type="function",
                start_line=1,
                end_line=2,
                chunk_index=0,
                content="def f(): pass",
            )
        ],
        [[1.0, 0.0]],
    )
    assert pre_store.collection_exists("stuck1") is True
    pre_store.close()

    try:
        with TestClient(create_app()) as client:
            resp = client.get("/api/repos/stuck1")
            assert resp.status_code == 200
            assert resp.json()["status"] == "failed"
            assert "interrupted" in resp.json()["error_message"].lower()

        check_store = VectorStore(chroma_dir)
        try:
            assert check_store.collection_exists("stuck1") is False
        finally:
            check_store.close()
    finally:
        get_settings.cache_clear()
