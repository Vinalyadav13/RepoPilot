"""Integration tests for successful and failed repository ingestion pipelines."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import RepoPilotError, UnsafeArchiveError, UpstreamRateLimitError
from app.db.repository import create_repository, get_repository_by_id
from app.db.sqlite import init_db
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.github_client import RepoMetadata
from app.services.ingestion import IngestionService
from app.services.vector_store import VectorStore

SAMPLE_SHA = "b" * 40


def _make_zip(dest: Path, entries: dict[str, str]) -> int:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in entries.items():
            zf.writestr(name, text)
    data = buf.getvalue()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return len(data)


def _sample_entries() -> dict[str, str]:
    return {
        "octocat-demo-bbb/README.md": "# Demo\nSimple repo.\n",
        "octocat-demo-bbb/app.py": (
            "def first():\n    return 1\n\n"
            "def second():\n    return 2\n\n"
            "def third():\n    return 3\n"
        ),
        "octocat-demo-bbb/.env": "SECRET_KEY=should_never_be_indexed\n",
    }


class _FakeGitHubClient:
    def __init__(
        self,
        *,
        entries: dict[str, str] | None = None,
        fail_download: Exception | None = None,
        commit_sha: str = SAMPLE_SHA,
    ) -> None:
        self._entries = entries if entries is not None else _sample_entries()
        self._fail_download = fail_download
        self._commit_sha = commit_sha

    def fetch_repo_metadata(self, ref) -> RepoMetadata:
        return RepoMetadata(
            owner=ref.owner,
            name=ref.name,
            repo_url=ref.canonical_url,
            default_branch="main",
            description="Sample repo",
            primary_language="Python",
            size_kb=5,
            stargazers_count=1,
        )

    def resolve_commit_sha(self, _ref, _branch: str) -> str:
        return self._commit_sha

    def download_zipball(self, _ref, _commit_sha: str, dest_path: Path) -> int:
        if self._fail_download is not None:
            raise self._fail_download
        return _make_zip(dest_path, self._entries)


class _FakeEmbedClient:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.models = self

    def embed_content(self, *, contents: list[str], **_kwargs) -> object:
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("simulated embed crash")
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1))
                for _ in contents
            ]
        )


def _fake_embedder(*, batch_size: int = 16, fail_on_call: int | None = None) -> Embedder:
    fake = _FakeEmbedClient(fail_on_call=fail_on_call)
    return Embedder(
        batch_size=batch_size,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: fake,
    )


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        sqlite_db_path=str(tmp_path / "repopilot.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
        embedding_batch_size=2,
    )


def _setup_repo(settings: Settings, repo_id: str = "repo1") -> str:
    init_db(settings.sqlite_db_path)
    url = "https://github.com/octocat/demo"
    create_repository(
        settings.sqlite_db_path,
        repo_id=repo_id,
        repo_url=url,
        owner="octocat",
        name="demo",
    )
    return url


def test_successful_ingestion_end_to_end(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder(batch_size=2)

    observed_progress: list[tuple[str, int, int]] = []
    real_upsert = vector_store.upsert_chunks

    def _spy_upsert(*args, **kwargs):
        result = real_upsert(*args, **kwargs)
        # Snapshot DB right after each batch upsert returns via wrapper in test below.
        return result

    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHubClient(),
        embedder=embedder,
        vector_store=vector_store,
    )
    orig_embed = embedder.embed_texts

    def _spy_embed(texts, **kwargs):
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        observed_progress.append((row["status"], row["embedded_chunks"], row["total_chunks"]))
        return orig_embed(texts, **kwargs)

    embedder.embed_texts = _spy_embed  # type: ignore[method-assign]
    vector_store.upsert_chunks = _spy_upsert  # type: ignore[method-assign]

    try:
        service.run_ingestion("repo1", url)
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "ready"
        assert row["commit_sha"] == SAMPLE_SHA
        assert row["file_count"] == 2
        assert row["skipped_file_count"] == 1  # .env excluded
        assert row["chunk_count"] == vector_store.count("repo1")
        assert row["total_chunks"] == row["chunk_count"]
        assert row["embedded_chunks"] == row["chunk_count"]
        assert row["chunk_count"] >= 3
        assert row["error_message"] is None
        assert not (Path(settings.temp_dir) / "repo1").exists()

        # Verify progressive embedded_chunks updates across batches.
        assert len(observed_progress) >= 2
        assert observed_progress[0][0] == "embedding"
        assert observed_progress[0][1] == 0
        assert observed_progress[0][2] == row["chunk_count"]
        assert observed_progress[1][1] > observed_progress[0][1]
    finally:
        vector_store.close()


def test_failure_during_download_cleans_temp_and_marks_failed(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder()

    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHubClient(
            fail_download=UpstreamRateLimitError("GitHub API rate limit reached.")
        ),
        embedder=embedder,
        vector_store=vector_store,
    )
    try:
        service.run_ingestion("repo1", url)
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "rate limit" in row["error_message"].lower()
        assert row["chunk_count"] == 0
        assert not (Path(settings.temp_dir) / "repo1").exists()
        assert embedder.is_loaded is False  # never loaded unnecessarily
        assert vector_store.collection_exists("repo1") is False
    finally:
        vector_store.close()


def test_failure_during_extraction_cleans_temp_and_marks_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder()

    def _boom_extract(*_args, **_kwargs):
        raise UnsafeArchiveError("Archive contains directory traversal ('..').")

    monkeypatch.setattr("app.services.ingestion.safe_extract_zip", _boom_extract)

    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHubClient(),
        embedder=embedder,
        vector_store=vector_store,
    )
    try:
        service.run_ingestion("repo1", url)
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "traversal" in row["error_message"].lower()
        assert not (Path(settings.temp_dir) / "repo1").exists()
        assert vector_store.collection_exists("repo1") is False
    finally:
        vector_store.close()


def test_failure_during_chunking_cleans_temp_and_marks_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder()

    def _boom_chunk(*_args, **_kwargs):
        raise RuntimeError("unexpected chunk failure")

    monkeypatch.setattr("app.services.ingestion.chunk_file", _boom_chunk)

    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHubClient(),
        embedder=embedder,
        vector_store=vector_store,
    )
    try:
        service.run_ingestion("repo1", url)
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "RuntimeError" in row["error_message"]
        assert not (Path(settings.temp_dir) / "repo1").exists()
        assert vector_store.collection_exists("repo1") is False
    finally:
        vector_store.close()


def test_failure_during_second_embed_batch_preserves_vectors_and_resumes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    # 4 chunks with batch_size=2 -> batch 1 stored in Chroma, batch 2 crashes.
    failing_embedder = _fake_embedder(batch_size=2, fail_on_call=2)

    try:
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=failing_embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert row["chunk_count"] == 0
        assert row["file_count"] == 0
        assert row["embedded_chunks"] == 2
        assert row["total_chunks"] == 4
        assert vector_store.count("repo1") == 2
        assert not (Path(settings.temp_dir) / "repo1").exists()

        # Retry skips the 2 existing chunk IDs and embeds only the remaining 2 chunks.
        embedded_batches: list[list[str]] = []
        resume_embedder = _fake_embedder(batch_size=2)
        orig_embed = resume_embedder.embed_texts

        def _spy_embed(texts, **kwargs):
            embedded_batches.append(list(texts))
            return orig_embed(texts, **kwargs)

        resume_embedder.embed_texts = _spy_embed  # type: ignore[method-assign]

        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=resume_embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)

        ready_row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert ready_row is not None
        assert ready_row["status"] == "ready"
        assert ready_row["chunk_count"] == 4
        assert ready_row["total_chunks"] == 4
        assert ready_row["embedded_chunks"] == 4
        assert vector_store.count("repo1") == 4
        assert len(embedded_batches) == 1
        assert len(embedded_batches[0]) == 2
    finally:
        vector_store.close()


def test_failure_during_vector_upsert_preserves_batch_and_retry_resumes(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    real_store = VectorStore(settings.chroma_persist_dir)

    class _FlakyVectorStore(VectorStore):
        def __init__(self, persist_dir: str) -> None:
            super().__init__(persist_dir)
            self.calls = 0

        def upsert_chunks(self, repo_id, chunks, embeddings, *, batch_size=64) -> int:
            self.calls += 1
            if self.calls == 2:
                raise RepoPilotError("Disk write error.", error_code="VECTOR_STORE_ERROR")
            return super().upsert_chunks(repo_id, chunks, embeddings, batch_size=batch_size)

    flaky_store = _FlakyVectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder(batch_size=2)

    try:
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=flaky_store,
        ).run_ingestion("repo1", url)

        failed_row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert failed_row is not None
        assert failed_row["status"] == "failed"
        assert failed_row["embedded_chunks"] == 2
        assert failed_row["total_chunks"] == 4
        assert real_store.count("repo1") == 2
        assert not (Path(settings.temp_dir) / "repo1").exists()

        # Retry embeds only the 2 missing chunks.
        retry_embedder = _fake_embedder(batch_size=2)
        embed_count = 0
        orig_embed = retry_embedder.embed_texts

        def _spy_embed(texts, **kwargs):
            nonlocal embed_count
            embed_count += len(texts)
            return orig_embed(texts, **kwargs)

        retry_embedder.embed_texts = _spy_embed  # type: ignore[method-assign]

        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=retry_embedder,
            vector_store=real_store,
        ).run_ingestion("repo1", url)

        ready_row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert ready_row is not None
        assert ready_row["status"] == "ready"
        assert real_store.count("repo1") == ready_row["chunk_count"] == 4
        assert embed_count == 2
    finally:
        flaky_store.close()
        real_store.close()


def test_no_indexable_files_marks_failed(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder()

    service = IngestionService(
        settings=settings,
        github_client=_FakeGitHubClient(entries={"octocat-demo-bbb/.env": "ONLY_SECRET=1"}),
        embedder=embedder,
        vector_store=vector_store,
    )
    try:
        service.run_ingestion("repo1", url)
        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "no indexable" in row["error_message"].lower()
        assert not (Path(settings.temp_dir) / "repo1").exists()
    finally:
        vector_store.close()


def test_direct_reindex_failure_during_fetch_clears_old_chroma_collection(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder(batch_size=2)

    try:
        # Initial successful direct ingestion.
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)
        assert vector_store.collection_exists("repo1") is True
        assert vector_store.count("repo1") >= 3

        # Direct re-index fails during download (before chunking/embedding).
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(
                fail_download=UpstreamRateLimitError("GitHub API rate limit reached.")
            ),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url, reindex=True)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert row["chunk_count"] == 0
        assert vector_store.collection_exists("repo1") is False
        assert not (Path(settings.temp_dir) / "repo1").exists()
    finally:
        vector_store.close()


def test_direct_reindex_failure_during_chunking_clears_old_chroma_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)
    embedder = _fake_embedder(batch_size=2)

    try:
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)
        assert vector_store.collection_exists("repo1") is True

        def _boom_chunk(*_args, **_kwargs):
            raise RuntimeError("chunk crash on reindex")

        monkeypatch.setattr("app.services.ingestion.chunk_file", _boom_chunk)
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url, reindex=True)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert row["chunk_count"] == 0
        assert vector_store.collection_exists("repo1") is False
        assert not (Path(settings.temp_dir) / "repo1").exists()
    finally:
        vector_store.close()


def test_commit_change_deletes_old_vectors_and_reembeds_all_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)

    try:
        # Partial failure on commit SAMPLE_SHA leaves 2 chunks stored.
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(commit_sha=SAMPLE_SHA),
            embedder=_fake_embedder(batch_size=2, fail_on_call=2),
            vector_store=vector_store,
        ).run_ingestion("repo1", url)
        assert vector_store.count("repo1") == 2

        # Retry against a DIFFERENT commit SHA must wipe old vectors and embed all 4 chunks.
        new_sha = "c" * 40
        embedded_count = 0
        embedder = _fake_embedder(batch_size=2)
        orig_embed = embedder.embed_texts

        def _spy_embed(texts, **kwargs):
            nonlocal embedded_count
            embedded_count += len(texts)
            return orig_embed(texts, **kwargs)

        embedder.embed_texts = _spy_embed  # type: ignore[method-assign]

        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(commit_sha=new_sha),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "ready"
        assert row["commit_sha"] == new_sha
        assert row["chunk_count"] == 4
        assert embedded_count == 4
        assert vector_store.count("repo1") == 4
    finally:
        vector_store.close()


def test_explicit_reindex_reembeds_all_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)

    try:
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=_fake_embedder(batch_size=2),
            vector_store=vector_store,
        ).run_ingestion("repo1", url)
        assert vector_store.count("repo1") == 4

        embedded_count = 0
        embedder = _fake_embedder(batch_size=2)
        orig_embed = embedder.embed_texts

        def _spy_embed(texts, **kwargs):
            nonlocal embedded_count
            embedded_count += len(texts)
            return orig_embed(texts, **kwargs)

        embedder.embed_texts = _spy_embed  # type: ignore[method-assign]

        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url, reindex=True)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "ready"
        assert embedded_count == 4
        assert vector_store.count("repo1") == 4
    finally:
        vector_store.close()


def test_config_fingerprint_change_deletes_old_vectors_and_reembeds(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    vector_store = VectorStore(settings.chroma_persist_dir)

    try:
        # Partial failure stores 2 chunks with initial chunking/filter fingerprint.
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=_fake_embedder(batch_size=2, fail_on_call=2),
            vector_store=vector_store,
        ).run_ingestion("repo1", url)
        first_row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert first_row is not None
        assert first_row["indexing_fingerprint"]
        assert vector_store.count("repo1") == 2

        # Change chunk_max_lines while keeping the same commit SHA.
        changed_settings = Settings(
            sqlite_db_path=settings.sqlite_db_path,
            chroma_persist_dir=settings.chroma_persist_dir,
            temp_dir=settings.temp_dir,
            embedding_batch_size=2,
            chunk_max_lines=settings.chunk_max_lines + 10,
        )
        embedded_count = 0
        embedder = _fake_embedder(batch_size=2)
        orig_embed = embedder.embed_texts

        def _spy_embed(texts, **kwargs):
            nonlocal embedded_count
            embedded_count += len(texts)
            return orig_embed(texts, **kwargs)

        embedder.embed_texts = _spy_embed  # type: ignore[method-assign]

        IngestionService(
            settings=changed_settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=vector_store,
        ).run_ingestion("repo1", url)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "ready"
        assert row["indexing_fingerprint"] != first_row["indexing_fingerprint"]
        assert embedded_count == 4
        assert vector_store.count("repo1") == 4
    finally:
        vector_store.close()


def test_preflight_delete_failure_aborts_ingestion_without_downloading(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)
    download_called = False

    class _TrackingGitHub(_FakeGitHubClient):
        def fetch_repo_metadata(self, ref):
            nonlocal download_called
            download_called = True
            return super().fetch_repo_metadata(ref)

    class _FailingDeleteStore(VectorStore):
        def delete_collection(self, _repo_id: str) -> bool:
            raise RepoPilotError(
                "Failed to delete repository vector collection.",
                error_code="VECTOR_STORE_ERROR",
            )

    failing_store = _FailingDeleteStore(settings.chroma_persist_dir)
    embedder = _fake_embedder()

    try:
        IngestionService(
            settings=settings,
            github_client=_TrackingGitHub(),
            embedder=embedder,
            vector_store=failing_store,
        ).run_ingestion("repo1", url, reindex=True)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "delete" in row["error_message"].lower()
        assert download_called is False
        assert embedder.is_loaded is False
        assert not (Path(settings.temp_dir) / "repo1").exists()
    finally:
        failing_store.close()


def test_cleanup_delete_failure_is_reported_in_error_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    url = _setup_repo(settings)

    class _FailSecondDeleteStore(VectorStore):
        def __init__(self, persist_dir: str) -> None:
            super().__init__(persist_dir)
            self.delete_calls = 0

        def delete_collection(self, repo_id: str) -> bool:
            self.delete_calls += 1
            if self.delete_calls == 2:
                raise RepoPilotError(
                    "Failed to delete repository vector collection.",
                    error_code="VECTOR_STORE_ERROR",
                )
            return super().delete_collection(repo_id)

    def _boom_chunk(*_args, **_kwargs):
        raise RuntimeError("chunk failure triggers cleanup")

    monkeypatch.setattr("app.services.ingestion.chunk_file", _boom_chunk)
    store = _FailSecondDeleteStore(settings.chroma_persist_dir)
    embedder = _fake_embedder(batch_size=2)

    try:
        IngestionService(
            settings=settings,
            github_client=_FakeGitHubClient(),
            embedder=embedder,
            vector_store=store,
        ).run_ingestion("repo1", url, reindex=True)

        row = get_repository_by_id(settings.sqlite_db_path, "repo1")
        assert row is not None
        assert row["status"] == "failed"
        assert "vector cleanup failed" in row["error_message"].lower()
        assert not (Path(settings.temp_dir) / "repo1").exists()
    finally:
        store.close()
