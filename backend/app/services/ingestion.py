"""Repository ingestion pipeline connecting Day 1 and Day 2 services."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.errors import InvalidRepoContentError, RepoPilotError
from app.core.logging import get_logger
from app.db.repository import (
    get_repository_by_id,
    mark_repository_failed,
    mark_repository_ready,
    update_repository_fields,
)
from app.services.chunker import CodeChunk, chunk_file
from app.services.embedder import Embedder, get_embedder
from app.services.file_filter import (
    EXTENSION_LANGUAGES,
    IGNORED_DIRS,
    IGNORED_FILENAMES,
    IGNORED_SUFFIXES,
    SENSITIVE_DATA_EXTENSIONS,
    SENSITIVE_EXACT_NAMES,
    SENSITIVE_EXTENSIONS,
    SENSITIVE_KEYWORDS,
    SENSITIVE_PREFIXES,
    SPECIAL_FILENAMES,
    filter_extracted_repo,
    safe_extract_zip,
)
from app.services.github_client import GitHubClient, parse_github_url
from app.services.vector_store import VectorStore

logger = get_logger(__name__)


def compute_indexing_fingerprint(settings: Settings) -> str:
    """Compute a deterministic hash of chunking and file-filter configuration."""
    payload = {
        "chunk_max_lines": settings.chunk_max_lines,
        "chunk_window_lines": settings.chunk_window_lines,
        "chunk_overlap_lines": settings.chunk_overlap_lines,
        "max_files_per_repo": settings.max_files_per_repo,
        "max_file_size_kb": settings.max_file_size_kb,
        "extension_languages": sorted(EXTENSION_LANGUAGES.items()),
        "special_filenames": sorted(SPECIAL_FILENAMES.items()),
        "ignored_dirs": sorted(IGNORED_DIRS),
        "ignored_filenames": sorted(IGNORED_FILENAMES),
        "ignored_suffixes": list(IGNORED_SUFFIXES),
        "sensitive_exact_names": sorted(SENSITIVE_EXACT_NAMES),
        "sensitive_extensions": sorted(SENSITIVE_EXTENSIONS),
        "sensitive_prefixes": list(SENSITIVE_PREFIXES),
        "sensitive_data_extensions": sorted(SENSITIVE_DATA_EXTENSIONS),
        "sensitive_keywords": list(SENSITIVE_KEYWORDS),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def _build_default_github_client(settings: Settings) -> GitHubClient:
    return GitHubClient(
        github_token=settings.github_token,
        timeout_seconds=settings.github_timeout_seconds,
        max_repo_size_bytes=settings.max_repo_size_bytes,
    )


class IngestionService:
    """Orchestrates fetch -> filter -> chunk -> embed -> ChromaDB store."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        github_client: GitHubClient | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._github_client = github_client or _build_default_github_client(self._settings)
        self._embedder = embedder or get_embedder(self._settings)
        self._vector_store = vector_store or VectorStore(
            self._settings.chroma_persist_dir,
            embedding_model=self._settings.active_embedding_model,
            embedding_dim=self._settings.active_embedding_dim,
        )

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    def run_ingestion(self, repo_id: str, repo_url: str, *, reindex: bool = False) -> None:
        """Execute ingestion pipeline with resumable embedding and strict cleanup."""
        db_path = self._settings.sqlite_db_path
        job_temp_dir = Path(self._settings.temp_dir) / repo_id
        zip_path = job_temp_dir / "repo.zip"
        extract_dir = job_temp_dir / "extracted"
        chroma_touched = False
        preflight_delete_failed = False
        in_embedding_stage = False
        total_chunks = 0
        total_stored = 0

        existing_row = get_repository_by_id(db_path, repo_id)
        previous_commit_sha = existing_row["commit_sha"] if existing_row else None
        previous_fingerprint = (
            existing_row.get("indexing_fingerprint") if existing_row else None
        )
        current_fingerprint = compute_indexing_fingerprint(self._settings)

        try:
            ref = parse_github_url(repo_url)
            job_temp_dir.mkdir(parents=True, exist_ok=True)

            # Clear old vectors immediately on explicit re-index.
            if reindex:
                try:
                    self._vector_store.delete_collection(repo_id)
                except RepoPilotError:
                    preflight_delete_failed = True
                    raise
                chroma_touched = True

            # Stage 1: Fetch metadata, pin commit SHA, download & safely filter files.
            update_repository_fields(
                db_path,
                repo_id,
                status="fetching",
                error_message=None,
                overview_json=None,
            )
            meta = self._github_client.fetch_repo_metadata(ref)
            commit_sha = self._github_client.resolve_commit_sha(ref, meta.default_branch)

            # Clear old vectors when commit SHA or indexing config changed, or when untracked.
            if not reindex:
                commit_changed = bool(previous_commit_sha and previous_commit_sha != commit_sha)
                config_changed = bool(
                    previous_fingerprint and previous_fingerprint != current_fingerprint
                )
                untracked_collection = (
                    (previous_commit_sha is None or previous_fingerprint is None)
                    and self._vector_store.collection_exists(repo_id)
                )
                if commit_changed or config_changed or untracked_collection:
                    try:
                        self._vector_store.delete_collection(repo_id)
                    except RepoPilotError:
                        preflight_delete_failed = True
                        raise
                    chroma_touched = True

            update_repository_fields(
                db_path,
                repo_id,
                default_branch=meta.default_branch,
                commit_sha=commit_sha,
                indexing_fingerprint=current_fingerprint,
                description=meta.description,
                primary_language=meta.primary_language,
            )

            self._github_client.download_zipball(ref, commit_sha, zip_path)
            extracted_root = safe_extract_zip(
                zip_path,
                extract_dir,
                max_uncompressed_bytes=self._settings.max_uncompressed_bytes,
            )
            filter_result = filter_extracted_repo(
                extracted_root,
                max_file_size_bytes=self._settings.max_file_size_bytes,
                max_files_per_repo=self._settings.max_files_per_repo,
            )
            if not filter_result.files:
                raise InvalidRepoContentError("No indexable source files found in repository.")

            # Stage 2: Chunk accepted source files with exact 1-indexed line numbers.
            update_repository_fields(db_path, repo_id, status="chunking")
            all_chunks: list[CodeChunk] = []
            for filtered in filter_result.files:
                file_chunks = chunk_file(
                    filtered.absolute_path,
                    repo_id=repo_id,
                    relative_path=filtered.relative_path,
                    language=filtered.language,
                    max_lines=self._settings.chunk_max_lines,
                    window_lines=self._settings.chunk_window_lines,
                    overlap_lines=self._settings.chunk_overlap_lines,
                )
                all_chunks.extend(file_chunks)

            if not all_chunks:
                raise InvalidRepoContentError(
                    "No code chunks could be generated from repository files."
                )

            # Stage 3: Resume missing chunks only, persisting each batch to ChromaDB.
            total_chunks = len(all_chunks)
            existing_ids = set() if reindex else self._vector_store.get_existing_ids(repo_id)
            missing_chunks = [c for c in all_chunks if c.chunk_id not in existing_ids]
            total_stored = total_chunks - len(missing_chunks)

            update_repository_fields(
                db_path,
                repo_id,
                status="embedding",
                total_chunks=total_chunks,
                embedded_chunks=total_stored,
            )
            in_embedding_stage = True
            chroma_touched = True

            if total_stored > 0:
                logger.info(
                    "Resuming embedding for %s: skipping %d existing chunk(s), %d remaining.",
                    repo_id,
                    total_stored,
                    len(missing_chunks),
                )

            batch_size = self._settings.embedding_batch_size
            for start in range(0, len(missing_chunks), batch_size):
                chunk_batch = missing_chunks[start : start + batch_size]
                texts = [chunk.embedding_text for chunk in chunk_batch]
                vectors = self._embedder.embed_texts(texts)
                total_stored += self._vector_store.upsert_chunks(
                    repo_id,
                    chunk_batch,
                    vectors,
                    batch_size=len(chunk_batch),
                )
                update_repository_fields(
                    db_path,
                    repo_id,
                    embedded_chunks=total_stored,
                )

            # Stage 4: Commit final ready state only after all vectors persist.
            mark_repository_ready(
                db_path,
                repo_id,
                file_count=len(filter_result.files),
                chunk_count=total_stored,
                skipped_file_count=filter_result.skipped_count,
                file_tree_text=filter_result.file_tree_text,
            )
            logger.info(
                "Ingestion complete for %s (%s/%s@%s): %d files, %d chunks.",
                repo_id,
                ref.owner,
                ref.name,
                commit_sha[:7],
                len(filter_result.files),
                total_stored,
            )
        except RepoPilotError as exc:
            logger.warning("Ingestion failed for %s [%s]: %s", repo_id, exc.error_code, exc.detail)
            error_detail = exc.detail
            if in_embedding_stage:
                # Preserve already-embedded chunks so a retry resumes missing batches.
                mark_repository_failed(
                    db_path,
                    repo_id,
                    error_detail,
                    total_chunks=total_chunks,
                    embedded_chunks=total_stored,
                )
            else:
                if chroma_touched and not preflight_delete_failed:
                    try:
                        self._vector_store.delete_collection(repo_id)
                    except RepoPilotError:
                        logger.error("Vector cleanup failed after ingestion error for %s.", repo_id)
                        error_detail = f"{error_detail} (Vector cleanup failed; retry required.)"
                mark_repository_failed(db_path, repo_id, error_detail)
        except Exception as exc:
            logger.exception("Unexpected ingestion failure for %s: %s", repo_id, type(exc).__name__)
            error_detail = f"Ingestion failed unexpectedly ({type(exc).__name__})."
            if in_embedding_stage:
                # Preserve already-embedded chunks so a retry resumes missing batches.
                mark_repository_failed(
                    db_path,
                    repo_id,
                    error_detail,
                    total_chunks=total_chunks,
                    embedded_chunks=total_stored,
                )
            else:
                if chroma_touched and not preflight_delete_failed:
                    try:
                        self._vector_store.delete_collection(repo_id)
                    except RepoPilotError:
                        logger.error("Vector cleanup failed after unexpected error for %s.", repo_id)
                        error_detail = f"{error_detail} (Vector cleanup failed; retry required.)"
                mark_repository_failed(db_path, repo_id, error_detail)
        finally:
            shutil.rmtree(job_temp_dir, ignore_errors=True)


def get_ingestion_service() -> IngestionService:
    """FastAPI dependency returning a fresh IngestionService bound to current settings."""
    return IngestionService()
