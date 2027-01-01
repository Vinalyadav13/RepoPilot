"""Repository ingestion, listing, status, and deletion API endpoints."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Response, status

from app.core.config import Settings, get_settings
from app.core.errors import RepoConflictError, RepoNotFoundError, RepoPilotError
from app.db.repository import (
    create_repository,
    delete_repository,
    get_repository_by_id,
    get_repository_by_url,
    list_repositories,
    mark_repository_failed,
    reset_repository_for_reindex,
)
from app.db.sqlite import IN_PROGRESS_STATUSES
from app.models.schemas import (
    IngestRepoRequest,
    IngestRepoResponse,
    RepoListResponse,
    RepoResponse,
)
from app.services.github_client import parse_github_url
from app.services.ingestion import IngestionService, get_ingestion_service
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/api/repos", tags=["repositories"])


def get_vector_store(settings: Settings = Depends(get_settings)) -> VectorStore:
    """FastAPI dependency returning a VectorStore bound to configured persist dir."""
    return VectorStore(
        settings.chroma_persist_dir,
        embedding_model=settings.active_embedding_model,
        embedding_dim=settings.active_embedding_dim,
    )


@router.post("/ingest", response_model=IngestRepoResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_repository(
    payload: IngestRepoRequest,
    background_tasks: BackgroundTasks,
    response: Response,
    settings: Settings = Depends(get_settings),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> IngestRepoResponse:
    """Validate a public GitHub URL and queue background ingestion."""
    ref = parse_github_url(payload.repo_url)
    db_path = settings.sqlite_db_path
    existing = get_repository_by_url(db_path, ref.canonical_url)

    if existing is not None:
        existing_status = existing["status"]
        if existing_status in IN_PROGRESS_STATUSES:
            raise RepoConflictError(
                "Repository is currently being indexed. Poll its status instead."
            )
        if existing_status == "ready" and not payload.reindex:
            response.status_code = status.HTTP_200_OK
            return IngestRepoResponse(
                id=existing["id"],
                owner=existing["owner"],
                name=existing["name"],
                repo_url=existing["repo_url"],
                status=existing["status"],
                created_at=existing["created_at"],
                message="Repository already indexed. Pass reindex=true to rebuild.",
            )

        # Atomically claim the repository so concurrent requests cannot start duplicate jobs.
        row = reset_repository_for_reindex(
            db_path,
            existing["id"],
            preserve_progress=not payload.reindex,
            require_not_in_progress=True,
        )
        if row is None:
            raise RepoConflictError(
                "Repository is currently being indexed. Poll its status instead."
            )

        if payload.reindex:
            # Explicit re-index clears previous vectors after claiming ownership.
            try:
                vector_store.delete_collection(existing["id"])
            except RepoPilotError as exc:
                mark_repository_failed(db_path, existing["id"], exc.detail)
                raise
            message = "Re-indexing started."
        else:
            message = "Retry ingestion started."
    else:
        repo_id = uuid.uuid4().hex[:12]
        row = create_repository(
            db_path,
            repo_id=repo_id,
            repo_url=ref.canonical_url,
            owner=ref.owner,
            name=ref.name,
        )
        message = "Ingestion started."

    background_tasks.add_task(
        ingestion_service.run_ingestion,
        row["id"],
        ref.canonical_url,
        reindex=payload.reindex,
    )
    return IngestRepoResponse(
        id=row["id"],
        owner=row["owner"],
        name=row["name"],
        repo_url=row["repo_url"],
        status=row["status"],
        created_at=row["created_at"],
        message=message,
    )


@router.get("", response_model=RepoListResponse)
def get_repositories(settings: Settings = Depends(get_settings)) -> RepoListResponse:
    """List all repositories and their ingestion statuses."""
    rows = list_repositories(settings.sqlite_db_path)
    repos = [RepoResponse(**row) for row in rows]
    return RepoListResponse(repositories=repos, total=len(repos))


@router.get("/{repo_id}", response_model=RepoResponse)
def get_repository(repo_id: str, settings: Settings = Depends(get_settings)) -> RepoResponse:
    """Return metadata and current ingestion status for one repository."""
    row = get_repository_by_id(settings.sqlite_db_path, repo_id)
    if row is None:
        raise RepoNotFoundError("Repository not found.")
    return RepoResponse(**row)


@router.delete("/{repo_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_repository(
    repo_id: str,
    settings: Settings = Depends(get_settings),
    vector_store: VectorStore = Depends(get_vector_store),
) -> Response:
    """Delete repository metadata, chat history (cascade), and ChromaDB collection."""
    row = get_repository_by_id(settings.sqlite_db_path, repo_id)
    if row is None:
        raise RepoNotFoundError("Repository not found.")
    if row["status"] in IN_PROGRESS_STATUSES:
        raise RepoConflictError(
            "Cannot delete a repository while ingestion is in progress."
        )

    vector_store.delete_collection(repo_id)
    delete_repository(settings.sqlite_db_path, repo_id)
    shutil.rmtree(Path(settings.temp_dir) / repo_id, ignore_errors=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
