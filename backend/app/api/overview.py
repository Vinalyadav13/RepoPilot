"""Repository overview generation and retrieval API endpoints."""

from fastapi import APIRouter, Body, Depends

from app.models.schemas import OverviewRequest, RepoOverviewResponse
from app.services.overview_service import OverviewService, get_overview_service

router = APIRouter(prefix="/api/repos", tags=["overview"])


@router.post("/{repo_id}/overview", response_model=RepoOverviewResponse)
def generate_repository_overview(
    repo_id: str,
    payload: OverviewRequest | None = Body(default=None),
    service: OverviewService = Depends(get_overview_service),
) -> RepoOverviewResponse:
    """Generate (or return cached) commit-pinned repository overview."""
    force = payload.force if payload is not None else False
    return service.generate_overview(repo_id, force=force)


@router.get("/{repo_id}/overview", response_model=RepoOverviewResponse)
def get_repository_overview(
    repo_id: str,
    service: OverviewService = Depends(get_overview_service),
) -> RepoOverviewResponse:
    """Return saved overview for the current commit without calling Gemini."""
    return service.get_saved_overview(repo_id)
