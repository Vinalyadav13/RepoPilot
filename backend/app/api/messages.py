"""Conversation history API endpoints."""

from fastapi import APIRouter, Depends, Query

from app.core.config import Settings, get_settings
from app.models.schemas import MessageHistoryResponse, MessageResponse
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/api/repos", tags=["messages"])


def get_messages_service(settings: Settings = Depends(get_settings)) -> ConversationService:
    """FastAPI dependency returning ConversationService for history reads."""
    return ConversationService(settings=settings)


@router.get("/{repo_id}/messages", response_model=MessageHistoryResponse)
def list_repository_messages(
    repo_id: str,
    session_id: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: ConversationService = Depends(get_messages_service),
) -> MessageHistoryResponse:
    """Retrieve chronological conversation history strictly for one repository."""
    return service.get_history(
        repo_id,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )


@router.get("/{repo_id}/messages/{message_id}", response_model=MessageResponse)
def get_repository_message(
    repo_id: str,
    message_id: str,
    service: ConversationService = Depends(get_messages_service),
) -> MessageResponse:
    """Retrieve one stored message and its verified citations."""
    return service.get_message(repo_id, message_id)
