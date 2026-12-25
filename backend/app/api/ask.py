"""RAG question-answering endpoint with transactional conversation persistence."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.models.schemas import AskQuestionRequest, AskQuestionResponse
from app.services.conversation_service import ConversationService
from app.services.rag_service import RAGService, get_rag_service

router = APIRouter(prefix="/api/repos", tags=["qa"])


def get_conversation_service(
    settings: Settings = Depends(get_settings),
    rag_service: RAGService = Depends(get_rag_service),
) -> ConversationService:
    """Wire ConversationService using overridable settings and RAG dependencies."""
    return ConversationService(settings=settings, rag_service=rag_service)


@router.post("/{repo_id}/ask", response_model=AskQuestionResponse)
def ask_repository_question(
    repo_id: str,
    payload: AskQuestionRequest,
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> AskQuestionResponse:
    """Answer a question using retrieved repo code, citations, and bounded session history."""
    return conversation_service.ask_and_persist(
        repo_id,
        payload.question,
        session_id=payload.session_id,
    )
