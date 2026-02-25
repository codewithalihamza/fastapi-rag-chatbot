"""
Chat API routes - RAG-powered Q&A endpoint.
"""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.database import get_db
from app.schemas import ChatRequest, ChatResponse
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.gemini_service import GeminiService, get_gemini_service
from app.services.rag_service import RAGService, get_rag_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
    responses={
        503: {"description": "Google API key not configured"},
        500: {"description": "Internal server error"},
    },
)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a question",
    description="Send a question and get an AI-generated answer based on the RAG knowledge base. Answers are derived **only** from retrieved documents.",
)
async def chat(
    request: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    gemini_service: Annotated[GeminiService, Depends(get_gemini_service)],
) -> ChatResponse:
    """
    RAG-powered chat endpoint.
    Retrieves relevant documents via vector search, then generates answer from context.
    """
    rag_service = get_rag_service(embedding_service, gemini_service)

    settings = get_settings()
    if not settings.GOOGLE_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Google API key not configured. Set GOOGLE_API_KEY in environment.",
        )

    try:
        answer = await rag_service.query(
            db, request.question, top_k=settings.RAG_TOP_K
        )
        return ChatResponse(answer=answer)
    except ValueError as e:
        logger.warning("Validation error in chat: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Chat error: %s", e)
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        )
