"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question")


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    answer: str = Field(..., description="AI-generated answer based on RAG context")
