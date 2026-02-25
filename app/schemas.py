"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Your question - the AI answers only from the knowledge base",
        examples=["What courses does Zaidi Tech offer?", "Where is the company based?"],
    )


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    answer: str = Field(
        ...,
        description="AI-generated answer based on retrieved context, or 'I don't know' if not found",
        examples=["Zaidi Tech offers FastAPI backend courses."],
    )
