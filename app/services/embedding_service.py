"""
Embedding service using Google Gemini text-embedding-004.
Converts text into dense vector representations for semantic similarity search.
Uses google-genai SDK (replaces deprecated google-generativeai).
"""
import logging
from typing import List

from google import genai

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Generates embeddings using Gemini's text-embedding-004 model.
    Embeddings are 768-dimensional vectors that capture semantic meaning.
    Similar texts produce similar (close) vectors in the embedding space.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.client = genai.Client(api_key=settings.GOOGLE_API_KEY or "")
        self.model_name = settings.EMBEDDING_MODEL

    def get_embedding(
        self,
        text: str,
        task_type: str = "retrieval_query",
    ) -> List[float]:
        """
        Generate embedding vector for a single text.
        Returns 768-dimensional list of floats for text-embedding-004.
        - retrieval_query: for search queries (user questions)
        - retrieval_document: for documents being indexed
        """
        result = self.client.models.embed_content(
            model=self.model_name,
            contents=text,
        )
        embed = result.embeddings[0]
        return list(embed.values) if hasattr(embed, "values") else list(embed)

    def get_embeddings(
        self,
        texts: List[str],
        task_type: str = "retrieval_document",
    ) -> List[List[float]]:
        """Generate embeddings for multiple texts (batch)."""
        return [self.get_embedding(t, task_type) for t in texts]


def get_embedding_service() -> EmbeddingService:
    """Factory for dependency injection."""
    return EmbeddingService()
