"""
RAG (Retrieval-Augmented Generation) service.
Orchestrates: embed query -> vector search -> build context -> LLM generation.
"""
import logging
from typing import List

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Document
from app.services.embedding_service import EmbeddingService
from app.services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class RAGService:
    """
    Full RAG pipeline:
    1. Convert user question to embedding vector
    2. Vector similarity search (pgvector <-> L2 distance, LIMIT 3)
    3. Build context from retrieved documents
    4. Send to Gemini with strict "answer from context only" prompt
    5. Return "I don't know" if no relevant docs found
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        gemini_service: GeminiService,
    ) -> None:
        self.embedding_service = embedding_service
        self.gemini_service = gemini_service

    async def query(
        self,
        db: AsyncSession,
        question: str,
        top_k: int = 3,
    ) -> str:
        """
        Execute RAG flow: retrieve relevant docs, then generate answer.
        """
        # Step 1: Convert question to embedding
        query_embedding = self.embedding_service.get_embedding(question)

        # Step 2: Vector similarity search
        # pgvector <-> operator = L2 (Euclidean) distance, lower = more similar
        # ORDER BY embedding <-> :embedding LIMIT :top_k
        docs = await self._similarity_search(db, query_embedding, top_k)

        # Step 3 & 4: Build context and generate answer
        context_contents = [d.content for d in docs]
        answer = self.gemini_service.generate_answer(question, context_contents)

        return answer

    async def _similarity_search(
        self,
        db: AsyncSession,
        embedding: List[float],
        top_k: int,
    ) -> List[Document]:
        """
        Perform vector similarity search using pgvector.
        Uses <-> (L2 distance) - documents with smaller distance are more similar.
        """
        embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"

        # Raw SQL for pgvector <-> operator (SQLAlchemy doesn't have built-in support)
        stmt = text(
            """
            SELECT id, content, embedding
            FROM documents
            ORDER BY embedding <-> :embedding::vector
            LIMIT :top_k
            """
        )
        result = await db.execute(
            stmt,
            {"embedding": embedding_str, "top_k": top_k},
        )
        rows = result.fetchall()

        return [
            Document(id=r[0], content=r[1], embedding=r[2])
            for r in rows
        ]


def get_rag_service(
    embedding_service: EmbeddingService,
    gemini_service: GeminiService,
) -> RAGService:
    """Factory for dependency injection."""
    return RAGService(embedding_service, gemini_service)
