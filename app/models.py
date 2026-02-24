"""
SQLAlchemy ORM models.
Document model stores text content with vector embeddings for similarity search.
"""
from sqlalchemy import Column, Integer, Text
from pgvector.sqlalchemy import Vector

from app.core.config import get_settings
from app.database import Base

settings = get_settings()


class Document(Base):
    """
    Document table for RAG knowledge base.
    - content: Raw text used for retrieval and context
    - embedding: Vector representation from Gemini text-embedding-004 (768 dimensions)
      Used for L2 distance similarity search via pgvector <-> operator
    """

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    content = Column(Text, nullable=False)
    # pgvector Vector type - dimension must match text-embedding-004 (768)
    embedding = Column(Vector(settings.EMBEDDING_DIMENSION), nullable=False)
