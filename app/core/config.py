"""
Application configuration loaded from environment variables.
Uses python-dotenv for local development (.env file).
"""
import os
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with validation."""

    # Application
    APP_NAME: str = "RAG Chatbot API"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/rag_chatbot"

    # Google Gemini API (free tier)
    GOOGLE_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-1.5-flash"
    EMBEDDING_MODEL: str = "models/text-embedding-004"

    # RAG Configuration
    RAG_TOP_K: int = 3  # Number of documents to retrieve for context

    # Embedding dimension for text-embedding-004 (required for pgvector)
    EMBEDDING_DIMENSION: int = 768

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance for dependency injection."""
    return Settings()
