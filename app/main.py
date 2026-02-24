"""
FastAPI RAG Chatbot - Main application entry point.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import get_settings
from app.core.logging_config import setup_logging
from app.database import AsyncSessionLocal, engine
from app.models import Base
from app.routes.chat import router as chat_router
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

# Seed data for platform knowledge
SEED_DOCUMENTS = [
    "Zaidi Tech offers FastAPI backend courses",
    "Support email is support@zaiditech.com",
    "We provide AI and blockchain services",
    "We are based in Pakistan",
]


async def seed_documents() -> None:
    """Insert dummy data if documents table is empty."""
    settings = get_settings()
    if not settings.GOOGLE_API_KEY:
        logger.warning("GOOGLE_API_KEY not set - skipping seed. Set it to enable seeding.")
        return

    async with AsyncSessionLocal() as session:
        from sqlalchemy import func, select
        from app.models import Document

        result = await session.execute(select(func.count()).select_from(Document))
        count = result.scalar() or 0

        if count > 0:
            logger.info("Documents table already has %d rows, skipping seed", count)
            return

        embedding_service = EmbeddingService()
        for content in SEED_DOCUMENTS:
            embedding = embedding_service.get_embedding(
                content, task_type="retrieval_document"
            )
            doc = Document(content=content, embedding=embedding)
            session.add(doc)

        await session.commit()
        logger.info("Seeded %d documents", len(SEED_DOCUMENTS))


async def init_db() -> None:
    """Create tables and enable pgvector extension."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    setup_logging()
    logger.info("Starting RAG Chatbot API")

    await init_db()
    await seed_documents()

    yield

    await engine.dispose()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Application factory."""
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        description="RAG-powered chatbot using Google Gemini and pgvector",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS - allow frontend origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Error handling middleware - preserve HTTPException, log others
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        if isinstance(exc, HTTPException):
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    app.include_router(chat_router)

    return app


app = create_app()
