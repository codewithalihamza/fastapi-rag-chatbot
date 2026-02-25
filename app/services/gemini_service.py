"""
Gemini LLM service for generating answers.
Uses gemini-1.5-flash for fast, cost-effective responses.
Uses google-genai SDK (replaces deprecated google-generativeai).
"""
import logging
from typing import List

from google import genai

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class GeminiService:
    """
    Wraps Google Gemini API for text generation.
    Configured to answer strictly from provided context (RAG constraint).
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.client = genai.Client(api_key=settings.GOOGLE_API_KEY or "")
        self.model_name = settings.GEMINI_MODEL

    def generate_answer(self, question: str, context_docs: List[str]) -> str:
        """
        Generate answer using RAG: question + retrieved context.
        Model is instructed to answer ONLY from context; otherwise "I don't know".
        """
        if not context_docs:
            return "I don't know"

        context = "\n\n".join(f"- {doc}" for doc in context_docs)

        prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the information provided in the context below.

If the answer cannot be found in the context, respond with exactly: "I don't know"

Do not use external knowledge. Do not make up information.

Context:
{context}

Question: {question}

Answer:"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            text = response.text if hasattr(response, "text") else str(response)
            return text.strip() if text else "I don't know"
        except Exception as e:
            logger.exception("Gemini API error: %s", e)
            raise


def get_gemini_service() -> GeminiService:
    """Factory for dependency injection."""
    return GeminiService()
