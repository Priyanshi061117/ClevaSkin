from pathlib import Path

from backend.app.config import (
    RAG_INDEX_DIR,
    RAG_DEFAULT_TOP_K,
)

from rag.pipeline import retrieve
from rag.answer import generate_answer

from backend.app.services.evidence_service import (
    retrieve_assessment_evidence as retrieve_targeted_assessment_evidence,
)


class RAGServiceError(Exception):
    """Raised when RAG retrieval or answer generation fails."""


def retrieve_evidence(
    question: str,
    top_k: int = RAG_DEFAULT_TOP_K,
) -> list[dict]:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        return retrieve(
            index_dir=Path(RAG_INDEX_DIR),
            question=question.strip(),
            top_k=top_k,
        )

    except Exception as exc:
        raise RAGServiceError(
            f"RAG retrieval failed: {type(exc).__name__}"
        ) from exc


def retrieve_assessment_evidence(
    *,
    ingredients: str,
    brand: str,
    product_name: str,
    product_type: str,
) -> dict:

    try:
        return retrieve_targeted_assessment_evidence(
            ingredients=ingredients,
            brand=brand,
            product_name=product_name,
            product_type=product_type,
        )

    except Exception as exc:
        raise RAGServiceError(
            f"Assessment evidence retrieval failed: {type(exc).__name__}"
        ) from exc


def generate_grounded_answer(
    question: str,
    top_k: int = RAG_DEFAULT_TOP_K,
    assessment_context: str | None = None,
    retrieved_documents: list[dict] | None = None,
) -> dict:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        result = generate_answer(
            question=question.strip(),
            index_dir=str(RAG_INDEX_DIR),
            top_k=top_k,
            assessment_context=assessment_context,
            retrieved_documents=retrieved_documents,
        )

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "model": "llama3.2:3b",
            "retrieved_count": result["retrieved_count"],
        }

    except Exception as exc:
        raise RAGServiceError(
            f"RAG answer generation failed: {type(exc).__name__}"
        ) from exc

