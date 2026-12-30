
from fastapi import APIRouter, HTTPException

from backend.app.schemas.rag import (
    RAGRequest,
    RAGRetrieveResponse,
    RAGAskResponse,
)

from backend.app.services.rag_service import (
    RAGServiceError,
    retrieve_evidence,
    generate_grounded_answer,
)


router = APIRouter(
    prefix="/api/rag",
    tags=["Retrieval Augmented Generation"],
)


@router.post(
    "/retrieve",
    response_model=RAGRetrieveResponse,
)
def retrieve_skincare_evidence(request: RAGRequest):

    try:
        documents = retrieve_evidence(
            question=request.question,
            top_k=request.top_k,
        )

        return {
            "question": request.question,
            "retrieved_count": len(documents),
            "retrieved_chunks": documents,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except RAGServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@router.post(
    "/ask",
    response_model=RAGAskResponse,
)
def ask_clevaskin(request: RAGRequest):

    try:
        result = generate_grounded_answer(
            question=request.question,
            top_k=request.top_k,
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "model": result["model"],
            "retrieved_count": result["retrieved_count"],
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except RAGServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )
