
from pydantic import BaseModel, ConfigDict, Field


class RAGRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    top_k: int = Field(default=5, ge=1, le=10)


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    category: str
    text: str
    similarity: float


class RAGRetrieveResponse(BaseModel):
    question: str
    retrieved_count: int
    retrieved_chunks: list[RetrievedChunk]


class RAGAskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    model: str
    retrieved_count: int
