"""Retrieval API request and response schemas."""

from typing import Any

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A matching document chunk retrieved from Qdrant with relevance score and source metadata."""

    id: str
    knowledge_base_id: str
    dataset_id: str
    document_id: str
    filename: str = ""
    chunk_index: int
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalRequest(BaseModel):
    """Raw-text retrieval request for external LLMs/chatbots."""

    query: str = Field(min_length=1, description="Raw-text search query")
    knowledge_base_id: str = Field(description="Target Knowledge Base identifier")
    dataset_ids: list[str] | None = Field(
        default=None, description="Optional subset of dataset IDs within the Knowledge Base"
    )
    limit: int = Field(default=10, ge=1, le=100, description="Maximum chunks to retrieve")
    score_threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Minimum similarity score filter"
    )
    filter_metadata: dict[str, Any] | None = Field(
        default=None, description="Key-value filters for chunk metadata"
    )


class RetrievalResponse(BaseModel):
    """Search results payload returned to consuming external applications."""

    query: str
    knowledge_base_id: str
    results: list[RetrievedChunk]
    total_results: int
