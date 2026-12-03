"""Retrieval and query API request and response schemas."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RetrievedChunk(BaseModel):
    """A matching document chunk retrieved from Qdrant with relevance score and source metadata."""

    rank: int = Field(default=1, description="1-indexed relevance ranking")
    id: str = Field(description="Unique vector point ID in Qdrant")
    knowledge_base_id: str = Field(description="Parent Knowledge Base identifier")
    dataset_id: str = Field(description="Parent Dataset identifier")
    document_id: str = Field(description="Source Document identifier")
    chunk_index: int = Field(description="Zero-indexed chunk index in document")
    content: str = Field(description="Raw text content of the retrieved chunk")
    score: float = Field(
        description="Overall ranking relevance score (cosine similarity, RRF, or reranker score)"
    )
    dense_score: float | None = Field(
        default=None,
        description="Original dense cosine similarity score if dense search was executed",
    )
    sparse_score: float | None = Field(
        default=None, description="Original sparse lexical score if sparse search was executed"
    )
    rerank_score: float | None = Field(
        default=None, description="Cross-encoder relevance score if reranking was executed"
    )
    filename: str = Field(default="", description="Original document filename")
    page_number: int | None = Field(default=None, description="Page number of chunk if available")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Safe chunk metadata payload"
    )


class QueryRequest(BaseModel):
    """Raw-text retrieval request for external LLMs/chatbots."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Raw-text search query",
    )
    dataset_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional list of dataset IDs within the Knowledge Base to restrict search",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Maximum number of relevant chunks to retrieve",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score filter (cosine similarity, inclusive)",
    )
    filter_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional key-value metadata filters",
    )

    # Advanced Retrieval Options (Prompt 6)
    search_mode: Literal["dense", "sparse", "hybrid"] = Field(
        default="dense",
        description="Search mode: dense vector search, sparse lexical search, or hybrid RRF fusion.",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether to perform cross-encoder reranking on retrieved candidate pool.",
    )
    candidate_pool_size: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="Number of candidate chunks to retrieve prior to reranking/diversity (defaults to max(limit*2, 20)).",
    )
    reranker_model_id: str | None = Field(
        default=None,
        description="Optional override for local reranker model identifier.",
    )
    diversity_mode: Literal["none", "mmr"] = Field(
        default="none",
        description="Context diversity selection strategy (none or maximal marginal relevance).",
    )
    mmr_lambda: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="MMR diversity trade-off (1.0 = pure relevance, 0.0 = maximal diversity).",
    )
    max_context_tokens: int | None = Field(
        default=None,
        ge=50,
        le=32768,
        description="Maximum context token budget for assembled context string.",
    )
    max_tokens_per_chunk: int | None = Field(
        default=None,
        ge=10,
        le=8192,
        description="Maximum token budget per individual chunk before dropping or truncating.",
    )
    expand_neighbors: bool = Field(
        default=False,
        description="Whether to expand top chunks with adjacent chunks from the same document version.",
    )
    neighbor_window: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Number of adjacent chunks (before/after) to consider when expanding.",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_whitespace(cls, v: str) -> str:
        """Reject empty or whitespace-only queries."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("Query cannot be empty or whitespace only.")
        return stripped


class QueryResponse(BaseModel):
    """Search results payload returned to consuming external applications."""

    knowledge_base_id: str = Field(description="Target Knowledge Base identifier")
    query: str = Field(description="Original search query")
    total_results: int = Field(description="Count of returned ranked chunks")
    results: list[RetrievedChunk] = Field(
        default_factory=list, description="Ranked matching context passages"
    )
    assembled_context: str | None = Field(
        default=None, description="Formatted context string adhering to token budget"
    )
    total_context_tokens: int | None = Field(
        default=None, description="Estimated or exact token count of assembled context"
    )
    tokenizer_name: str | None = Field(
        default=None, description="Identifier of tokenizer used for token calculation"
    )
    stages_executed: list[str] = Field(
        default_factory=list, description="Stages executed in the retrieval pipeline"
    )
    reranking_fallback_used: bool = Field(
        default=False,
        description="Whether reranker fallback was triggered due to error/missing weights",
    )


# Backward-compatible schemas for legacy /api/v1/retrieval route
class RetrievalRequest(BaseModel):
    """Legacy request schema with knowledge_base_id in the body."""

    query: str = Field(min_length=1, max_length=2000, description="Raw-text search query")
    knowledge_base_id: uuid.UUID = Field(description="Target Knowledge Base identifier")
    dataset_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional subset of dataset IDs within the Knowledge Base",
    )
    limit: int = Field(default=5, ge=1, le=100, description="Maximum chunks to retrieve")
    score_threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Minimum similarity score filter"
    )
    filter_metadata: dict[str, Any] | None = Field(
        default=None, description="Key-value filters for chunk metadata"
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_whitespace(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Query cannot be empty or whitespace only.")
        return stripped


class RetrievalResponse(QueryResponse):
    """Legacy response schema matching QueryResponse."""

    pass
