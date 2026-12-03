"""Hybrid retrieval, search fusion, and reranking interfaces."""

from abc import ABC, abstractmethod
from typing import Any

from universal_rag.schemas.query import RetrievedChunk


class BaseRetriever(ABC):
    """Abstract interface for retrieval orchestrator."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        knowledge_base_id: str,
        dataset_ids: list[str] | None = None,
        limit: int = 10,
        score_threshold: float | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Perform retrieval using local query embedding and Qdrant similarity search."""


class BaseReranker(ABC):
    """Abstract interface for local cross-encoder or neural reranking."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank preliminary retrieved chunks to prioritize the most semantically relevant."""

    @abstractmethod
    async def rerank_with_status(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int = 5,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Rerank preliminary retrieved chunks, returning (reranked_chunks, fallback_used)."""
