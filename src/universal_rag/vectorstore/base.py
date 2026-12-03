"""Abstract vector store interface and data structures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class VectorPoint:
    """Represents an embedded text chunk with structured metadata for vector indexing."""

    id: str
    vector: list[float]
    knowledge_base_id: str
    dataset_id: str
    document_id: str
    chunk_index: int
    content: str
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """Convert fields into a uniform Qdrant payload dictionary."""
        return {
            "knowledge_base_id": self.knowledge_base_id,
            "dataset_id": self.dataset_id,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "version": self.version,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass
class VectorSearchResult:
    """Retrieved vector result with similarity score and metadata payload."""

    id: str
    score: float
    knowledge_base_id: str
    dataset_id: str
    document_id: str
    chunk_index: int
    content: str
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract vector store interface separating retrieval storage from transactional metadata."""

    @abstractmethod
    async def collection_exists(self, collection_name: str) -> bool:
        """Check if a vector collection exists."""

    @abstractmethod
    async def get_collection_dimension(self, collection_name: str) -> int | None:
        """Return the configured vector dimension of an existing collection."""

    @abstractmethod
    async def ensure_collection(
        self, collection_name: str, dimension: int, distance: str = "Cosine"
    ) -> None:
        """Create or verify a vector collection with the specified dimensions."""

    @abstractmethod
    async def delete_collection(self, collection_name: str) -> bool:
        """Remove a collection and all contained vectors."""

    @abstractmethod
    async def upsert(self, collection_name: str, points: list[VectorPoint]) -> None:
        """Insert or replace vector points idempotently."""

    @abstractmethod
    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        dataset_ids: list[str] | None = None,
        score_threshold: float | None = None,
        filter_criteria: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Perform nearest-neighbor vector similarity search with optional payload filtering."""

    @abstractmethod
    async def sparse_search(
        self,
        collection_name: str,
        query_text: str,
        limit: int = 10,
        dataset_ids: list[str] | None = None,
        filter_criteria: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Perform lexical/BM25 keyword search on document chunks."""

    @abstractmethod
    async def delete_by_document_id(self, collection_name: str, document_id: str) -> None:
        """Remove all vector chunks belonging to a document."""

    @abstractmethod
    async def delete_by_document_version(
        self,
        collection_name: str,
        document_id: str,
        version: int | None = None,
        older_than_version: int | None = None,
    ) -> None:
        """Remove vector chunks for a specific document version or older versions."""

    @abstractmethod
    async def delete_by_dataset_id(self, collection_name: str, dataset_id: str) -> None:
        """Remove all vector chunks belonging to a dataset."""

    @abstractmethod
    async def health_check(self, timeout: float = 3.0) -> tuple[bool, float, str | None]:
        """Verify vector database connectivity and return (is_healthy, latency_ms, error)."""
