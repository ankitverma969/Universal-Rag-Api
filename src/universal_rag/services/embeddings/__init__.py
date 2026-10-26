"""Local embedding abstractions and implementations."""

from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider
from universal_rag.services.embeddings.local import LocalEmbeddingService

__all__ = ["BaseLocalEmbeddingProvider", "LocalEmbeddingService"]
