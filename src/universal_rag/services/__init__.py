"""Application services and interfaces."""

from universal_rag.services.chunking.base import BaseChunker, DocumentChunk
from universal_rag.services.crawler.base import BaseWebCrawler, CrawledPage
from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.ingestion import BaseIngestionOrchestrator
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument
from universal_rag.services.retrieval.base import BaseReranker, BaseRetriever

__all__ = [
    "BaseChunker",
    "BaseDocumentParser",
    "BaseIngestionOrchestrator",
    "BaseLocalEmbeddingProvider",
    "BaseReranker",
    "BaseRetriever",
    "BaseWebCrawler",
    "CrawledPage",
    "DocumentChunk",
    "LocalEmbeddingService",
    "ParsedDocument",
]
