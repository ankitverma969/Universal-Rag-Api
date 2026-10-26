"""Repository pattern implementations."""

from universal_rag.db.repositories.base import BaseRepository
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.document_repo import DocumentRepository
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository

__all__ = [
    "BaseRepository",
    "DatasetRepository",
    "DocumentRepository",
    "IngestionJobRepository",
    "KnowledgeBaseRepository",
]
