"""Ingestion workflow contracts and orchestration interfaces."""

import uuid
from abc import ABC, abstractmethod


class BaseIngestionOrchestrator(ABC):
    """Abstract interface for document ingestion pipelines.

    PostgreSQL and Qdrant participate in a distributed workflow without atomic transactions.
    Implementations must enforce:
    1. Idempotency: Duplicate submissions or retries safely resume or replace chunks.
    2. Consistency: Document status remains 'processing' until Qdrant confirms vector indexing.
    3. Rollback/Cleanup: Failed jobs delete orphan vectors or mark document as 'failed'.
    """

    @abstractmethod
    async def process_document(
        self,
        job_id: uuid.UUID,
        dataset_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> None:
        """Execute document extraction, chunking, embedding, and vector upsert."""

    @abstractmethod
    async def rollback_document(
        self,
        dataset_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> None:
        """Purge indexed vectors and reset document status upon unrecoverable failure."""
