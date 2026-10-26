"""Ingestion job repository for background tracking and atomic claims."""

import uuid
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.ingestion import IngestionJob, JobStatus
from universal_rag.db.repositories.base import BaseRepository


class IngestionJobRepository(BaseRepository[IngestionJob]):
    """Data access layer for ingestion jobs with atomic claim semantics."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(IngestionJob, session)

    async def get_latest_for_document(self, document_id: uuid.UUID) -> IngestionJob | None:
        """Fetch the most recent ingestion job associated with a document."""
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.created_at.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def claim_job(self, job_id: uuid.UUID) -> IngestionJob | None:
        """Atomically claim a queued job and transition it to RUNNING.

        Prevents concurrent duplicate processing across workers.
        Returns the claimed IngestionJob, or None if the job was already claimed or not queued.
        """
        stmt = (
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.status == JobStatus.QUEUED,
            )
            .values(status=JobStatus.RUNNING)
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_progress(
        self,
        job_id: uuid.UUID,
        progress_percentage: float,
        processed_chunks: int,
        total_chunks: int,
    ) -> IngestionJob | None:
        """Update job progress percentage and processed chunks counter."""
        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                progress_percentage=progress_percentage,
                processed_chunks=processed_chunks,
                total_chunks=total_chunks,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def mark_completed(self, job_id: uuid.UUID, total_chunks: int) -> IngestionJob | None:
        """Mark ingestion job as completed."""
        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                status=JobStatus.COMPLETED,
                progress_percentage=100.0,
                processed_chunks=total_chunks,
                total_chunks=total_chunks,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def mark_failed(
        self, job_id: uuid.UUID, error_details: dict[str, Any]
    ) -> IngestionJob | None:
        """Mark ingestion job as failed with safe diagnostic details."""
        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                status=JobStatus.FAILED,
                error_details=error_details,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()
