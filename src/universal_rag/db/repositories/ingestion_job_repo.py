"""Ingestion job repository for background tracking, atomic claims, and recovery."""

import inspect
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.ingestion import IngestionJob, JobStatus
from universal_rag.db.repositories.base import BaseRepository


class IngestionJobRepository(BaseRepository[IngestionJob]):
    """Data access layer for ingestion jobs with atomic claim and recovery semantics."""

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

    async def claim_job(
        self, job_id: uuid.UUID, lease_duration_seconds: int = 300
    ) -> IngestionJob | None:
        """Atomically claim a queued job or an expired running job and transition it to RUNNING.

        Prevents concurrent duplicate processing across workers.
        Returns the claimed IngestionJob, or None if the job is active with a valid lease or not claimable.
        """
        now = datetime.now(UTC)
        lease_expiry = now + timedelta(seconds=lease_duration_seconds)

        # Job is claimable if:
        # 1. status is QUEUED and (next_retry_at is null or next_retry_at <= now)
        # 2. OR status is RUNNING and lease_expires_at is expired and retry_count < max_retries
        claimable_condition = or_(
            (IngestionJob.status == JobStatus.QUEUED)
            & (IngestionJob.next_retry_at.is_(None) | (IngestionJob.next_retry_at <= now)),
            (IngestionJob.status == JobStatus.RUNNING)
            & (IngestionJob.lease_expires_at < now)
            & (IngestionJob.retry_count < IngestionJob.max_retries),
        )

        stmt = (
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                claimable_condition,
            )
            .values(
                status=JobStatus.RUNNING,
                lease_expires_at=lease_expiry,
                heartbeat_at=now,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        if inspect.isawaitable(result):
            result = await result
        res = result.scalar_one_or_none()
        if inspect.isawaitable(res):
            res = await res
        return res

    async def heartbeat(
        self, job_id: uuid.UUID, lease_duration_seconds: int = 300
    ) -> IngestionJob | None:
        """Extend lease and update heartbeat for an active running job."""
        now = datetime.now(UTC)
        lease_expiry = now + timedelta(seconds=lease_duration_seconds)

        stmt = (
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.status == JobStatus.RUNNING,
            )
            .values(
                heartbeat_at=now,
                lease_expires_at=lease_expiry,
            )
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
        lease_duration_seconds: int = 300,
    ) -> IngestionJob | None:
        """Update job progress percentage, processed chunks counter, and extend lease."""
        now = datetime.now(UTC)
        lease_expiry = now + timedelta(seconds=lease_duration_seconds)

        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                progress_percentage=progress_percentage,
                processed_chunks=processed_chunks,
                total_chunks=total_chunks,
                heartbeat_at=now,
                lease_expires_at=lease_expiry,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def mark_completed(self, job_id: uuid.UUID, total_chunks: int) -> IngestionJob | None:
        """Mark ingestion job as completed and clear lease."""
        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                status=JobStatus.COMPLETED,
                progress_percentage=100.0,
                processed_chunks=total_chunks,
                total_chunks=total_chunks,
                lease_expires_at=None,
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
                lease_expires_at=None,
            )
            .returning(IngestionJob)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def record_failure(
        self,
        job_id: uuid.UUID,
        error_category: str,
        error_message: str,
        is_permanent: bool = False,
        backoff_base_seconds: int = 10,
    ) -> IngestionJob | None:
        """Record job failure.

        If permanent or retries exhausted, transitions to FAILED.
        If transient with retries remaining, increments retry count, applies exponential backoff,
        and re-enqueues the job.
        """
        job = await self.get_by_id(job_id)
        if job is None:
            return None

        now = datetime.now(UTC)
        error_payload: dict[str, Any] = {
            "category": error_category,
            "message": error_message,
            "timestamp": now.isoformat(),
        }

        # Check if retryable
        if not is_permanent and (job.retry_count + 1 < job.max_retries):
            new_retry_count = job.retry_count + 1
            backoff_seconds = min(300, (2**new_retry_count) * backoff_base_seconds)
            next_retry = now + timedelta(seconds=backoff_seconds)
            error_payload["retry_count"] = new_retry_count
            error_payload["next_retry_in_seconds"] = backoff_seconds

            stmt = (
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(
                    status=JobStatus.QUEUED,
                    retry_count=new_retry_count,
                    next_retry_at=next_retry,
                    error_category=error_category,
                    error_details=error_payload,
                    lease_expires_at=None,
                )
                .returning(IngestionJob)
            )
        else:
            # Permanent failure or retries exhausted
            error_payload["retry_count"] = job.retry_count
            error_payload["exhausted"] = True
            stmt = (
                update(IngestionJob)
                .where(IngestionJob.id == job_id)
                .values(
                    status=JobStatus.FAILED,
                    error_category=error_category,
                    error_details=error_payload,
                    lease_expires_at=None,
                )
                .returning(IngestionJob)
            )

        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def find_recoverable_jobs(
        self, limit: int = 10, undispatched_timeout_seconds: int = 60
    ) -> list[IngestionJob]:
        """Find jobs that are stuck in QUEUED or RUNNING with expired leases."""
        now = datetime.now(UTC)
        undispatched_cutoff = now - timedelta(seconds=undispatched_timeout_seconds)

        stmt = (
            select(IngestionJob)
            .where(
                or_(
                    # Undispatched queued jobs (older than timeout, retry due or never retried)
                    (IngestionJob.status == JobStatus.QUEUED)
                    & (IngestionJob.next_retry_at.is_(None) | (IngestionJob.next_retry_at <= now))
                    & (IngestionJob.created_at <= undispatched_cutoff),
                    # Running jobs whose lease expired and have retries remaining
                    (IngestionJob.status == JobStatus.RUNNING)
                    & (IngestionJob.lease_expires_at < now)
                    & (IngestionJob.retry_count < IngestionJob.max_retries),
                )
            )
            .order_by(IngestionJob.created_at.asc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def find_runnable_jobs(self, limit: int = 10) -> list[IngestionJob]:
        """Find all jobs ready for immediate dispatch or recovery by a worker loop."""
        now = datetime.now(UTC)

        stmt = (
            select(IngestionJob)
            .where(
                or_(
                    # Queued jobs ready for processing (retry time elapsed or initial run)
                    (IngestionJob.status == JobStatus.QUEUED)
                    & (IngestionJob.next_retry_at.is_(None) | (IngestionJob.next_retry_at <= now)),
                    # Running jobs whose lease has expired and have retries remaining
                    (IngestionJob.status == JobStatus.RUNNING)
                    & (IngestionJob.lease_expires_at < now)
                    & (IngestionJob.retry_count < IngestionJob.max_retries),
                )
            )
            .order_by(IngestionJob.created_at.asc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_job_counts(self) -> dict[str, int]:
        """Return counts of jobs grouped by status for observability metrics."""
        stmt = select(IngestionJob.status, func.count(IngestionJob.id)).group_by(
            IngestionJob.status
        )
        result = await self.session.execute(stmt)
        counts = {row[0]: row[1] for row in result.all()}
        return {
            JobStatus.QUEUED: counts.get(JobStatus.QUEUED, 0),
            JobStatus.RUNNING: counts.get(JobStatus.RUNNING, 0),
            JobStatus.COMPLETED: counts.get(JobStatus.COMPLETED, 0),
            JobStatus.FAILED: counts.get(JobStatus.FAILED, 0),
            JobStatus.CANCELLED: counts.get(JobStatus.CANCELLED, 0),
        }
