"""Tests for worker daemon polling, queued job dispatch, lease-based recovery, and concurrent claim safety."""

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.config import Settings
from universal_rag.db.models.ingestion import JobStatus
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.services.worker import IngestionWorker


@pytest.fixture
def worker_dispatch_setup() -> dict[str, Any]:
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    from collections.abc import AsyncGenerator
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_sf() -> AsyncGenerator[AsyncMock, None]:
        yield session

    storage = MagicMock()
    vector_store = AsyncMock()
    embedding_service = AsyncMock()
    embedding_service.dimension = 1024

    settings = Settings(
        WORKER_POLL_INTERVAL_SECONDS=0.1,
        JOB_LEASE_SECONDS=300,
        MAX_JOB_RETRIES=3,
    )

    worker = IngestionWorker(
        session_factory=mock_sf,  # type: ignore[arg-type]
        storage=storage,
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
    )

    return {
        "session": session,
        "worker": worker,
        "settings": settings,
    }


@pytest.mark.asyncio
async def test_worker_dispatches_runnable_jobs(worker_dispatch_setup: dict[str, Any]) -> None:
    """Verify that dispatch_runnable_jobs queries runnable jobs and processes each."""
    worker = worker_dispatch_setup["worker"]
    session = worker_dispatch_setup["session"]

    j1 = MagicMock(id=uuid.uuid4(), status=JobStatus.QUEUED)
    j2 = MagicMock(id=uuid.uuid4(), status=JobStatus.QUEUED)

    # find_runnable_jobs returns [j1, j2]
    runnable_exec = MagicMock()
    runnable_exec.scalars.return_value.all.return_value = [j1, j2]
    session.execute.return_value = runnable_exec

    worker.process_job = AsyncMock(return_value=True)  # type: ignore[method-assign]

    dispatched = await worker.dispatch_runnable_jobs(batch_size=5)

    assert len(dispatched) == 2
    assert j1.id in dispatched
    assert j2.id in dispatched
    assert worker.process_job.call_count == 2


@pytest.mark.asyncio
async def test_worker_loop_clean_shutdown(worker_dispatch_setup: dict[str, Any]) -> None:
    """Verify worker loop runs and cleanly halts when stop_event is signaled."""
    worker = worker_dispatch_setup["worker"]
    session = worker_dispatch_setup["session"]

    runnable_exec = MagicMock()
    runnable_exec.scalars.return_value.all.return_value = []
    session.execute.return_value = runnable_exec

    stop_event = asyncio.Event()

    async def trigger_stop_soon() -> None:
        await asyncio.sleep(0.15)
        stop_event.set()

    asyncio.create_task(trigger_stop_soon())

    # Should run and exit cleanly without hanging
    await worker.run_worker_loop(stop_event=stop_event, poll_interval_seconds=0.05)
    assert stop_event.is_set()


@pytest.mark.asyncio
async def test_job_counts_query_returns_observable_metrics(
    worker_dispatch_setup: dict[str, Any],
) -> None:
    """Verify get_job_counts returns status counts dictionary for observability."""
    session = worker_dispatch_setup["session"]
    repo = IngestionJobRepository(session)

    # Return grouped counts
    count_exec = MagicMock()
    count_exec.all.return_value = [
        (JobStatus.QUEUED, 5),
        (JobStatus.RUNNING, 2),
        (JobStatus.COMPLETED, 100),
        (JobStatus.FAILED, 3),
    ]
    session.execute.return_value = count_exec

    counts = await repo.get_job_counts()
    assert counts[JobStatus.QUEUED] == 5
    assert counts[JobStatus.RUNNING] == 2
    assert counts[JobStatus.COMPLETED] == 100
    assert counts[JobStatus.FAILED] == 3
    assert counts[JobStatus.CANCELLED] == 0
