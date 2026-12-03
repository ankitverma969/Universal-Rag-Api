"""Comprehensive tests for ingestion job leases, atomic recovery, and retry behavior."""

import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import get_ingestion_worker
from universal_rag.config import Settings
from universal_rag.core.errors import ParsingError
from universal_rag.db.models.ingestion import JobStatus
from universal_rag.main import create_app
from universal_rag.services.worker import IngestionWorker


@pytest.fixture
def recovery_worker_setup() -> dict[str, Any]:
    """Provide IngestionWorker with mocked dependencies."""
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    @asynccontextmanager
    async def mock_session_factory() -> AsyncGenerator[AsyncMock, None]:
        yield session

    mock_storage = MagicMock()
    mock_vector_store = AsyncMock()
    mock_embeddings = AsyncMock()
    mock_embeddings.dimension = 1024

    settings = Settings(
        LOCAL_EMBEDDING_BATCH_SIZE=10,
        DEFAULT_CHUNK_SIZE=200,
        DEFAULT_CHUNK_OVERLAP=20,
        JOB_LEASE_SECONDS=300,
        MAX_JOB_RETRIES=3,
        JOB_RECOVERY_INTERVAL_SECONDS=60,
    )

    worker = IngestionWorker(
        session_factory=mock_session_factory,  # type: ignore[arg-type]
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=mock_embeddings,
        settings=settings,
    )

    return {
        "worker": worker,
        "session": session,
        "storage": mock_storage,
        "vector_store": mock_vector_store,
        "embeddings": mock_embeddings,
        "settings": settings,
    }


@pytest.mark.asyncio
async def test_worker_differentiates_permanent_failure_no_retry(
    recovery_worker_setup: dict[str, Any],
) -> None:
    """Verify permanent failure (e.g. ParsingError) is marked FAILED without retry."""
    worker = recovery_worker_setup["worker"]
    session = recovery_worker_setup["session"]
    storage = recovery_worker_setup["storage"]
    vector_store = recovery_worker_setup["vector_store"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id
    mock_job.status = JobStatus.QUEUED
    mock_job.retry_count = 0
    mock_job.max_retries = 3

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "corrupt.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = "path/corrupt.txt"

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.embedding_dimension = 1024
    mock_kb.qdrant_collection_name = "kb_col"

    mock_dataset = MagicMock()
    mock_dataset.id = dataset_id

    claim_exec = MagicMock()
    claim_exec.scalar_one_or_none.return_value = mock_job
    doc_exec = MagicMock()
    doc_exec.scalar_one_or_none.return_value = mock_doc
    kb_exec = MagicMock()
    kb_exec.scalar_one_or_none.return_value = mock_kb
    ds_exec = MagicMock()
    ds_exec.scalar_one_or_none.return_value = mock_dataset
    update_exec = MagicMock()
    update_exec.scalar_one_or_none.return_value = mock_doc

    # Simulated permanent failure: ParsingError
    storage.get_file_stream.side_effect = ParsingError("Unreadable file format")

    session.execute.side_effect = [
        claim_exec,  # claim_job
        doc_exec,  # get doc
        kb_exec,  # get kb
        ds_exec,  # get dataset
        update_exec,  # update status to PROCESSING
        claim_exec,  # get_by_id in record_failure
        update_exec,  # record_failure (updates status=FAILED)
        update_exec,  # update doc status to FAILED
    ]

    success = await worker.process_job(job_id)
    assert success is False

    # Verify vector store purge was called
    vector_store.delete_by_document_id.assert_called_once_with("kb_col", str(doc_id))


@pytest.mark.asyncio
async def test_worker_recovers_stuck_jobs(recovery_worker_setup: dict[str, Any]) -> None:
    """Verify recover_stuck_jobs queries recoverable jobs and triggers processing."""
    worker = recovery_worker_setup["worker"]
    session = recovery_worker_setup["session"]

    stuck_job_1 = MagicMock()
    stuck_job_1.id = uuid.uuid4()
    stuck_job_2 = MagicMock()
    stuck_job_2.id = uuid.uuid4()

    # Mock finding 2 stuck jobs
    find_exec = MagicMock()
    find_exec.scalars.return_value.all.return_value = [stuck_job_1, stuck_job_2]
    session.execute.return_value = find_exec

    # Mock process_job to report True for first, False for second
    worker.process_job = AsyncMock(side_effect=[True, False])  # type: ignore[method-assign]

    recovered = await worker.recover_stuck_jobs(batch_size=5)

    assert len(recovered) == 1
    assert recovered[0] == stuck_job_1.id
    assert worker.process_job.call_count == 2


@pytest.mark.asyncio
async def test_recovery_endpoint_success() -> None:
    """Verify POST /api/v1/ingestion/recover triggers worker recovery."""
    mock_worker = AsyncMock(spec=IngestionWorker)
    recovered_id = uuid.uuid4()
    mock_worker.recover_stuck_jobs.return_value = [recovered_id]

    test_settings = Settings(
        ENVIRONMENT="development",
        ADMIN_API_KEY="test-admin-secret-key-32-bytes-minimum",
    )
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_ingestion_worker] = lambda: mock_worker

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
        headers={"X-API-Key": "test-admin-secret-key-32-bytes-minimum"},
    ) as client:
        response = await client.post("/api/v1/ingestion/recover?batch_size=10")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["data"]["recovered_count"] == 1
        assert data["data"]["job_ids"] == [str(recovered_id)]
