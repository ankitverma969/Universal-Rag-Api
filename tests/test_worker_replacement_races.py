"""Deterministic race condition and failure injection tests for worker and document replacement.

Tests:
1. Ingestion failure during document replacement preserves active v1 vectors in Qdrant (does NOT purge with delete_by_document_id).
2. Stale worker attempting to activate an older document version is rejected and does not overwrite newer active version.
3. Two workers racing to claim the same job: exactly one succeeds, the other gets None.
4. Lease expiry and recovery: an expired running job is successfully reclaimed by a subsequent worker.
"""

import io
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.config import Settings
from universal_rag.core.errors import ParsingError
from universal_rag.db.models.document import DocumentStatus
from universal_rag.db.models.ingestion import IngestionJob, JobStatus
from universal_rag.db.repositories.document_repo import DocumentRepository
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.services.worker import IngestionWorker


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        ADMIN_API_KEY="test_admin_key_12345",
        JOB_LEASE_SECONDS=30,
        MAX_JOB_RETRIES=3,
    )


@pytest.mark.asyncio
async def test_concurrent_workers_claim_same_job_race(test_settings: Settings) -> None:
    """Verify that when two workers attempt to claim the exact same job, only one succeeds."""
    job_id = uuid.uuid4()
    mock_session = AsyncMock()
    repo = IngestionJobRepository(mock_session)

    # Worker 1 gets the job row
    claimed_job = IngestionJob(
        id=job_id,
        knowledge_base_id=uuid.uuid4(),
        dataset_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        status=JobStatus.RUNNING,
    )

    # First call returns claimed_job, second concurrent call returns None (0 rows updated)
    res_worker1 = MagicMock()
    res_worker1.scalar_one_or_none.return_value = claimed_job

    res_worker2 = MagicMock()
    res_worker2.scalar_one_or_none.return_value = None

    mock_session.execute.side_effect = [res_worker1, res_worker2]

    claim1 = await repo.claim_job(job_id)
    claim2 = await repo.claim_job(job_id)

    assert claim1 is not None
    assert claim1.id == job_id
    assert claim2 is None


@pytest.mark.asyncio
async def test_lease_expiry_allows_reclaim(test_settings: Settings) -> None:
    """Verify that an expired running job can be reclaimed by a worker."""
    job_id = uuid.uuid4()
    mock_session = AsyncMock()
    repo = IngestionJobRepository(mock_session)

    reclaimed_job = IngestionJob(
        id=job_id,
        knowledge_base_id=uuid.uuid4(),
        dataset_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        status=JobStatus.RUNNING,
        retry_count=1,
    )
    res = MagicMock()
    res.scalar_one_or_none.return_value = reclaimed_job
    mock_session.execute.return_value = res

    claim = await repo.claim_job(job_id)
    assert claim is not None
    assert claim.retry_count == 1


@pytest.mark.asyncio
async def test_failed_replacement_preserves_active_v1_vectors(test_settings: Settings) -> None:
    """REGRESSION TEST: A failed replacement job must delete ONLY the unactivated target_version points.

    It must NOT call delete_by_document_id which destroys the active version 1 vectors in Qdrant!
    """
    job_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.document_id = doc_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = ds_id
    mock_job.target_version = 2
    mock_job.target_file_path = f"{ds_id}/new_v2.txt"

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.version = 1
    mock_doc.file_path = f"{ds_id}/original_v1.txt"
    mock_doc.status = DocumentStatus.INDEXED
    mock_doc.filename = "doc.txt"

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.qdrant_collection_name = "test_kb_collection"

    mock_ds = MagicMock()
    mock_ds.id = ds_id

    mock_session = AsyncMock()
    mock_session_factory = MagicMock(return_value=mock_session)
    mock_session.__aenter__.return_value = mock_session

    claim_exec = MagicMock()
    claim_exec.scalar_one_or_none.return_value = mock_job

    doc_exec = MagicMock()
    doc_exec.scalar_one_or_none.return_value = mock_doc

    kb_exec = MagicMock()
    kb_exec.scalar_one_or_none.return_value = mock_kb

    ds_exec = MagicMock()
    ds_exec.scalar_one_or_none.return_value = mock_ds

    fail_job_exec = MagicMock()
    fail_job_exec.scalar_one_or_none.return_value = mock_job

    mock_session.execute.side_effect = [
        claim_exec,
        doc_exec,
        kb_exec,
        ds_exec,
        doc_exec,
        fail_job_exec,
    ]

    mock_storage = MagicMock()
    mock_storage.get_file_stream.side_effect = ParsingError("Failed to parse replacement document")

    mock_vector_store = AsyncMock()
    mock_embed = AsyncMock()

    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=mock_embed,
        settings=test_settings,
    )

    res = await worker.process_job(job_id)
    assert res is False

    # The worker MUST delete version 2 vectors specifically, NOT call delete_by_document_id!
    mock_vector_store.delete_by_document_version.assert_awaited_once_with(
        "test_kb_collection", str(doc_id), version=2
    )
    mock_vector_store.delete_by_document_id.assert_not_called()


@pytest.mark.asyncio
async def test_stale_worker_activation_rejection(test_settings: Settings) -> None:
    """REGRESSION TEST: A stale worker attempting to activate version 1 when version 2 is active must be rejected."""
    doc_id = uuid.uuid4()
    mock_session = AsyncMock()
    doc_repo = DocumentRepository(mock_session)

    # When version in DB is already 2, activate_version(v=1) matches 0 rows and returns None
    exec_res = MagicMock()
    exec_res.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = exec_res

    activated = await doc_repo.activate_version(
        document_id=doc_id,
        version=1,
        file_path="path/v1.txt",
        chunk_count=10,
    )
    assert activated is None


@pytest.mark.asyncio
async def test_worker_process_job_aborts_when_superseded_before_activation(
    test_settings: Settings,
) -> None:
    """Verify that worker cleanly aborts and purges vectors if another worker activated a newer version."""
    job_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.document_id = doc_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = ds_id
    mock_job.target_version = 1
    mock_job.target_file_path = f"{ds_id}/file.txt"

    mock_job.retry_count = 0
    mock_job.max_retries = 3

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.version = 1
    mock_doc.file_path = f"{ds_id}/file.txt"
    mock_doc.status = DocumentStatus.PROCESSING
    mock_doc.filename = "file.txt"
    mock_doc.metadata_payload = {}

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.qdrant_collection_name = "test_col"
    mock_kb.embedding_dimension = 1024

    mock_ds = MagicMock()
    mock_ds.id = ds_id

    # Simulated SQL execution dispatcher
    async def fake_execute(stmt: Any, *args: Any, **kwargs: Any) -> Any:
        res = MagicMock()
        # Compile statement to string to inspect SQL
        sql_str = str(stmt)
        if "UPDATE documents" in sql_str:
            # Stale activation fails because version condition is not met
            res.scalar_one_or_none.return_value = None
        elif "documents" in sql_str:
            res.scalar_one_or_none.return_value = mock_doc
        elif "knowledge_bases" in sql_str:
            res.scalar_one_or_none.return_value = mock_kb
        elif "datasets" in sql_str:
            res.scalar_one_or_none.return_value = mock_ds
        elif "ingestion_jobs" in sql_str:
            res.scalar_one_or_none.return_value = mock_job
        else:
            res.scalar_one_or_none.return_value = None
        return res

    mock_session = AsyncMock()
    mock_session.execute = fake_execute
    mock_session_factory = MagicMock(return_value=mock_session)
    mock_session.__aenter__.return_value = mock_session

    mock_storage = MagicMock()
    mock_storage.get_file_stream.return_value = io.BytesIO(
        b"Test content for stale activation test"
    )
    mock_vector_store = AsyncMock()
    mock_embed = MagicMock()
    mock_embed.embed_documents = AsyncMock(return_value=[[0.1] * 1024])

    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=mock_embed,
        settings=test_settings,
    )

    success = await worker.process_job(job_id)
    assert success is False

    # The worker must have purged the vectors it indexed for target_version
    mock_vector_store.delete_by_document_version.assert_awaited_once_with(
        "test_col", str(doc_id), version=1
    )
