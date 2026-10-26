"""Tests for background ingestion worker, atomic job claims, and Qdrant upserts."""

import io
import uuid
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.config import Settings
from universal_rag.db.models.ingestion import JobStatus
from universal_rag.services.worker import IngestionWorker


@pytest.fixture
def worker_setup() -> dict[str, Any]:
    """Provide mocked dependencies for IngestionWorker testing."""
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    from collections.abc import AsyncGenerator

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
    }


@pytest.mark.asyncio
async def test_worker_cannot_claim_already_claimed_job(worker_setup: dict[str, Any]) -> None:
    """Verify that if a job is not in QUEUED state, claim_job returns False."""
    worker = worker_setup["worker"]
    session = worker_setup["session"]

    # IngestionJobRepository.claim_job returns None when job is not queued
    session.execute.return_value.scalar_one_or_none.return_value = None

    result = await worker.process_job(uuid.uuid4())
    assert result is False


@pytest.mark.asyncio
async def test_worker_end_to_end_successful_indexing(worker_setup: dict[str, Any]) -> None:
    """Verify successful end-to-end processing chunks, embeds, upserts, and updates state."""
    worker = worker_setup["worker"]
    session = worker_setup["session"]
    storage = worker_setup["storage"]
    vector_store = worker_setup["vector_store"]
    embeddings = worker_setup["embeddings"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    # Mock claimed IngestionJob
    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id
    mock_job.status = JobStatus.QUEUED

    # Mock Document
    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "guide.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = f"{dataset_id}/guide.txt"
    mock_doc.metadata_payload = {}

    # Mock KnowledgeBase
    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.embedding_dimension = 1024
    mock_kb.qdrant_collection_name = "kb_guide_collection"

    # Mock Dataset
    mock_dataset = MagicMock()
    mock_dataset.id = dataset_id

    # Mock repository lookups:
    # 1st call (claim_job): mock_job
    # subsequent calls: get_by_id for doc, kb, dataset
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

    session.execute.side_effect = [
        claim_exec,  # claim_job
        doc_exec,  # get doc
        kb_exec,  # get kb
        ds_exec,  # get dataset
        update_exec,  # update_status (processing)
        update_exec,  # update_progress (0%)
        update_exec,  # update_progress (100%)
        update_exec,  # update_status (indexed)
        update_exec,  # mark_completed
    ]

    # Mock storage returning readable stream with 2 chunks (chunk_size=200 in worker_setup)
    p1 = b"Paragraph 1 has content under limit. " + b"A" * 80 + b"\n\n"
    p2 = b"Paragraph 2 has content under limit. " + b"B" * 80
    storage.get_file_stream.return_value = io.BytesIO(p1 + p2)

    # Mock embedding service returning valid 1024-dim vectors
    embeddings.embed_documents.side_effect = lambda texts: [[0.01] * 1024 for _ in texts]

    success = await worker.process_job(job_id)

    assert success is True
    # Ensure vector store upsert was called with correct collection name
    vector_store.upsert.assert_called_once()
    args, _ = vector_store.upsert.call_args
    assert args[0] == "kb_guide_collection"
    points = args[1]
    assert len(points) == 2
    assert points[0].knowledge_base_id == str(kb_id)
    assert points[0].document_id == str(doc_id)
    assert points[0].chunk_index == 0


@pytest.mark.asyncio
async def test_worker_fails_and_cleans_up_on_dimension_mismatch(
    worker_setup: dict[str, Any],
) -> None:
    """Verify worker rejects mismatched vector dimension and triggers compensating vector purge."""
    worker = worker_setup["worker"]
    session = worker_setup["session"]
    storage = worker_setup["storage"]
    vector_store = worker_setup["vector_store"]
    embeddings = worker_setup["embeddings"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "test.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = "path/test.txt"
    mock_doc.metadata_payload = {}

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.embedding_dimension = 1024  # Expected dimension is 1024
    mock_kb.qdrant_collection_name = "kb_test_col"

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

    session.execute.side_effect = [
        claim_exec,
        doc_exec,
        kb_exec,
        ds_exec,
        update_exec,
        update_exec,
        update_exec,  # update_status (failed)
        update_exec,  # mark_failed
    ]

    storage.get_file_stream.return_value = io.BytesIO(b"Valid text content.")

    # Mismatch: return 512 dimensions instead of 1024!
    embeddings.embed_documents.return_value = [[0.01] * 512]

    success = await worker.process_job(job_id)

    assert success is False
    # Verify compensating delete was called on Qdrant
    vector_store.delete_by_document_id.assert_called_once_with("kb_test_col", str(doc_id))


@pytest.mark.asyncio
async def test_worker_rejects_nan_values_in_vectors(worker_setup: dict[str, Any]) -> None:
    """Verify worker rejects vectors containing NaN or Inf values."""
    worker = worker_setup["worker"]
    session = worker_setup["session"]
    storage = worker_setup["storage"]
    vector_store = worker_setup["vector_store"]
    embeddings = worker_setup["embeddings"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "test.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = "path/test.txt"
    mock_doc.metadata_payload = {}

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.embedding_dimension = 1024
    mock_kb.qdrant_collection_name = "kb_test_col"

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

    session.execute.side_effect = [
        claim_exec,
        doc_exec,
        kb_exec,
        ds_exec,
        update_exec,
        update_exec,
        update_exec,
        update_exec,
    ]

    storage.get_file_stream.return_value = io.BytesIO(b"Valid text content.")

    # Vector with float('nan')
    nan_vector = [0.01] * 1023 + [float("nan")]
    embeddings.embed_documents.return_value = [nan_vector]

    success = await worker.process_job(job_id)

    assert success is False
    vector_store.delete_by_document_id.assert_called_once_with("kb_test_col", str(doc_id))
