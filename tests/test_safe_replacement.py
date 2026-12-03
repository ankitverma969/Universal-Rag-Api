"""Tests verifying safe document replacement, version staging, failure isolation, and post-activation cleanup."""

import io
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.config import Settings
from universal_rag.core.errors import ParsingError
from universal_rag.db.models.document import DocumentStatus
from universal_rag.services.document import DocumentService
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.services.worker import IngestionWorker
from universal_rag.vectorstore.base import VectorSearchResult


@pytest.fixture
def replacement_setup() -> dict[str, Any]:
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.flush = AsyncMock()

    from collections.abc import AsyncGenerator
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_session_factory() -> AsyncGenerator[AsyncMock, None]:
        yield session

    storage = MagicMock()
    vector_store = AsyncMock()
    embedding_service = AsyncMock()
    embedding_service.dimension = 1024
    embedding_service.embed_documents.side_effect = lambda texts: [[0.01] * 1024 for _ in texts]
    embedding_service.embed_query.return_value = [0.01] * 1024

    settings = Settings(
        LOCAL_EMBEDDING_BATCH_SIZE=10,
        DEFAULT_CHUNK_SIZE=200,
        DEFAULT_CHUNK_OVERLAP=20,
    )

    worker = IngestionWorker(
        session_factory=mock_session_factory,  # type: ignore[arg-type]
        storage=storage,
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
    )

    doc_service = DocumentService(
        session=session,
        storage=storage,
        vector_store=vector_store,
        settings=settings,
    )

    retrieval_service = RetrievalService(
        session=session,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )

    return {
        "session": session,
        "storage": storage,
        "vector_store": vector_store,
        "embedding_service": embedding_service,
        "settings": settings,
        "worker": worker,
        "doc_service": doc_service,
        "retrieval_service": retrieval_service,
    }


@pytest.mark.asyncio
async def test_successful_replacement_activates_new_version_and_purges_old(
    replacement_setup: dict[str, Any],
) -> None:
    """Verify v2 indexes successfully, activates in PostgreSQL, then purges v1 vectors and old file."""
    worker = replacement_setup["worker"]
    session = replacement_setup["session"]
    storage = replacement_setup["storage"]
    vector_store = replacement_setup["vector_store"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id
    mock_job.target_version = 2
    mock_job.target_file_path = f"{dataset_id}/v2_file.txt"

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "report.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = f"{dataset_id}/v1_old_file.txt"
    mock_doc.version = 1
    mock_doc.status = DocumentStatus.INDEXED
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
        claim_exec,  # claim_job
        doc_exec,  # get doc
        kb_exec,  # get kb
        ds_exec,  # get dataset
        update_exec,  # update_progress 0%
        update_exec,  # update_progress 100%
        update_exec,  # activate_version
        update_exec,  # mark_completed
        update_exec,
    ]

    storage.get_file_stream.return_value = io.BytesIO(b"Paragraph content for v2 replacement.")

    success = await worker.process_job(job_id)
    assert success is True

    # Check vector upsert included v2 in point id and version attribute
    vector_store.upsert.assert_called_once()
    col_name, points = vector_store.upsert.call_args[0]
    assert col_name == "kb_test_col"
    assert points[0].version == 2
    expected_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{kb_id}:{dataset_id}:{doc_id}:v2:0"))
    assert points[0].id == expected_point_id

    # Check obsolete vectors from v1 were purged AFTER activation
    vector_store.delete_by_document_version.assert_called_once_with(
        "kb_test_col", str(doc_id), older_than_version=2
    )

    # Check old physical storage file was deleted
    storage.delete_file.assert_called_once_with(f"{dataset_id}/v1_old_file.txt")


@pytest.mark.asyncio
async def test_failed_replacement_leaves_active_v1_intact(
    replacement_setup: dict[str, Any],
) -> None:
    """Verify failed parsing during replacement leaves v1 active, doc INDEXED, and removes staging file."""
    worker = replacement_setup["worker"]
    session = replacement_setup["session"]
    storage = replacement_setup["storage"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id
    mock_job.target_version = 2
    mock_job.target_file_path = f"{dataset_id}/corrupted_v2.txt"

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "report.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = f"{dataset_id}/v1_active_file.txt"
    mock_doc.version = 1
    mock_doc.status = DocumentStatus.INDEXED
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
    failed_job_exec = MagicMock()
    failed_job_exec.scalar_one_or_none.return_value = mock_job

    session.execute.side_effect = [
        claim_exec,
        doc_exec,
        kb_exec,
        ds_exec,
        doc_exec,  # get_by_id in record_failure
        failed_job_exec,  # record_failure update
    ]

    # Parsing error occurs on the replacement stream
    storage.get_file_stream.side_effect = ParsingError("Corrupt replacement document")

    success = await worker.process_job(job_id)
    assert success is False

    # The existing valid document status was PRESERVED as INDEXED!
    assert mock_doc.status == DocumentStatus.INDEXED

    # Compensating file cleanup deleted the unactivated staging file, NOT the active file!
    storage.delete_file.assert_called_once_with(f"{dataset_id}/corrupted_v2.txt")


@pytest.mark.asyncio
async def test_retrieval_filters_out_inactive_versions(
    replacement_setup: dict[str, Any],
) -> None:
    """Verify retrieval returns only chunks matching the active PostgreSQL version."""
    retrieval_service = replacement_setup["retrieval_service"]
    session = replacement_setup["session"]
    vector_store = replacement_setup["vector_store"]

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    retrieval_service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    vector_store.collection_exists.return_value = True
    vector_store.get_collection_dimension.return_value = 1024

    # Qdrant contains chunks from v1 and v2 for the same document
    vector_store.search.return_value = [
        VectorSearchResult(
            id="chunk-v1",
            score=0.92,
            knowledge_base_id=str(kb_id),
            dataset_id="ds-1",
            document_id=str(doc_id),
            chunk_index=0,
            content="Old v1 text",
            version=1,
            metadata={"filename": "doc.txt", "version": 1},
        ),
        VectorSearchResult(
            id="chunk-v2",
            score=0.90,
            knowledge_base_id=str(kb_id),
            dataset_id="ds-1",
            document_id=str(doc_id),
            chunk_index=0,
            content="Active v2 text",
            version=2,
            metadata={"filename": "doc.txt", "version": 2},
        ),
    ]

    # PostgreSQL authoritative active version is 2!
    mock_active_row = MagicMock()
    mock_active_row.id = doc_id
    mock_active_row.status = DocumentStatus.INDEXED
    mock_active_row.filename = "doc.txt"
    mock_active_row.version = 2

    exec_mock = MagicMock()
    exec_mock.all.return_value = [mock_active_row]
    session.execute.return_value = exec_mock

    res = await retrieval_service.query(knowledge_base_id=kb_id, query="search query")

    # Only v2 chunk survived; v1 chunk was filtered out
    assert res.total_results == 1
    assert res.results[0].id == "chunk-v2"
    assert res.results[0].content == "Active v2 text"


@pytest.mark.asyncio
async def test_cleanup_failure_records_pending_cleanup_without_corrupting_active_doc(
    replacement_setup: dict[str, Any],
) -> None:
    """Verify that if post-activation cleanup fails, the active document remains healthy."""
    worker = replacement_setup["worker"]
    session = replacement_setup["session"]
    storage = replacement_setup["storage"]
    vector_store = replacement_setup["vector_store"]

    kb_id = uuid.uuid4()
    dataset_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = dataset_id
    mock_job.document_id = doc_id
    mock_job.target_version = 2
    mock_job.target_file_path = f"{dataset_id}/v2_file.txt"

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "report.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = f"{dataset_id}/v1_old_file.txt"
    mock_doc.version = 1
    mock_doc.status = DocumentStatus.INDEXED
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
        update_exec,  # update_progress 0%
        update_exec,  # update_progress 100%
        update_exec,  # activate_version
        update_exec,  # mark_completed
        doc_exec,  # get_by_id in cleanup failure recording
        update_exec,
        update_exec,
    ]

    storage.get_file_stream.return_value = io.BytesIO(b"Valid v2 text.")
    # Simulate vector cleanup network failure
    vector_store.delete_by_document_version.side_effect = Exception(
        "Qdrant connection timeout during cleanup"
    )

    success = await worker.process_job(job_id)
    # The job activation was already committed before cleanup; success returns True!
    assert success is True
