"""Regression test suite for Categories Q, U, W: Cross-Component Failure Injection, Observability, and Concurrency."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.core.errors import VectorStoreError
from universal_rag.db.models.ingestion import JobStatus
from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.services.worker import IngestionWorker


def make_chunk(cid: str, score: float, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        score=score,
        content=content,
        knowledge_base_id="kb-1",
        document_id="doc-1",
        dataset_id="ds-1",
        chunk_index=0,
        version=1,
        filename="doc.txt",
    )


# ---------------------------------------------------------------------------
# 1. Reranker Failure Injection and Fallback Degraded-Mode Semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reranker_failure_injection_graceful_fallback() -> None:
    """Verify reranker inference failure triggers graceful fallback to retrieval order when enabled."""
    reranker = LocalCrossEncoderReranker(
        model_id="Qwen/Qwen3-Reranker-0.6B",
        mock_mode=True,
        fallback_to_retrieval=True,
    )
    chunks = [
        make_chunk("c1", 0.95, "First chunk"),
        make_chunk("c2", 0.85, "Second chunk"),
    ]

    # Inject failure into _compute_scores
    reranker._compute_scores = MagicMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("CUDA Out of Memory in reranker inference")
    )

    result, fallback_used = await reranker.rerank_with_status("test query", chunks, limit=2)
    assert fallback_used is True
    assert len(result) == 2
    assert result[0].id == "c1"
    assert result[1].id == "c2"
    assert result[0].rank == 1
    assert result[1].rank == 2


@pytest.mark.asyncio
async def test_reranker_failure_injection_strict_mode_raises() -> None:
    """Verify reranker failure re-raises exception when fallback_to_retrieval is disabled."""
    reranker = LocalCrossEncoderReranker(
        model_id="Qwen/Qwen3-Reranker-0.6B",
        mock_mode=True,
        fallback_to_retrieval=False,
    )
    chunks = [make_chunk("c1", 0.95, "First chunk")]
    reranker._compute_scores = MagicMock(side_effect=RuntimeError("Hardware failure"))  # type: ignore[method-assign]

    with pytest.raises(RuntimeError) as exc_info:
        await reranker.rerank_with_status("test query", chunks, limit=2)
    assert "Hardware failure" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Vector Store Downstream Failure during Retrieval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_service_vector_store_unavailable() -> None:
    """Verify RetrievalService translates vector store connection failures to VectorStoreError (HTTP 502)."""
    mock_session = AsyncMock()
    mock_vs = AsyncMock()
    mock_embeddings = AsyncMock()
    mock_embeddings.dimension = 1024
    mock_embeddings.embed_query.return_value = [0.01] * 1024

    kb_id = uuid.uuid4()
    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.qdrant_collection_name = "test_col"
    mock_kb.embedding_dimension = 1024
    mock_kb.is_active = True

    # Inject network/timeout failure on vector search
    mock_vs.collection_exists = AsyncMock(return_value=True)
    mock_vs.get_collection_dimension = AsyncMock(return_value=1024)
    mock_vs.search.side_effect = Exception("Connection refused to Qdrant Cloud cluster: timeout")

    service = RetrievalService(
        session=mock_session,
        vector_store=mock_vs,
        embedding_service=mock_embeddings,
    )
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]

    with pytest.raises(VectorStoreError) as exc_info:
        await service.retrieve(
            knowledge_base_id=str(kb_id),
            query="test query",
            limit=5,
        )
    assert exc_info.value.status_code == 502
    assert "Vector store error" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. Worker Multi-Batch Indexing Crash & Rollback Guarantees
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_crashes_during_vector_upsert_rolls_back() -> None:
    """Verify worker encountering Qdrant upsert failure marks job failed and cleans up partial vectors."""
    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()

    from collections.abc import AsyncGenerator
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_session_factory() -> AsyncGenerator[AsyncMock, None]:
        yield mock_session

    mock_storage = MagicMock()
    mock_vs = AsyncMock()
    mock_embeddings = AsyncMock()
    mock_embeddings.dimension = 1024
    mock_embeddings.embed_documents.return_value = [[0.01] * 1024]

    from universal_rag.config import Settings

    settings = Settings(
        JOB_LEASE_SECONDS=300,
        MAX_JOB_RETRIES=2,
    )

    worker = IngestionWorker(
        session_factory=mock_session_factory,  # type: ignore[arg-type]
        storage=mock_storage,
        vector_store=mock_vs,
        embedding_service=mock_embeddings,
        settings=settings,
    )

    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_job = MagicMock()
    mock_job.id = job_id
    mock_job.knowledge_base_id = kb_id
    mock_job.dataset_id = ds_id
    mock_job.document_id = doc_id
    mock_job.status = JobStatus.QUEUED
    mock_job.retry_count = 0
    mock_job.max_retries = 2

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.filename = "guide.txt"
    mock_doc.content_type = "text/plain"
    mock_doc.file_path = "path/guide.txt"
    mock_doc.version = 1

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.embedding_dimension = 1024
    mock_kb.qdrant_collection_name = "kb_test_col"

    mock_ds = MagicMock()
    mock_ds.id = ds_id

    claim_exec = MagicMock()
    claim_exec.scalar_one_or_none.return_value = mock_job
    doc_exec = MagicMock()
    doc_exec.scalar_one_or_none.return_value = mock_doc
    kb_exec = MagicMock()
    kb_exec.scalar_one_or_none.return_value = mock_kb
    ds_exec = MagicMock()
    ds_exec.scalar_one_or_none.return_value = mock_ds
    update_exec = MagicMock()
    update_exec.scalar_one_or_none.return_value = mock_doc

    import io

    mock_storage.get_file_stream.return_value.__enter__.return_value = io.BytesIO(
        b"Valid text content for ingestion."
    )
    mock_storage.get_file_stream.return_value.__exit__.return_value = None

    # Inject failure during upsert_points
    mock_vs.upsert_points.side_effect = RuntimeError("Qdrant rate limit exceeded (HTTP 429)")

    mock_session.execute.side_effect = [
        claim_exec,  # claim_job
        doc_exec,  # get doc
        kb_exec,  # get kb
        ds_exec,  # get dataset
        update_exec,  # status=PROCESSING
        claim_exec,  # get_by_id in record_failure
        update_exec,  # record_failure (updates status=RETRY_PENDING)
    ]

    success = await worker.process_job(job_id)
    assert success is False
    # Compensating cleanup should be triggered
    mock_vs.delete_by_document_id.assert_called_once_with("kb_test_col", str(doc_id))
