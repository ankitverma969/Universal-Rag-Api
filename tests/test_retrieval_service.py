"""Unit tests for RetrievalService business logic, dataset filtering, and consistency invariants."""

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.core.errors import (
    ConflictError,
)
from universal_rag.db.models.document import DocumentStatus
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.vectorstore.base import VectorSearchResult


@pytest.fixture
def retrieval_setup() -> dict[str, Any]:
    """Provide mocked dependencies for RetrievalService."""
    session = AsyncMock()
    vector_store = AsyncMock()
    embedding_service = AsyncMock()

    service = RetrievalService(
        session=session,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )

    return {
        "service": service,
        "session": session,
        "vector_store": vector_store,
        "embedding_service": embedding_service,
    }


@pytest.mark.asyncio
async def test_retrieval_service_success_flow(retrieval_setup: dict[str, Any]) -> None:
    """Verify standard query flow: checks KB, embeds query, queries Qdrant, validates documents."""
    service = retrieval_setup["service"]
    session = retrieval_setup["session"]
    vector_store = retrieval_setup["vector_store"]
    embedding_service = retrieval_setup["embedding_service"]

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id
    mock_ds.is_active = True

    # Setup repo mock returns
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)

    vector_store.collection_exists.return_value = True
    vector_store.get_collection_dimension.return_value = 1024

    # Mock query embedding
    embedding_service.embed_query.return_value = [0.05] * 1024

    # Mock Qdrant results
    vector_store.search.return_value = [
        VectorSearchResult(
            id="point-1",
            score=0.91,
            knowledge_base_id=str(kb_id),
            dataset_id=str(ds_id),
            document_id=str(doc_id),
            chunk_index=0,
            content="Context passage 1",
            metadata={"filename": "doc.pdf", "page_number": 1},
        )
    ]

    # Mock DB document lookup verifying document is INDEXED
    mock_doc_row = MagicMock()
    mock_doc_row.id = doc_id
    mock_doc_row.status = DocumentStatus.INDEXED
    mock_doc_row.filename = "doc.pdf"

    exec_mock = MagicMock()
    exec_mock.all.return_value = [mock_doc_row]
    session.execute.return_value = exec_mock

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="What is the policy?",
        dataset_ids=[ds_id],
        limit=5,
    )

    assert resp.total_results == 1
    assert resp.results[0].rank == 1
    assert resp.results[0].content == "Context passage 1"
    assert resp.results[0].filename == "doc.pdf"
    assert resp.results[0].page_number == 1

    # Verify dataset filter was passed down into Qdrant
    vector_store.search.assert_called_once()
    _, kwargs = vector_store.search.call_args
    assert kwargs["dataset_ids"] == [str(ds_id)]


@pytest.mark.asyncio
async def test_retrieval_service_filters_stale_non_indexed_documents(
    retrieval_setup: dict[str, Any],
) -> None:
    """Verify points from deleted, pending, or failed documents are filtered out."""
    service = retrieval_setup["service"]
    session = retrieval_setup["session"]
    vector_store = retrieval_setup["vector_store"]
    embedding_service = retrieval_setup["embedding_service"]

    kb_id = uuid.uuid4()
    indexed_doc_id = uuid.uuid4()
    deleted_doc_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    vector_store.collection_exists.return_value = True
    vector_store.get_collection_dimension.return_value = 1024
    embedding_service.embed_query.return_value = [0.05] * 1024

    # Qdrant returns 2 points: 1 from an indexed doc, 1 from a deleted/stale doc
    vector_store.search.return_value = [
        VectorSearchResult(
            id="point-1",
            score=0.95,
            knowledge_base_id=str(kb_id),
            dataset_id="ds-1",
            document_id=str(deleted_doc_id),
            chunk_index=0,
            content="Stale text from deleted document",
            metadata={"filename": "deleted.pdf"},
        ),
        VectorSearchResult(
            id="point-2",
            score=0.88,
            knowledge_base_id=str(kb_id),
            dataset_id="ds-1",
            document_id=str(indexed_doc_id),
            chunk_index=0,
            content="Valid text from active document",
            metadata={"filename": "active.pdf"},
        ),
    ]

    # Database only returns the indexed document (deleted doc is gone or failed)
    mock_active_row = MagicMock()
    mock_active_row.id = indexed_doc_id
    mock_active_row.status = DocumentStatus.INDEXED
    mock_active_row.filename = "active.pdf"

    exec_mock = MagicMock()
    exec_mock.all.return_value = [mock_active_row]
    session.execute.return_value = exec_mock

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="test query",
    )

    # Stale document was purged from result list; surviving document becomes rank 1
    assert resp.total_results == 1
    assert resp.results[0].document_id == str(indexed_doc_id)
    assert resp.results[0].rank == 1
    assert resp.results[0].content == "Valid text from active document"


@pytest.mark.asyncio
async def test_retrieval_service_detects_dimension_mismatch(
    retrieval_setup: dict[str, Any],
) -> None:
    """Verify ConflictError when Qdrant collection has different dimension than KB."""
    service = retrieval_setup["service"]
    vector_store = retrieval_setup["vector_store"]

    kb_id = uuid.uuid4()
    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    vector_store.collection_exists.return_value = True
    # Collection exists with dimension 512 instead of 1024!
    vector_store.get_collection_dimension.return_value = 512

    with pytest.raises(ConflictError) as exc_info:
        await service.query(knowledge_base_id=kb_id, query="query")
    assert "dimension mismatch" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_retrieval_service_hybrid_mode(retrieval_setup: dict[str, Any]) -> None:
    """Verify hybrid search invokes both dense search and sparse search and executes RRF fusion."""
    service = retrieval_setup["service"]
    session = retrieval_setup["session"]
    vector_store = retrieval_setup["vector_store"]
    embedding_service = retrieval_setup["embedding_service"]

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    vector_store.collection_exists.return_value = True
    vector_store.get_collection_dimension.return_value = 1024

    embedding_service.embed_query.return_value = [0.01] * 1024
    vector_store.search.return_value = [
        VectorSearchResult(
            id="p-dense",
            score=0.95,
            knowledge_base_id=str(kb_id),
            dataset_id="ds1",
            document_id=str(doc_id),
            chunk_index=0,
            content="Dense result text",
            metadata={"filename": "doc.pdf"},
        )
    ]
    vector_store.sparse_search.return_value = [
        VectorSearchResult(
            id="p-sparse",
            score=3.2,
            knowledge_base_id=str(kb_id),
            dataset_id="ds1",
            document_id=str(doc_id),
            chunk_index=1,
            content="Sparse keyword text",
            metadata={"filename": "doc.pdf"},
        )
    ]

    mock_doc_row = MagicMock()
    mock_doc_row.id = doc_id
    mock_doc_row.status = DocumentStatus.INDEXED
    mock_doc_row.filename = "doc.pdf"
    mock_doc_row.version = 1
    session.execute.return_value = MagicMock(all=MagicMock(return_value=[mock_doc_row]))

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="test hybrid query",
        search_mode="hybrid",
        limit=5,
    )

    assert "dense_search" in resp.stages_executed
    assert "sparse_search" in resp.stages_executed
    assert "hybrid_rrf_fusion" in resp.stages_executed
    assert resp.total_results == 2


@pytest.mark.asyncio
async def test_retrieval_service_reranking_and_context_budget(
    retrieval_setup: dict[str, Any],
) -> None:
    """Verify reranking and context token assembly stages."""
    service = retrieval_setup["service"]
    session = retrieval_setup["session"]
    vector_store = retrieval_setup["vector_store"]
    embedding_service = retrieval_setup["embedding_service"]

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "kb_test_col"
    mock_kb.embedding_dimension = 1024

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)
    vector_store.collection_exists.return_value = True
    vector_store.get_collection_dimension.return_value = 1024

    embedding_service.embed_query.return_value = [0.01] * 1024
    vector_store.search.return_value = [
        VectorSearchResult(
            id="p1",
            score=0.80,
            knowledge_base_id=str(kb_id),
            dataset_id="ds1",
            document_id=str(doc_id),
            chunk_index=0,
            content="Employees receive 20 days paid leave.",
            metadata={"filename": "policy.pdf"},
        )
    ]

    mock_doc_row = MagicMock()
    mock_doc_row.id = doc_id
    mock_doc_row.status = DocumentStatus.INDEXED
    mock_doc_row.filename = "policy.pdf"
    mock_doc_row.version = 1
    session.execute.return_value = MagicMock(all=MagicMock(return_value=[mock_doc_row]))

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="paid leave policy",
        enable_reranking=True,
        max_context_tokens=100,
        limit=2,
    )

    assert "reranking" in resp.stages_executed
    assert "context_assembly" in resp.stages_executed
    assert resp.results[0].rerank_score is not None
    assert resp.assembled_context is not None
    assert resp.total_context_tokens is not None
    assert resp.tokenizer_name is not None
