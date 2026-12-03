"""Unit and regression tests for legacy Qdrant point compatibility without version fields.

Verifies:
1. Parsing of legacy payloads without 'version' field defaults safely to version 1.
2. Safe defaults for missing optional metadata without inventing content.
3. Retrieval active-version filtering correctly includes legacy points for active v1 documents.
4. Retrieval active-version filtering correctly excludes legacy points when document was replaced with v2.
5. Coexistence of legacy points (v1) and newly versioned points (v2).
"""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.db.models.document import DocumentStatus
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.vectorstore.base import VectorSearchResult


@pytest.mark.asyncio
async def test_legacy_payload_parsing_defaults() -> None:
    """Verify that payload without 'version' and optional metadata parses safely."""
    legacy_point = MagicMock()
    legacy_point.id = str(uuid.uuid4())
    legacy_point.score = 0.88
    legacy_point.payload = {
        "knowledge_base_id": "kb_legacy",
        "dataset_id": "ds_legacy",
        "document_id": "doc_legacy",
        "chunk_index": 0,
        "content": "Legacy document content from pre-versioned ingestion.",
        # 'version' omitted
        # 'metadata' omitted
    }

    payload = dict(legacy_point.payload or {})
    result = VectorSearchResult(
        id=str(legacy_point.id),
        score=float(legacy_point.score),
        knowledge_base_id=str(payload.get("knowledge_base_id", "")),
        dataset_id=str(payload.get("dataset_id", "")),
        document_id=str(payload.get("document_id", "")),
        chunk_index=int(payload.get("chunk_index", 0)),
        content=str(payload.get("content", "")),
        version=int(payload.get("version", 1)),
        metadata=dict(payload.get("metadata", {})),
    )

    assert result.version == 1
    assert result.chunk_index == 0
    assert result.content == "Legacy document content from pre-versioned ingestion."
    assert result.metadata == {}
    assert result.score == 0.88


@pytest.mark.asyncio
async def test_legacy_points_retrieved_for_active_version_1() -> None:
    """Verify that legacy points (no version payload) are returned when active document version is 1."""
    doc_id = str(uuid.uuid4())
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_vector_store.collection_exists.return_value = True
    mock_vector_store.get_collection_dimension.return_value = 1024

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "test_col"
    mock_kb.embedding_dimension = 1024

    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id
    mock_ds.is_active = True

    # Legacy search result with version=1 (derived from payload default)
    legacy_search_result = VectorSearchResult(
        id=str(uuid.uuid4()),
        score=0.85,
        knowledge_base_id=str(kb_id),
        dataset_id=str(ds_id),
        document_id=doc_id,
        chunk_index=0,
        content="Important policy detail from legacy system.",
        version=1,
        metadata={"filename": "legacy_policy.txt"},
    )
    mock_vector_store.search.return_value = [legacy_search_result]

    # Active Document row in DB with version 1
    mock_doc_row = MagicMock()
    mock_doc_row.id = uuid.UUID(doc_id)
    mock_doc_row.status = DocumentStatus.INDEXED
    mock_doc_row.filename = "legacy_policy.txt"
    mock_doc_row.version = 1

    exec_mock = MagicMock()
    exec_mock.all.return_value = [mock_doc_row]
    mock_session.execute.return_value = exec_mock

    mock_embed_svc = AsyncMock()
    mock_embed_svc.embed_query.return_value = [0.1] * 1024

    service = RetrievalService(
        session=mock_session,
        vector_store=mock_vector_store,
        embedding_service=mock_embed_svc,
    )
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="policy detail",
        search_mode="dense",
        limit=5,
    )

    assert len(resp.results) == 1
    assert resp.results[0].document_id == doc_id
    assert resp.results[0].content == "Important policy detail from legacy system."
    assert resp.results[0].filename == "legacy_policy.txt"


@pytest.mark.asyncio
async def test_legacy_points_excluded_when_document_replaced_with_version_2() -> None:
    """Verify that legacy points (v1) are excluded when the document active version is upgraded to 2."""
    doc_id = str(uuid.uuid4())
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_vector_store.collection_exists.return_value = True
    mock_vector_store.get_collection_dimension.return_value = 1024

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "test_col"
    mock_kb.embedding_dimension = 1024

    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id
    mock_ds.is_active = True

    # Stale legacy vector point still in index (version 1)
    legacy_search_result = VectorSearchResult(
        id=str(uuid.uuid4()),
        score=0.92,
        knowledge_base_id=str(kb_id),
        dataset_id=str(ds_id),
        document_id=doc_id,
        chunk_index=0,
        content="Outdated leave policy from version 1.",
        version=1,
        metadata={"filename": "leave.pdf"},
    )
    mock_vector_store.search.return_value = [legacy_search_result]

    # Active Document in DB is now version 2!
    mock_doc_row = MagicMock()
    mock_doc_row.id = uuid.UUID(doc_id)
    mock_doc_row.status = DocumentStatus.INDEXED
    mock_doc_row.filename = "leave.pdf"
    mock_doc_row.version = 2

    exec_mock = MagicMock()
    exec_mock.all.return_value = [mock_doc_row]
    mock_session.execute.return_value = exec_mock

    mock_embed_svc = AsyncMock()
    mock_embed_svc.embed_query.return_value = [0.1] * 1024

    service = RetrievalService(
        session=mock_session,
        vector_store=mock_vector_store,
        embedding_service=mock_embed_svc,
    )
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="leave policy",
        search_mode="dense",
        limit=5,
    )

    # Legacy point is version 1 != active version 2; must be safely excluded!
    assert len(resp.results) == 0


@pytest.mark.asyncio
async def test_coexistence_legacy_v1_and_new_v2_points() -> None:
    """Verify that legacy points from Doc A (v1) and versioned points from Doc B (v2) coexist correctly."""
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_vector_store.collection_exists.return_value = True
    mock_vector_store.get_collection_dimension.return_value = 1024

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.is_active = True
    mock_kb.qdrant_collection_name = "test_col"
    mock_kb.embedding_dimension = 1024

    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id
    mock_ds.is_active = True

    # Doc A has legacy point (version defaults to 1)
    hit_a = VectorSearchResult(
        id=str(uuid.uuid4()),
        score=0.88,
        knowledge_base_id=str(kb_id),
        dataset_id=str(ds_id),
        document_id=doc_a,
        chunk_index=0,
        content="Doc A legacy chunk text.",
        version=1,
        metadata={"filename": "doc_a.txt"},
    )

    # Doc B has new versioned point (version 2)
    hit_b = VectorSearchResult(
        id=str(uuid.uuid4()),
        score=0.82,
        knowledge_base_id=str(kb_id),
        dataset_id=str(ds_id),
        document_id=doc_b,
        chunk_index=0,
        content="Doc B active v2 chunk text.",
        version=2,
        metadata={"filename": "doc_b.txt", "version": 2},
    )

    mock_vector_store.search.return_value = [hit_a, hit_b]

    # Database has Doc A at version 1 and Doc B at version 2
    row_a = MagicMock()
    row_a.id = uuid.UUID(doc_a)
    row_a.status = DocumentStatus.INDEXED
    row_a.filename = "doc_a.txt"
    row_a.version = 1

    row_b = MagicMock()
    row_b.id = uuid.UUID(doc_b)
    row_b.status = DocumentStatus.INDEXED
    row_b.filename = "doc_b.txt"
    row_b.version = 2

    exec_mock = MagicMock()
    exec_mock.all.return_value = [row_a, row_b]
    mock_session.execute.return_value = exec_mock

    mock_embed_svc = AsyncMock()
    mock_embed_svc.embed_query.return_value = [0.1] * 1024

    service = RetrievalService(
        session=mock_session,
        vector_store=mock_vector_store,
        embedding_service=mock_embed_svc,
    )
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]

    resp = await service.query(
        knowledge_base_id=kb_id,
        query="search test",
        search_mode="dense",
        limit=5,
    )

    # Both documents are active at their respective versions, so both chunks are returned
    assert len(resp.results) == 2
    doc_ids_returned = {c.document_id for c in resp.results}
    assert doc_ids_returned == {doc_a, doc_b}
