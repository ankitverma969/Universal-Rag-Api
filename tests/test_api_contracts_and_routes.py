"""Regression test suite for Category B: API Routes, Schemas, and HTTP Contracts."""

import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import get_db_session
from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError
from universal_rag.db.models.dataset import Dataset
from universal_rag.db.models.document import Document, DocumentStatus
from universal_rag.db.models.knowledge_base import KnowledgeBase
from universal_rag.main import create_app
from universal_rag.schemas.dataset import DatasetCreate, DatasetUpdate
from universal_rag.schemas.knowledge_base import KnowledgeBaseCreate, KnowledgeBaseUpdate
from universal_rag.services.dataset import DatasetService
from universal_rag.services.document import DocumentService
from universal_rag.services.knowledge_base import KnowledgeBaseService


@pytest.fixture
def test_app() -> Any:
    """Create a configured test FastAPI application with mocked database session."""
    test_settings = Settings(
        ENVIRONMENT="testing",
        SECRET_KEY="test-secret-key-at-least-16-bytes",
        ADMIN_API_KEY="test-admin-secret-key",
    )
    app = create_app(settings=test_settings)

    async def mock_db_session() -> Any:
        yield AsyncMock()

    app.dependency_overrides[get_db_session] = mock_db_session
    mock_vs = AsyncMock()
    mock_vs.health_check = AsyncMock(return_value=(True, 1.0, None))
    app.state.vector_store = mock_vs
    return app


@pytest.mark.asyncio
async def test_health_endpoints(test_app: Any) -> None:
    """Verify liveness and readiness health endpoints."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        live_res = await client.get("/health/live")
        assert live_res.status_code == 200
        assert live_res.json()["status"] == "alive"

        health_res = await client.get("/health")
        assert health_res.status_code in (200, 503)


@pytest.mark.asyncio
async def test_knowledge_base_crud_flow() -> None:
    """Verify complete KnowledgeBase CRUD lifecycle and error branches in KnowledgeBaseService."""
    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    settings = Settings(SECRET_KEY="test-secret-key-16-bytes")

    service = KnowledgeBaseService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=settings,
    )

    mock_session.add = MagicMock()
    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    mock_kb = KnowledgeBase(
        id=kb_id,
        name="HR Policies",
        slug="hr-policies",
        description="Employee policies",
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        qdrant_collection_name="rag_hr_policies",
        embedding_dimension=1024,
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    service.kb_repo.get_by_slug = AsyncMock(return_value=None)  # type: ignore[method-assign]
    service.kb_repo.create = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    mock_vector_store.ensure_collection = AsyncMock()

    create_dto = KnowledgeBaseCreate(
        name="HR Policies", slug="hr-policies", description="Employee policies"
    )
    res = await service.create_knowledge_base(create_dto)
    assert res.name == "HR Policies"
    assert res.slug == "hr-policies"
    mock_vector_store.ensure_collection.assert_called_once()

    # 2. Get Knowledge Base
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.kb_repo.get_with_dataset_count = AsyncMock(return_value=(mock_kb, 2))  # type: ignore[method-assign]
    get_res = await service.get_knowledge_base(kb_id)
    assert get_res.id == str(kb_id)
    assert get_res.dataset_count == 2

    # 3. Update Knowledge Base
    update_dto = KnowledgeBaseUpdate(name="HR Policies Updated")
    upd_res = await service.update_knowledge_base(kb_id, update_dto)
    assert upd_res.id == str(kb_id)

    # 4. Safe Deletion Policy: Attempting to delete when dataset_count > 0 without force fails
    with pytest.raises(ConflictError):
        await service.delete_knowledge_base(kb_id, force=False)

    # Force deletion succeeds and purges vector collection
    mock_vector_store.delete_collection = AsyncMock()
    service.kb_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]
    await service.delete_knowledge_base(kb_id, force=True)
    mock_vector_store.delete_collection.assert_called_once_with("rag_hr_policies")


@pytest.mark.asyncio
async def test_dataset_crud_flow() -> None:
    """Verify complete Dataset CRUD lifecycle and tenant scoping in DatasetService."""
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_vector_store = AsyncMock()
    settings = Settings(SECRET_KEY="test-secret-key-16-bytes")

    service = DatasetService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=settings,
    )

    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_kb = KnowledgeBase(
        id=kb_id,
        name="Tech Docs",
        slug="tech-docs",
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        qdrant_collection_name="rag_tech_docs",
        embedding_dimension=1024,
        created_at=now,
        updated_at=now,
    )
    mock_ds = Dataset(
        id=ds_id,
        knowledge_base_id=kb_id,
        name="Architecture",
        slug="architecture",
        description="System diagrams",
        created_at=now,
        updated_at=now,
    )

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.dataset_repo.get_by_slug = AsyncMock(return_value=None)  # type: ignore[method-assign]
    service.dataset_repo.create = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]

    # 1. Create Dataset
    create_dto = DatasetCreate(name="Architecture", slug="architecture")
    res = await service.create_dataset(kb_id, create_dto)
    assert res.name == "Architecture"

    # 2. Get Dataset
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]
    service.dataset_repo.get_with_document_count = AsyncMock(return_value=(mock_ds, 3))  # type: ignore[method-assign]
    get_res = await service.get_dataset(kb_id, ds_id)
    assert get_res.id == str(ds_id)
    assert get_res.document_count == 3

    # 3. Update Dataset
    update_dto = DatasetUpdate(description="Updated architecture guide")
    service.dataset_repo.get_document_count = AsyncMock(return_value=3)  # type: ignore[method-assign]
    upd_res = await service.update_dataset(kb_id, ds_id, update_dto)
    assert upd_res.id == str(ds_id)

    # 4. Safe Delete: Attempting to delete when doc_count > 0 without force fails
    with pytest.raises(ConflictError):
        await service.delete_dataset(kb_id, ds_id, force=False)

    # Force delete purges vectors and deletes dataset record
    mock_vector_store.delete_by_dataset_id = AsyncMock()
    service.dataset_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]
    await service.delete_dataset(kb_id, ds_id, force=True)
    mock_vector_store.delete_by_dataset_id.assert_called_once_with(
        collection_name="rag_tech_docs", dataset_id=str(ds_id)
    )


@pytest.mark.asyncio
async def test_document_service_get_and_delete() -> None:
    """Verify DocumentService get, status, and deletion with vector/file purges."""
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_storage = AsyncMock()
    mock_vector_store = AsyncMock()
    settings = Settings(SECRET_KEY="test-secret-key-16-bytes")

    service = DocumentService(
        session=mock_session,
        storage=mock_storage,
        vector_store=mock_vector_store,
        settings=settings,
    )

    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_kb = KnowledgeBase(
        id=kb_id,
        name="Docs KB",
        slug="docs-kb",
        qdrant_collection_name="rag_docs_kb",
        created_at=now,
        updated_at=now,
    )
    mock_ds = Dataset(
        id=ds_id,
        knowledge_base_id=kb_id,
        name="General",
        slug="general",
        created_at=now,
        updated_at=now,
    )
    mock_doc = Document(
        id=doc_id,
        dataset_id=ds_id,
        filename="manual.pdf",
        content_type="application/pdf",
        file_path="uploads/manual.pdf",
        file_size_bytes=1024,
        status=DocumentStatus.INDEXED,
        version=1,
        chunk_count=2,
        created_at=now,
        updated_at=now,
    )

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]
    service.dataset_repo.get_by_id = AsyncMock(return_value=mock_ds)  # type: ignore[method-assign]
    service.doc_repo.get_by_id_and_dataset = AsyncMock(return_value=mock_doc)  # type: ignore[method-assign]
    service.job_repo.get_latest_for_document = AsyncMock(return_value=None)  # type: ignore[method-assign]

    # Get single document
    doc_res = await service.get_document(kb_id, ds_id, doc_id)
    assert doc_res.id == str(doc_id)
    assert doc_res.filename == "manual.pdf"

    # Get status
    status_res = await service.get_document_status(kb_id, ds_id, doc_id)
    assert status_res.document_id == str(doc_id)
    assert status_res.status == DocumentStatus.INDEXED

    # Delete document
    mock_vector_store.delete_by_document_id = AsyncMock()
    mock_storage.delete_file = AsyncMock()
    service.doc_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]

    await service.delete_document(kb_id, ds_id, doc_id)
    mock_vector_store.delete_by_document_id.assert_called_once_with("rag_docs_kb", str(doc_id))
    mock_storage.delete_file.assert_called_once_with("uploads/manual.pdf")
    service.doc_repo.delete_by_id.assert_called_once_with(doc_id)


@pytest.mark.asyncio
async def test_api_validation_and_malformed_inputs(test_app: Any) -> None:
    """Verify standard HTTP 422 error contracts for invalid UUIDs, malformed JSON, and query parameters."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Invalid UUID in path parameter
        res_uuid = await client.get("/api/v1/knowledge-bases/not-a-valid-uuid")
        assert res_uuid.status_code == 422
        body_uuid = res_uuid.json()
        assert "error" in body_uuid or "detail" in body_uuid

        # 2. Malformed JSON payload on POST
        res_json = await client.post(
            "/api/v1/knowledge-bases",
            content="{'invalid_json': true,",  # raw broken json
            headers={"Content-Type": "application/json"},
        )
        assert res_json.status_code == 422

        # 3. Missing required fields in POST body
        res_missing = await client.post(
            "/api/v1/knowledge-bases",
            json={"description": "Missing name and slug"},
            headers={"X-Admin-Key": "test-admin-secret-key"},
        )
        assert res_missing.status_code == 422

        # 4. Over-limit / invalid query parameters on retrieval endpoint
        valid_kb_id = str(uuid.uuid4())
        res_param = await client.post(
            f"/api/v1/knowledge-bases/{valid_kb_id}/query",
            json={"query": "test query", "limit": 0},  # limit must be >= 1
            headers={"X-Admin-Key": "test-admin-secret-key"},
        )
        assert res_param.status_code == 422
