"""Tests for Knowledge Base management endpoints and lifecycle logic."""

import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import (
    get_knowledge_base_service,
)
from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, VectorStoreError
from universal_rag.main import create_app
from universal_rag.schemas.knowledge_base import KnowledgeBaseResponse
from universal_rag.services.knowledge_base import KnowledgeBaseService


@pytest.fixture
def mock_kb_service() -> AsyncMock:
    """Provide a mock KnowledgeBaseService for routing tests."""
    return AsyncMock(spec=KnowledgeBaseService)


@pytest.fixture
async def kb_client(
    test_settings: Settings, mock_kb_service: AsyncMock
) -> AsyncGenerator[AsyncClient, None]:
    """AsyncClient with mock KnowledgeBaseService injected."""
    app = create_app(test_settings)
    app.dependency_overrides[get_knowledge_base_service] = lambda: mock_kb_service

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_create_knowledge_base_unauthorized_401(kb_client: AsyncClient) -> None:
    """Verify write requests without admin credentials return 401 Unauthorized."""
    response = await kb_client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Public KB", "slug": "public-kb"},
    )
    assert response.status_code == 401
    assert "Administrative authorization required" in response.json()["detail"]


@pytest.mark.asyncio
async def test_create_knowledge_base_success_201(
    kb_client: AsyncClient, mock_kb_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify authorized Knowledge Base creation returns 201 with populated metadata."""
    now = datetime.now(UTC)
    kb_id = str(uuid.uuid4())
    mock_kb_service.create_knowledge_base.return_value = KnowledgeBaseResponse(
        id=kb_id,
        name="Finance Documents",
        slug="finance-docs",
        description="Internal finance policies",
        embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
        embedding_dimension=1024,
        qdrant_collection_name="kb_123456_finance_docs",
        metadata={"department": "finance"},
        is_active=True,
        created_at=now,
        updated_at=now,
        dataset_count=0,
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.post(
        "/api/v1/knowledge-bases",
        json={
            "name": "Finance Documents",
            "slug": "finance-docs",
            "description": "Internal finance policies",
            "metadata": {"department": "finance"},
        },
        headers=headers,
    )

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["data"]["name"] == "Finance Documents"
    assert body["data"]["embedding_model_id"] == "Qwen/Qwen3-Embedding-0.6B"
    assert body["data"]["embedding_dimension"] == 1024
    assert body["data"]["dataset_count"] == 0


@pytest.mark.asyncio
async def test_create_knowledge_base_invalid_slug_regex_422(
    kb_client: AsyncClient, test_settings: Settings
) -> None:
    """Verify invalid slug format (spaces, uppercase, symbols) is rejected with 422."""
    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Invalid Slug KB", "slug": "Invalid Slug With Spaces!"},
        headers=headers,
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_create_knowledge_base_duplicate_slug_409(
    kb_client: AsyncClient, mock_kb_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify duplicate slug triggers a ConflictError (409)."""
    mock_kb_service.create_knowledge_base.side_effect = ConflictError(
        "Knowledge Base with slug 'duplicate-slug' already exists.",
        details={"slug": "duplicate-slug"},
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Duplicate KB", "slug": "duplicate-slug"},
        headers=headers,
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "ConflictError"
    assert "already exists" in body["error"]["message"]


@pytest.mark.asyncio
async def test_list_knowledge_bases_paginated_200(
    kb_client: AsyncClient, mock_kb_service: AsyncMock
) -> None:
    """Verify paginated listing of Knowledge Bases with dataset counts."""
    now = datetime.now(UTC)
    mock_kb_service.list_knowledge_bases.return_value = (
        [
            KnowledgeBaseResponse(
                id=str(uuid.uuid4()),
                name="KB 1",
                slug="kb-1",
                description=None,
                embedding_model_id="Qwen/Qwen3-Embedding-0.6B",
                embedding_dimension=1024,
                qdrant_collection_name="kb_111111_kb_1",
                metadata={},
                is_active=True,
                created_at=now,
                updated_at=now,
                dataset_count=3,
            )
        ],
        1,
    )

    response = await kb_client.get("/api/v1/knowledge-bases?page=1&page_size=10")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["total"] == 1
    assert body["data"]["items"][0]["name"] == "KB 1"
    assert body["data"]["items"][0]["dataset_count"] == 3


@pytest.mark.asyncio
async def test_get_knowledge_base_not_found_404(
    kb_client: AsyncClient, mock_kb_service: AsyncMock
) -> None:
    """Verify non-existent KB ID returns 404."""
    kb_id = uuid.uuid4()
    mock_kb_service.get_knowledge_base.side_effect = NotFoundError("Knowledge Base", kb_id)

    response = await kb_client.get(f"/api/v1/knowledge-bases/{kb_id}")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NotFoundError"


@pytest.mark.asyncio
async def test_update_knowledge_base_forbidden_fields_422(
    kb_client: AsyncClient, test_settings: Settings
) -> None:
    """Verify clients cannot overwrite embedding model, dimension, or internal IDs."""
    kb_id = uuid.uuid4()
    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.patch(
        f"/api/v1/knowledge-bases/{kb_id}",
        json={"embedding_model_id": "malicious-model", "embedding_dimension": 512},
        headers=headers,
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_delete_knowledge_base_blocked_when_datasets_exist_409(
    kb_client: AsyncClient, mock_kb_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify safe deletion policy blocks deletion when dependent datasets exist without force."""
    kb_id = uuid.uuid4()
    mock_kb_service.delete_knowledge_base.side_effect = ConflictError(
        "Cannot delete Knowledge Base because it contains 2 dataset(s). Specify 'force=true' to confirm.",
        details={"dataset_count": 2},
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.delete(f"/api/v1/knowledge-bases/{kb_id}", headers=headers)
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "ConflictError"
    assert "force=true" in body["error"]["message"]


@pytest.mark.asyncio
async def test_delete_knowledge_base_force_success_200(
    kb_client: AsyncClient, mock_kb_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify force=true allows deletion of Knowledge Base and its collections."""
    kb_id = uuid.uuid4()
    mock_kb_service.delete_knowledge_base.return_value = None

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await kb_client.delete(
        f"/api/v1/knowledge-bases/{kb_id}?force=true",
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "deleted"


@pytest.mark.asyncio
async def test_service_compensating_cleanup_on_postgres_failure() -> None:
    """Unit test: Verify vector store compensating cleanup is called if PostgreSQL persistence fails."""
    mock_session = AsyncMock()
    mock_session.flush.side_effect = RuntimeError("PostgreSQL database connection dropped")
    mock_vector_store = AsyncMock()
    mock_audit = AsyncMock()

    test_settings = Settings(
        ADMIN_API_KEY="test-admin-key",
        LOCAL_EMBEDDING_MODEL_ID="Qwen/Qwen3-Embedding-0.6B",
        LOCAL_EMBEDDING_DIMENSION=1024,
    )

    service = KnowledgeBaseService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=test_settings,
        audit_service=mock_audit,
    )

    # Mock slug check to return None (no duplicate)
    service.kb_repo.get_by_slug = AsyncMock(return_value=None)  # type: ignore[method-assign]
    service.kb_repo.create = AsyncMock()  # type: ignore[method-assign]

    from universal_rag.schemas.knowledge_base import KnowledgeBaseCreate

    payload = KnowledgeBaseCreate(name="Failover KB", slug="failover-kb")

    with pytest.raises(RuntimeError) as exc_info:
        await service.create_knowledge_base(payload)

    assert "PostgreSQL database connection dropped" in str(exc_info.value)
    # Ensure Qdrant collection was created, then compensating delete was called!
    assert mock_vector_store.ensure_collection.call_count == 1
    assert mock_vector_store.delete_collection.call_count == 1


@pytest.mark.asyncio
async def test_service_delete_aborts_when_qdrant_fails() -> None:
    """Unit test: If Qdrant collection deletion fails, DB deletion is aborted."""
    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_vector_store.delete_collection.side_effect = Exception("Qdrant cluster unreachable")
    mock_audit = AsyncMock()

    test_settings = Settings(ADMIN_API_KEY="test-admin-key")
    service = KnowledgeBaseService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=test_settings,
        audit_service=mock_audit,
    )

    mock_kb = MagicMock()
    mock_kb.name = "Test KB"
    mock_kb.qdrant_collection_name = "kb_test_col"
    service.kb_repo.get_with_dataset_count = AsyncMock(return_value=(mock_kb, 0))  # type: ignore[method-assign]
    service.kb_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(VectorStoreError) as exc_info:
        await service.delete_knowledge_base(uuid.uuid4(), force=False)

    assert "Failed to delete Qdrant collection" in str(exc_info.value.message)
    # DB delete must NOT have been called!
    assert service.kb_repo.delete_by_id.call_count == 0
