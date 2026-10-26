"""Tests for Dataset management endpoints and lifecycle logic."""

import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import get_dataset_service
from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, VectorStoreError
from universal_rag.main import create_app
from universal_rag.schemas.dataset import DatasetResponse
from universal_rag.services.dataset import DatasetService


@pytest.fixture
def mock_dataset_service() -> AsyncMock:
    """Provide a mock DatasetService for routing tests."""
    return AsyncMock(spec=DatasetService)


@pytest.fixture
async def dataset_client(
    test_settings: Settings, mock_dataset_service: AsyncMock
) -> AsyncGenerator[AsyncClient, None]:
    """AsyncClient with mock DatasetService injected."""
    app = create_app(test_settings)
    app.dependency_overrides[get_dataset_service] = lambda: mock_dataset_service

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_create_dataset_unauthorized_401(dataset_client: AsyncClient) -> None:
    """Verify write requests without admin credentials return 401."""
    kb_id = uuid.uuid4()
    response = await dataset_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets",
        json={"name": "Engineering Specs", "slug": "eng-specs"},
    )
    assert response.status_code == 401
    assert "Administrative authorization required" in response.json()["detail"]


@pytest.mark.asyncio
async def test_create_dataset_success_201(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify authorized dataset creation returns 201 with populated metadata."""
    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_dataset_service.create_dataset.return_value = DatasetResponse(
        id=str(ds_id),
        knowledge_base_id=str(kb_id),
        name="Engineering Specs",
        slug="eng-specs",
        description="Architecture and technical designs",
        metadata={"category": "tech"},
        created_at=now,
        updated_at=now,
        document_count=0,
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets",
        json={
            "name": "Engineering Specs",
            "slug": "eng-specs",
            "description": "Architecture and technical designs",
            "metadata": {"category": "tech"},
        },
        headers=headers,
    )
    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["data"]["name"] == "Engineering Specs"
    assert body["data"]["slug"] == "eng-specs"
    assert body["data"]["document_count"] == 0


@pytest.mark.asyncio
async def test_create_dataset_parent_not_found_404(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify creating a dataset in a non-existent KB returns 404."""
    kb_id = uuid.uuid4()
    mock_dataset_service.create_dataset.side_effect = NotFoundError("Knowledge Base", kb_id)

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets",
        json={"name": "Orphan Dataset", "slug": "orphan-ds"},
        headers=headers,
    )
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NotFoundError"


@pytest.mark.asyncio
async def test_create_dataset_duplicate_slug_same_kb_409(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify duplicate dataset slug within the same KB returns 409 Conflict."""
    kb_id = uuid.uuid4()
    mock_dataset_service.create_dataset.side_effect = ConflictError(
        "Dataset with slug 'existing-slug' already exists in Knowledge Base.",
        details={"slug": "existing-slug"},
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets",
        json={"name": "Duplicate DS", "slug": "existing-slug"},
        headers=headers,
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "ConflictError"


@pytest.mark.asyncio
async def test_create_dataset_invalid_slug_regex_422(
    dataset_client: AsyncClient, test_settings: Settings
) -> None:
    """Verify invalid slug pattern triggers 422 validation failure."""
    kb_id = uuid.uuid4()
    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets",
        json={"name": "Bad Slug", "slug": "INVALID SLUG!"},
        headers=headers,
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_datasets_scoped_to_kb_200(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock
) -> None:
    """Verify listing datasets scoped to a parent Knowledge Base."""
    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    mock_dataset_service.list_datasets.return_value = (
        [
            DatasetResponse(
                id=str(uuid.uuid4()),
                knowledge_base_id=str(kb_id),
                name="Dataset 1",
                slug="dataset-1",
                description=None,
                metadata={},
                created_at=now,
                updated_at=now,
                document_count=5,
            )
        ],
        1,
    )

    response = await dataset_client.get(
        f"/api/v1/knowledge-bases/{kb_id}/datasets?page=1&page_size=20"
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["total"] == 1
    assert body["data"]["items"][0]["document_count"] == 5


@pytest.mark.asyncio
async def test_get_dataset_wrong_kb_404(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock
) -> None:
    """Verify accessing a dataset through the wrong Knowledge Base returns 404."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_dataset_service.get_dataset.side_effect = NotFoundError("Dataset", ds_id)

    response = await dataset_client.get(f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NotFoundError"


@pytest.mark.asyncio
async def test_update_dataset_forbidden_fields_422(
    dataset_client: AsyncClient, test_settings: Settings
) -> None:
    """Verify attempting to alter knowledge_base_id via update is rejected with 422."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.patch(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}",
        json={"knowledge_base_id": str(uuid.uuid4())},
        headers=headers,
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_delete_dataset_blocked_when_documents_exist_409(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify safe deletion policy blocks dataset deletion when documents exist without force."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_dataset_service.delete_dataset.side_effect = ConflictError(
        "Cannot delete Dataset because it contains 4 document(s). Specify 'force=true' to confirm.",
        details={"document_count": 4},
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.delete(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}",
        headers=headers,
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "ConflictError"


@pytest.mark.asyncio
async def test_delete_dataset_force_success_200(
    dataset_client: AsyncClient, mock_dataset_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify force=true allows deleting dataset and purging vector points."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_dataset_service.delete_dataset.return_value = None

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await dataset_client.delete(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}?force=true",
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "deleted"


@pytest.mark.asyncio
async def test_dataset_service_purges_vectors_and_deletes() -> None:
    """Unit test: Verify DatasetService calls vector_store.delete_by_dataset_id on deletion."""
    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_audit = AsyncMock()
    test_settings = Settings(ADMIN_API_KEY="test-admin-key")

    service = DatasetService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=test_settings,
        audit_service=mock_audit,
    )

    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.qdrant_collection_name = "kb_col_test"
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]

    mock_dataset = MagicMock()
    mock_dataset.id = ds_id
    mock_dataset.name = "Test DS"
    mock_dataset.slug = "test-ds"
    service.dataset_repo.get_with_document_count = AsyncMock(  # type: ignore[method-assign]
        return_value=(mock_dataset, 0)
    )
    service.dataset_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]

    await service.delete_dataset(kb_id, ds_id, force=False)

    # Ensure vector store purged by dataset id
    mock_vector_store.delete_by_dataset_id.assert_called_once_with(
        collection_name="kb_col_test",
        dataset_id=str(ds_id),
    )
    # Ensure DB record deleted
    service.dataset_repo.delete_by_id.assert_called_once_with(ds_id)


@pytest.mark.asyncio
async def test_dataset_service_vector_purge_failure_aborts_db_delete() -> None:
    """Unit test: If Qdrant vector purge fails, DB record deletion is aborted."""
    mock_session = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_vector_store.delete_by_dataset_id.side_effect = Exception("Qdrant node failure")
    mock_audit = AsyncMock()
    test_settings = Settings(ADMIN_API_KEY="test-admin-key")

    service = DatasetService(
        session=mock_session,
        vector_store=mock_vector_store,
        settings=test_settings,
        audit_service=mock_audit,
    )

    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_kb = MagicMock()
    mock_kb.qdrant_collection_name = "kb_col_test"
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]

    mock_dataset = MagicMock()
    mock_dataset.id = ds_id
    mock_dataset.name = "Test DS"
    service.dataset_repo.get_with_document_count = AsyncMock(  # type: ignore[method-assign]
        return_value=(mock_dataset, 0)
    )
    service.dataset_repo.delete_by_id = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(VectorStoreError) as exc_info:
        await service.delete_dataset(kb_id, ds_id, force=False)

    assert "Failed to purge Qdrant vectors" in str(exc_info.value.message)
    # DB record must NOT be deleted
    assert service.dataset_repo.delete_by_id.call_count == 0
