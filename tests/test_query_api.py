"""Comprehensive tests for the Retrieval API (POST /api/v1/knowledge-bases/{kb_id}/query)."""

import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import get_retrieval_service
from universal_rag.config import Settings
from universal_rag.core.errors import (
    ConflictError,
    NotFoundError,
    ValidationError,
)
from universal_rag.main import create_app
from universal_rag.schemas.query import QueryResponse, RetrievedChunk
from universal_rag.services.retrieval.service import RetrievalService


@pytest.fixture
def mock_retrieval_service() -> AsyncMock:
    """Mock RetrievalService instance."""
    service = AsyncMock(spec=RetrievalService)
    return service


@pytest.fixture
async def query_client(
    mock_retrieval_service: AsyncMock,
) -> AsyncGenerator[AsyncClient, None]:
    """Test client overriding RetrievalService dependency."""
    test_settings = Settings(
        ENVIRONMENT="development",
        DEBUG=True,
        ADMIN_API_KEY="test-admin-secret-key-32-bytes-minimum",
        MAX_QUERY_LENGTH=2000,
        DEFAULT_RETRIEVAL_LIMIT=5,
        MAX_RETRIEVAL_LIMIT=100,
    )
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval_service

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
        headers={"X-API-Key": "test-admin-secret-key-32-bytes-minimum"},
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_query_success_ranked_results(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify successful retrieval returns ranked context passages and source metadata."""
    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_retrieval_service.query.return_value = QueryResponse(
        knowledge_base_id=str(kb_id),
        query="What is the employee leave policy?",
        total_results=2,
        results=[
            RetrievedChunk(
                rank=1,
                id="point-1",
                knowledge_base_id=str(kb_id),
                dataset_id=str(ds_id),
                document_id=str(doc_id),
                chunk_index=0,
                content="Employees are entitled to 20 days of paid annual leave.",
                score=0.92,
                filename="leave_policy.pdf",
                page_number=1,
                metadata={"character_count": 55, "token_estimate": 13},
            ),
            RetrievedChunk(
                rank=2,
                id="point-2",
                knowledge_base_id=str(kb_id),
                dataset_id=str(ds_id),
                document_id=str(doc_id),
                chunk_index=1,
                content="Sick leave requires a medical certificate after 3 consecutive days.",
                score=0.85,
                filename="leave_policy.pdf",
                page_number=2,
                metadata={"character_count": 68, "token_estimate": 17},
            ),
        ],
    )

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "What is the employee leave policy?", "limit": 5},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["total_results"] == 2
    assert len(data["data"]["results"]) == 2
    assert data["data"]["results"][0]["rank"] == 1
    assert data["data"]["results"][0]["score"] == 0.92
    assert data["data"]["results"][0]["filename"] == "leave_policy.pdf"
    assert data["data"]["results"][0]["page_number"] == 1
    # Verify vector arrays and storage paths are never leaked
    assert "vector" not in data["data"]["results"][0]
    assert "file_path" not in data["data"]["results"][0]


@pytest.mark.asyncio
async def test_query_unauthorized_401() -> None:
    """Verify unauthorized requests are rejected."""
    test_settings = Settings(
        ENVIRONMENT="development",
        ADMIN_API_KEY="test-admin-secret-key-32-bytes-minimum",
    )
    app = create_app(settings=test_settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            f"/api/v1/knowledge-bases/{uuid.uuid4()}/query",
            json={"query": "Test query"},
        )
        assert response.status_code == 401


@pytest.mark.asyncio
async def test_query_empty_or_whitespace_rejected_422(query_client: AsyncClient) -> None:
    """Verify empty or whitespace-only queries are rejected with 422."""
    kb_id = uuid.uuid4()
    # Empty query
    r1 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": ""},
    )
    assert r1.status_code == 422

    # Whitespace-only query
    r2 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "   \n\t  "},
    )
    assert r2.status_code == 422


@pytest.mark.asyncio
async def test_query_length_exceeded_rejected_422(query_client: AsyncClient) -> None:
    """Verify queries exceeding max configured length are rejected."""
    kb_id = uuid.uuid4()
    long_query = "A" * 2001
    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": long_query},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_limit_validation_422(query_client: AsyncClient) -> None:
    """Verify non-positive or oversized limits are rejected."""
    kb_id = uuid.uuid4()
    # Zero limit
    r1 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "limit": 0},
    )
    assert r1.status_code == 422

    # Negative limit
    r2 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "limit": -5},
    )
    assert r2.status_code == 422

    # Over 100 limit
    r3 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "limit": 101},
    )
    assert r3.status_code == 422


@pytest.mark.asyncio
async def test_query_score_threshold_validation_422(query_client: AsyncClient) -> None:
    """Verify invalid score thresholds outside [0.0, 1.0] are rejected."""
    kb_id = uuid.uuid4()
    # Negative score threshold
    r1 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "score_threshold": -0.1},
    )
    assert r1.status_code == 422

    # Threshold > 1.0
    r2 = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "score_threshold": 1.5},
    )
    assert r2.status_code == 422


@pytest.mark.asyncio
async def test_query_unexpected_extra_fields_forbidden_422(query_client: AsyncClient) -> None:
    """Verify unexpected fields are rejected by extra='forbid'."""
    kb_id = uuid.uuid4()
    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "valid query", "unexpected_payload": "hack"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_kb_not_found_404(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify 404 returned when Knowledge Base does not exist."""
    kb_id = uuid.uuid4()
    mock_retrieval_service.query.side_effect = NotFoundError("Knowledge Base", kb_id)

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "What is the policy?"},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_query_inactive_kb_conflict_409(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify 409 returned when Knowledge Base is inactive."""
    kb_id = uuid.uuid4()
    mock_retrieval_service.query.side_effect = ConflictError(
        f"Knowledge Base '{kb_id}' is inactive."
    )

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "What is the policy?"},
    )
    assert response.status_code == 409


@pytest.mark.asyncio
async def test_query_dataset_not_found_or_foreign_404(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify 404 when dataset does not exist or does not belong to the KB."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_retrieval_service.query.side_effect = NotFoundError("Dataset", ds_id)

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "query text", "dataset_ids": [str(ds_id)]},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_query_inactive_dataset_rejected_422(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify 422 when dataset is inactive."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_retrieval_service.query.side_effect = ValidationError(f"Dataset '{ds_id}' is inactive.")

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "query text", "dataset_ids": [str(ds_id)]},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_empty_results_success_200(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify empty result set returns 200 with empty list."""
    kb_id = uuid.uuid4()
    mock_retrieval_service.query.return_value = QueryResponse(
        knowledge_base_id=str(kb_id),
        query="no match query",
        total_results=0,
        results=[],
    )

    response = await query_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/query",
        json={"query": "no match query"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["data"]["total_results"] == 0
    assert data["data"]["results"] == []


@pytest.mark.asyncio
async def test_query_legacy_retrieval_endpoint(
    query_client: AsyncClient, mock_retrieval_service: AsyncMock
) -> None:
    """Verify legacy /api/v1/retrieval route delegates correctly to query logic."""
    kb_id = uuid.uuid4()
    mock_retrieval_service.query.return_value = QueryResponse(
        knowledge_base_id=str(kb_id),
        query="legacy query",
        total_results=0,
        results=[],
    )

    response = await query_client.post(
        "/api/v1/retrieval",
        json={"query": "legacy query", "knowledge_base_id": str(kb_id)},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["data"]["query"] == "legacy query"
