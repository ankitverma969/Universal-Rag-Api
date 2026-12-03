"""Tests for application startup, root metadata, and error handling."""

import pytest
from httpx import AsyncClient

from universal_rag.config import Settings
from universal_rag.core.errors import NotFoundError
from universal_rag.main import create_app


@pytest.mark.asyncio
async def test_root_information_endpoint(async_client: AsyncClient) -> None:
    """Verify root endpoint returns system identity and links."""
    response = await async_client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Universal RAG API Test"
    assert data["version"] == "0.1.0-test"
    assert data["status"] == "operational"
    assert data["api_v1"] == "/api/v1"


@pytest.mark.asyncio
async def test_not_found_endpoint(async_client: AsyncClient) -> None:
    """Verify non-existent route returns 404."""
    response = await async_client.get("/non-existent-endpoint-path")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_custom_app_error_handler(test_settings: Settings) -> None:
    """Verify AppError is intercepted and formatted as standard error envelope."""
    from httpx import ASGITransport

    app = create_app(test_settings)

    @app.get("/trigger-app-error")
    async def trigger_app_error() -> None:
        raise NotFoundError(resource="Dataset", identifier="ds-123")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get("/trigger-app-error")
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == "NotFoundError"
        assert "ds-123" in data["error"]["message"]


@pytest.mark.asyncio
async def test_v1_module_stubs_return_501(async_client: AsyncClient) -> None:
    """Verify modular route stubs for future phases return HTTP 501 Not Implemented."""
    # Test auth login stub (Phase 4)
    auth_resp = await async_client.post(
        "/api/v1/auth/login",
        json={"email": "admin@example.com", "password": "password123"},
    )
    assert auth_resp.status_code == 501

    # Test web crawl stub (Phase 5)
    crawl_resp = await async_client.post(
        "/api/v1/ingestion/crawl",
        json={
            "dataset_id": "00000000-0000-0000-0000-000000000001",
            "target_url": "https://example.com",
        },
    )
    assert crawl_resp.status_code == 501

    # Test retrieval endpoint requires authentication (Phase 4 active)
    retrieval_resp = await async_client.post(
        "/api/v1/retrieval",
        json={"query": "test query", "knowledge_base_id": "00000000-0000-0000-0000-000000000001"},
    )
    assert retrieval_resp.status_code == 401
