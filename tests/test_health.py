"""Tests for health check, liveness, and readiness endpoints."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.config import Settings
from universal_rag.main import create_app


@pytest.mark.asyncio
async def test_liveness_endpoint(async_client: AsyncClient) -> None:
    """Verify /health/live returns HTTP 200 and alive status without dependency checks."""
    response = await async_client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


@pytest.mark.asyncio
async def test_readiness_endpoint_in_test_mode(async_client: AsyncClient) -> None:
    """Verify /health/ready returns HTTP 200 in clean test mode."""
    response = await async_client.get("/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"


@pytest.mark.asyncio
async def test_readiness_degraded_when_database_fails(test_settings: Settings) -> None:
    """Verify readiness probe returns HTTP 503 if PostgreSQL connection fails."""
    app = create_app(test_settings)
    app.state.db_engine = AsyncMock()
    app.state.vector_store = AsyncMock()
    app.state.vector_store.health_check = AsyncMock(return_value=(True, 2.5, None))

    with patch(
        "universal_rag.api.v1.health.check_database_health",
        new=AsyncMock(return_value=(False, 15.0, "Connection refused")),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/health/ready")
            assert response.status_code == 503
            data = response.json()
            assert data["status"] == "not_ready"
            assert data["postgres"] == "unreachable"
            assert data["qdrant"] == "connected"


@pytest.mark.asyncio
async def test_readiness_degraded_when_qdrant_fails(test_settings: Settings) -> None:
    """Verify readiness probe returns HTTP 503 if Qdrant Cloud connection fails."""
    app = create_app(test_settings)
    app.state.db_engine = AsyncMock()
    app.state.vector_store = AsyncMock()
    app.state.vector_store.health_check = AsyncMock(
        return_value=(False, 50.0, "Cluster unreachable")
    )

    with patch(
        "universal_rag.api.v1.health.check_database_health",
        new=AsyncMock(return_value=(True, 5.0, None)),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/health/ready")
            assert response.status_code == 503
            data = response.json()
            assert data["status"] == "not_ready"
            assert data["postgres"] == "connected"
            assert data["qdrant"] == "unreachable"


@pytest.mark.asyncio
async def test_detailed_health_endpoint(async_client: AsyncClient) -> None:
    """Verify detailed /health endpoint returns structured component statuses."""
    response = await async_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("healthy", "degraded", "unhealthy")
    assert data["environment"] == "testing"
    assert "components" in data
    assert "postgresql" in data["components"]
    assert "qdrant" in data["components"]


@pytest.mark.asyncio
async def test_v1_prefixed_health_endpoints(async_client: AsyncClient) -> None:
    """Verify health endpoints accessible under /api/v1 prefix."""
    response = await async_client.get("/api/v1/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}

    detail_response = await async_client.get("/api/v1/health")
    assert detail_response.status_code == 200
