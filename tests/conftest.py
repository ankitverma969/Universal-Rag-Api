"""Pytest fixtures for unit and integration testing."""

from collections.abc import AsyncGenerator

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.config import Settings
from universal_rag.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    """Create isolated test settings."""
    return Settings(
        ENVIRONMENT="testing",
        DEBUG=True,
        APP_NAME="Universal RAG API Test",
        APP_VERSION="0.1.0-test",
        SECRET_KEY="test-secret-key-that-is-at-least-32-bytes-long",
        DATABASE_URL="postgresql+asyncpg://test_user:test_pass@localhost:5432/test_db",
        QDRANT_URL="http://localhost:6333",
        QDRANT_API_KEY="test-qdrant-key",
    )


@pytest.fixture
async def async_client(test_settings: Settings) -> AsyncGenerator[AsyncClient, None]:
    """Provide an HTTPX AsyncClient bound to the FastAPI application."""
    app = create_app(settings=test_settings)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client
