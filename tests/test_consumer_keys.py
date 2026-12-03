"""Tests for consumer API key lifecycle, SHA-256 hashed storage, scope enforcement, and permissions."""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError
from universal_rag.db.models.api_key import ConsumerApiKey
from universal_rag.main import create_app
from universal_rag.schemas.api_key import ConsumerApiKeyCreate
from universal_rag.services.api_key import ConsumerApiKeyService


@pytest.fixture
def api_key_service_setup() -> dict[str, Any]:
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    service = ConsumerApiKeyService(session)
    return {"service": service, "session": session}


@pytest.mark.asyncio
async def test_consumer_key_creation_discloses_raw_key_once_and_hashes(
    api_key_service_setup: dict[str, Any],
) -> None:
    """Verify raw secret is disclosed only upon creation and stored hashed."""
    service = api_key_service_setup["service"]

    kb_id = uuid.uuid4()
    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.name = "Support Docs"
    mock_kb.is_active = True

    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)

    created_key_record: ConsumerApiKey | None = None

    async def mock_create(**kwargs: Any) -> ConsumerApiKey:
        nonlocal created_key_record
        created_key_record = ConsumerApiKey(**kwargs)
        return created_key_record

    service.key_repo.create = AsyncMock(side_effect=mock_create)

    payload = ConsumerApiKeyCreate(
        name="Chatbot App",
        knowledge_base_ids=[kb_id],
    )
    resp = await service.create_key(payload)

    # Raw secret must start with prefix and have high entropy
    assert resp.raw_key.startswith("rag_")
    assert len(resp.raw_key) > 30
    assert resp.key_prefix == resp.raw_key[:12]
    assert resp.knowledge_base_ids == [str(kb_id)]
    assert resp.is_active is True

    # Database record stores only SHA-256 hash, NEVER plaintext secret
    assert created_key_record is not None
    assert created_key_record.hashed_key == hashlib.sha256(resp.raw_key.encode()).hexdigest()
    assert created_key_record.hashed_key != resp.raw_key


@pytest.mark.asyncio
async def test_consumer_key_creation_rejects_inactive_or_nonexistent_kb(
    api_key_service_setup: dict[str, Any],
) -> None:
    """Verify key cannot be scoped to inactive or missing Knowledge Bases."""
    service = api_key_service_setup["service"]

    # 1. Non-existent KB
    service.kb_repo.get_by_id = AsyncMock(return_value=None)
    with pytest.raises(NotFoundError):
        await service.create_key(
            ConsumerApiKeyCreate(name="App", knowledge_base_ids=[uuid.uuid4()])
        )

    # 2. Inactive KB
    inactive_kb = MagicMock()
    inactive_kb.is_active = False
    inactive_kb.name = "Archived KB"
    service.kb_repo.get_by_id = AsyncMock(return_value=inactive_kb)
    with pytest.raises(ConflictError):
        await service.create_key(
            ConsumerApiKeyCreate(name="App", knowledge_base_ids=[uuid.uuid4()])
        )


@pytest.mark.asyncio
async def test_list_keys_never_exposes_raw_key_or_full_hash(
    api_key_service_setup: dict[str, Any],
) -> None:
    """Verify list_keys returns only metadata and key_prefix, not secrets or hashes."""
    service = api_key_service_setup["service"]

    mock_key = ConsumerApiKey(
        id=uuid.uuid4(),
        name="Analytics App",
        key_prefix="rag_abcd1234",
        hashed_key="sha256_full_hash_value_here",
        knowledge_base_ids=[str(uuid.uuid4())],
        is_active=True,
        created_at=datetime.now(UTC),
    )
    service.key_repo.list_keys = AsyncMock(return_value=[mock_key])

    keys = await service.list_keys()
    assert len(keys) == 1
    key_dto = keys[0]
    assert key_dto.name == "Analytics App"
    assert key_dto.key_prefix == "rag_abcd1234"
    assert not hasattr(key_dto, "hashed_key")
    assert not hasattr(key_dto, "raw_key")


@pytest.mark.asyncio
async def test_retrieval_endpoint_scope_enforcement_and_permission_denial() -> None:
    """End-to-end HTTP tests verifying consumer key scope enforcement and write denial."""
    test_settings = Settings(
        ADMIN_API_KEY="test_admin_secret_key_12345",
        SECRET_KEY="test_jwt_secret_key_long_enough",
        RUN_INTEGRATION_TESTS=False,
    )
    app = create_app(test_settings)

    kb_authorized = uuid.uuid4()
    kb_forbidden = uuid.uuid4()

    raw_consumer_key = "rag_secure_test_entropy_token_12345"
    hashed_consumer_key = hashlib.sha256(raw_consumer_key.encode()).hexdigest()

    mock_key_record = ConsumerApiKey(
        id=uuid.uuid4(),
        name="Support Consumer",
        key_prefix=raw_consumer_key[:12],
        hashed_key=hashed_consumer_key,
        knowledge_base_ids=[str(kb_authorized)],
        is_active=True,
    )

    # Mock DB session in app.state
    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()

    mock_exec = MagicMock()
    mock_exec.scalar_one_or_none.return_value = mock_key_record
    mock_session.execute.return_value = mock_exec

    from collections.abc import AsyncGenerator
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_sf() -> AsyncGenerator[AsyncMock, None]:
        yield mock_session

    app.state.session_factory = mock_sf

    from universal_rag.schemas.query import QueryResponse

    mock_retrieval_service = AsyncMock()
    mock_retrieval_service.query.return_value = QueryResponse(
        total_results=1,
        results=[],
        knowledge_base_id=str(kb_authorized),
        query="test query",
    )
    from universal_rag.api.deps import get_retrieval_service

    app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval_service

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Querying authorized Knowledge Base -> 200 OK
        resp_allowed = await client.post(
            f"/api/v1/knowledge-bases/{kb_authorized}/query",
            json={"query": "valid query"},
            headers={"X-API-Key": raw_consumer_key},
        )
        assert resp_allowed.status_code == 200

        # 2. Querying unauthorized Knowledge Base -> 403 Forbidden
        resp_forbidden = await client.post(
            f"/api/v1/knowledge-bases/{kb_forbidden}/query",
            json={"query": "forbidden query"},
            headers={"X-API-Key": raw_consumer_key},
        )
        assert resp_forbidden.status_code == 403
        assert "not authorized" in resp_forbidden.json()["detail"]

        # 3. Consumer key attempted on administrative route (e.g. create KB) -> 401 Unauthorized
        resp_admin_denied = await client.post(
            "/api/v1/knowledge-bases",
            json={"name": "New KB", "slug": "new-kb", "embedding_dimension": 1024},
            headers={"X-API-Key": raw_consumer_key},
        )
        assert resp_admin_denied.status_code == 401

        # 4. Revoked key is rejected on retrieval -> 401 Unauthorized
        mock_key_record.is_active = False
        resp_revoked = await client.post(
            f"/api/v1/knowledge-bases/{kb_authorized}/query",
            json={"query": "valid query"},
            headers={"X-API-Key": raw_consumer_key},
        )
        assert resp_revoked.status_code == 401
        assert "revoked" in resp_revoked.json()["detail"]

        # 5. Expired key is rejected on retrieval -> 401 Unauthorized
        mock_key_record.is_active = True
        mock_key_record.expires_at = datetime.now(UTC) - timedelta(hours=1)
        resp_expired = await client.post(
            f"/api/v1/knowledge-bases/{kb_authorized}/query",
            json={"query": "valid query"},
            headers={"X-API-Key": raw_consumer_key},
        )
        assert resp_expired.status_code == 401
        assert "expired" in resp_expired.json()["detail"]
