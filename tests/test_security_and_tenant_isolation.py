"""Regression test suite for Categories C and V: Security, Authentication, Authorization, and Tenant Isolation."""

import hashlib
import io
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from universal_rag.api.deps import require_admin_auth, require_retrieval_auth
from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, StorageError
from universal_rag.db.models.api_key import ConsumerApiKey
from universal_rag.db.models.knowledge_base import KnowledgeBase
from universal_rag.schemas.api_key import ConsumerApiKeyCreate
from universal_rag.services.api_key import ConsumerApiKeyService
from universal_rag.services.storage.local import LocalStorage

# ---------------------------------------------------------------------------
# 1. Consumer API Key Generation, Hashing & Lifecycle Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consumer_api_key_creation_entropy_and_hashing() -> None:
    """Verify consumer key generation uses high entropy, prefix 'rag_', and SHA256 at rest."""
    mock_session = AsyncMock()
    service = ConsumerApiKeyService(session=mock_session)

    kb_id = uuid.uuid4()
    mock_kb = KnowledgeBase(
        id=kb_id,
        name="Security KB",
        slug="security-kb",
        is_active=True,
    )
    service.kb_repo.get_by_id = AsyncMock(return_value=mock_kb)  # type: ignore[method-assign]

    created_records: list[dict[str, Any]] = []

    async def mock_create(**kwargs: Any) -> Any:
        created_records.append(kwargs)
        rec = MagicMock(spec=ConsumerApiKey)
        for k, v in kwargs.items():
            setattr(rec, k, v)
        rec.created_at = datetime.now(UTC)
        return rec

    service.key_repo.create = AsyncMock(side_effect=mock_create)  # type: ignore[method-assign]

    # Create two keys and verify entropy / distinctness
    payload_1 = ConsumerApiKeyCreate(name="App Alpha", knowledge_base_ids=[kb_id])
    res_1 = await service.create_key(payload_1)

    payload_2 = ConsumerApiKeyCreate(name="App Beta", knowledge_base_ids=[kb_id])
    res_2 = await service.create_key(payload_2)

    # Invariants
    assert res_1.raw_key.startswith("rag_")
    assert res_2.raw_key.startswith("rag_")
    assert res_1.raw_key != res_2.raw_key
    assert len(res_1.raw_key) >= 40

    # Verify only hash is persisted, never raw secret
    assert len(created_records) == 2
    record_1 = created_records[0]
    assert record_1["hashed_key"] != res_1.raw_key
    assert record_1["hashed_key"] == hashlib.sha256(res_1.raw_key.encode("utf-8")).hexdigest()
    assert record_1["key_prefix"] == res_1.raw_key[:12]


@pytest.mark.asyncio
async def test_consumer_api_key_creation_inactive_or_missing_kb() -> None:
    """Verify key creation refuses to scope to missing or inactive Knowledge Bases."""
    mock_session = AsyncMock()
    service = ConsumerApiKeyService(session=mock_session)

    # 1. Missing KB
    service.kb_repo.get_by_id = AsyncMock(return_value=None)  # type: ignore[method-assign]
    payload = ConsumerApiKeyCreate(name="Bad Key", knowledge_base_ids=[uuid.uuid4()])
    with pytest.raises(NotFoundError):
        await service.create_key(payload)

    # 2. Inactive KB
    inactive_kb = KnowledgeBase(id=uuid.uuid4(), name="Inactive", slug="inactive", is_active=False)
    service.kb_repo.get_by_id = AsyncMock(return_value=inactive_kb)  # type: ignore[method-assign]
    with pytest.raises(ConflictError):
        await service.create_key(payload)


# ---------------------------------------------------------------------------
# 2. Authentication & Authorization Scoping Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_admin_auth_success_and_failures() -> None:
    """Verify admin auth requires matching key or token and rejects unauthorized attempts."""
    settings = Settings(
        ADMIN_API_KEY="super-secret-admin-key", SECRET_KEY="app-secret-key-16-bytes"
    )

    # 1. Valid X-Admin-Key
    auth = await require_admin_auth(settings=settings, x_admin_key="super-secret-admin-key")
    assert auth["role"] == "admin"

    # 2. Valid X-API-Key with admin secret
    auth_api = await require_admin_auth(settings=settings, x_api_key="super-secret-admin-key")
    assert auth_api["role"] == "admin"

    # 3. Invalid admin key
    with pytest.raises(HTTPException) as exc_info:
        await require_admin_auth(settings=settings, x_admin_key="wrong-admin-key")
    assert exc_info.value.status_code == 401

    # 4. Missing credentials
    with pytest.raises(HTTPException) as exc_info:
        await require_admin_auth(settings=settings)
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_retrieval_auth_consumer_key_lifecycle_and_scoping() -> None:
    """Verify retrieval authentication with active, revoked, and expired consumer keys."""
    settings = Settings(ADMIN_API_KEY="admin-secret", SECRET_KEY="app-secret-key-16-bytes")
    raw_key = "rag_test_token_secret_1234567890abcdef"
    hashed_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    key_id = uuid.uuid4()
    authorized_kb = uuid.uuid4()

    mock_request = MagicMock()
    mock_session = AsyncMock()
    mock_session_factory = MagicMock()
    mock_session_factory.return_value.__aenter__.return_value = mock_session
    mock_session_factory.return_value.__aexit__.return_value = None
    mock_request.app.state.session_factory = mock_session_factory

    # 1. Valid Active Consumer Key
    active_key = ConsumerApiKey(
        id=key_id,
        name="Active App",
        key_prefix="rag_test_tok",
        hashed_key=hashed_key,
        knowledge_base_ids=[str(authorized_kb)],
        is_active=True,
        expires_at=None,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "universal_rag.api.deps.ConsumerApiKeyRepository.get_by_hashed_key",
            AsyncMock(return_value=active_key),
        )
        mp.setattr(
            "universal_rag.api.deps.ConsumerApiKeyRepository.record_usage",
            AsyncMock(),
        )

        auth = await require_retrieval_auth(
            settings=settings,
            request=mock_request,
            x_api_key=raw_key,
        )
        assert auth["role"] == "consumer"
        assert str(authorized_kb) in auth["authorized_kb_ids"]

    # 2. Revoked Consumer Key
    revoked_key = ConsumerApiKey(
        id=key_id,
        name="Revoked App",
        key_prefix="rag_test_tok",
        hashed_key=hashed_key,
        knowledge_base_ids=[str(authorized_kb)],
        is_active=False,
        expires_at=None,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "universal_rag.api.deps.ConsumerApiKeyRepository.get_by_hashed_key",
            AsyncMock(return_value=revoked_key),
        )
        with pytest.raises(HTTPException) as exc_info:
            await require_retrieval_auth(
                settings=settings,
                request=mock_request,
                x_api_key=raw_key,
            )
        assert exc_info.value.status_code == 401
        assert "revoked" in exc_info.value.detail.lower()

    # 3. Expired Consumer Key
    expired_key = ConsumerApiKey(
        id=key_id,
        name="Expired App",
        key_prefix="rag_test_tok",
        hashed_key=hashed_key,
        knowledge_base_ids=[str(authorized_kb)],
        is_active=True,
        expires_at=datetime.now(UTC) - timedelta(hours=1),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "universal_rag.api.deps.ConsumerApiKeyRepository.get_by_hashed_key",
            AsyncMock(return_value=expired_key),
        )
        with pytest.raises(HTTPException) as exc_info:
            await require_retrieval_auth(
                settings=settings,
                request=mock_request,
                x_api_key=raw_key,
            )
        assert exc_info.value.status_code == 401
        assert "expired" in exc_info.value.detail.lower()


# ---------------------------------------------------------------------------
# 3. Path Traversal & Filesystem Security Tests
# ---------------------------------------------------------------------------


def test_local_storage_path_traversal_detection(tmp_path: Path) -> None:
    """Verify LocalStorage strictly forbids path traversal in storage keys."""
    storage = LocalStorage(base_dir=tmp_path)

    traversal_keys = [
        "../../../etc/passwd",
        "..\\..\\windows\\system32\\cmd.exe",
        "dataset_1/../../secret.txt",
        "/etc/shadow",
        "C:\\Windows\\System32\\calc.exe",
        "dataset_1/..//..//passwords.json",
    ]

    for bad_key in traversal_keys:
        with pytest.raises(StorageError) as exc_info:
            storage._resolve_key(bad_key)
        assert "path traversal" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_local_storage_filename_sanitization_and_isolation(tmp_path: Path) -> None:
    """Verify saved files sanitize malicious filenames and remain confined in dataset directory."""
    storage = LocalStorage(base_dir=tmp_path)
    dataset_id = uuid.uuid4()

    malicious_filename = "../../../evil\x00_script;rm -rf;.pdf"
    content = b"PDF-1.4 test safe content"
    stream = io.BytesIO(content)

    metadata = await storage.save_file(
        stream=stream,
        filename=malicious_filename,
        dataset_id=dataset_id,
        max_size_bytes=1024 * 1024,
        content_type="application/pdf",
    )

    # Invariants
    assert metadata.file_size_bytes == len(content)
    assert metadata.sha256_checksum == hashlib.sha256(content).hexdigest()
    # Key must be namespaced under dataset_id
    assert metadata.storage_key.startswith(f"{dataset_id}/")
    # File must exist inside the storage base dir
    resolved_path = storage._resolve_key(metadata.storage_key)
    assert resolved_path.exists()
    assert resolved_path.is_relative_to(tmp_path)
    # Malicious tokens like '..' or ';' must not be in the final filename
    assert ".." not in resolved_path.name
    assert ";" not in resolved_path.name


@pytest.mark.asyncio
async def test_local_storage_streaming_size_limit_and_cleanup(tmp_path: Path) -> None:
    """Verify streaming limit aborts oversized upload and unlinks partial temporary file."""
    storage = LocalStorage(base_dir=tmp_path)
    dataset_id = uuid.uuid4()

    oversized_content = b"X" * (100 * 1024)  # 100 KB
    max_size = 10 * 1024  # 10 KB limit
    stream = io.BytesIO(oversized_content)

    from universal_rag.core.errors import ValidationError

    with pytest.raises(ValidationError):
        await storage.save_file(
            stream=stream,
            filename="large_file.txt",
            dataset_id=dataset_id,
            max_size_bytes=max_size,
            content_type="text/plain",
        )

    # Verify no partial files were left on disk
    dataset_dir = tmp_path / str(dataset_id)
    if dataset_dir.exists():
        assert list(dataset_dir.iterdir()) == []
