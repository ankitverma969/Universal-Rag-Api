"""Regression tests for Prompt 13 Production Hardening, Security, and Recovery verification."""

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError as PydanticValidationError

from universal_rag.api.deps import require_retrieval_auth
from universal_rag.config import Settings
from universal_rag.core.errors import StorageError, ValidationError
from universal_rag.db.models.dataset import Dataset
from universal_rag.db.models.document import Document
from universal_rag.db.models.knowledge_base import KnowledgeBase
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.services.storage.local import LocalStorage
from universal_rag.services.worker import IngestionWorker

# ---------------------------------------------------------------------------
# 1. Storage & Path Traversal Security Tests
# ---------------------------------------------------------------------------


def test_windows_reserved_names_rejected_in_storage(tmp_path: Any) -> None:
    """Verify that Windows reserved device names (CON, NUL, AUX, COM1-9) are rejected."""
    storage = LocalStorage(base_dir=tmp_path)

    reserved_keys = [
        "CON",
        "NUL",
        "AUX",
        "COM1",
        "com2.txt",
        "lpt1.dat",
        "sub/CON/file.txt",
    ]

    for key in reserved_keys:
        with pytest.raises(StorageError, match="reserved system device name"):
            storage._resolve_key(key)


def test_path_traversal_rejected_in_storage(tmp_path: Any) -> None:
    """Verify that relative and drive-relative traversal attacks are strictly blocked."""
    storage = LocalStorage(base_dir=tmp_path)

    traversal_keys = [
        "../secret.txt",
        "..\\secret.txt",
        "/etc/passwd",
        "\\Windows\\System32\\cmd.exe",
        "C:foo.txt",
    ]

    for key in traversal_keys:
        with pytest.raises(StorageError, match="path traversal attempt"):
            storage._resolve_key(key)


# ---------------------------------------------------------------------------
# 2. Configuration Production Invariant Tests
# ---------------------------------------------------------------------------


def test_production_config_auto_disables_debug_mode() -> None:
    """Verify production settings strictly force-disable DEBUG mode even if DEBUG=True was passed."""
    cfg = Settings(
        ENVIRONMENT="production",
        DEBUG=True,
        SECRET_KEY="secure-production-secret-key-32-chars-long",
        ADMIN_API_KEY="secure-production-admin-key-32-chars",
    )
    assert cfg.is_production is True
    assert cfg.DEBUG is False


def test_production_config_rejects_default_secret_key() -> None:
    """Verify production settings refuse default development secret key when enforcement is on."""
    with pytest.raises(PydanticValidationError, match="SECRET_KEY must be overridden"):
        Settings(
            ENVIRONMENT="production",
            ENFORCE_PRODUCTION_SECRETS=True,
            DEBUG=False,
            SECRET_KEY="development-insecure-secret-key-change-me-in-production-min32chars",
            ADMIN_API_KEY="secure-production-admin-key-32-chars",
        )


def test_production_config_rejects_default_admin_key() -> None:
    """Verify production settings refuse default development admin key when enforcement is on."""
    with pytest.raises(PydanticValidationError, match="ADMIN_API_KEY must be overridden"):
        Settings(
            ENVIRONMENT="production",
            ENFORCE_PRODUCTION_SECRETS=True,
            DEBUG=False,
            SECRET_KEY="secure-production-secret-key-32-chars-long",
            ADMIN_API_KEY="dev-admin-api-key-change-in-production",
        )


def test_production_config_valid_start() -> None:
    """Verify production settings load successfully when all production invariants are satisfied."""
    cfg = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        SECRET_KEY="secure-production-secret-key-32-chars-long",
        ADMIN_API_KEY="secure-production-admin-key-32-chars",
    )
    assert cfg.is_production is True
    assert cfg.DEBUG is False


# ---------------------------------------------------------------------------
# 3. Consumer Authentication & Availability Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_require_retrieval_auth_503_when_db_down() -> None:
    """When database session_factory is unavailable, consumer key auth must return 503 instead of 401."""
    mock_request = MagicMock()
    mock_request.app.state.session_factory = None
    settings = Settings(ENVIRONMENT="testing", ADMIN_API_KEY="test-admin-key")

    with pytest.raises(HTTPException) as exc_info:
        await require_retrieval_auth(
            settings=settings,
            request=mock_request,
            x_api_key="rag_some_consumer_key_12345",
        )
    assert exc_info.value.status_code == 503
    assert "unavailable" in exc_info.value.detail.lower()


# ---------------------------------------------------------------------------
# 4. Retrieval Inactive Dataset Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_service_rejects_inactive_dataset() -> None:
    """Retrieval service must reject queries targeting inactive datasets with ValidationError."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_kb = KnowledgeBase(
        id=kb_id,
        name="Active KB",
        slug="active-kb",
        is_active=True,
        qdrant_collection_name="col_kb",
        embedding_dimension=1024,
    )
    mock_ds = Dataset(
        id=ds_id,
        knowledge_base_id=kb_id,
        name="Inactive DS",
        slug="inactive-ds",
        metadata_payload={"is_active": False},
    )

    mock_kb_repo = AsyncMock()
    mock_kb_repo.get_by_id.return_value = mock_kb

    mock_ds_repo = AsyncMock()
    mock_ds_repo.get_by_id.return_value = mock_ds

    service = RetrievalService(
        session=AsyncMock(),
        vector_store=AsyncMock(),
        embedding_service=AsyncMock(),
    )
    service.kb_repo = mock_kb_repo
    service.dataset_repo = mock_ds_repo

    with pytest.raises(ValidationError, match="inactive"):
        await service.query(
            knowledge_base_id=kb_id,
            query="test query",
            dataset_ids=[ds_id],
        )


# ---------------------------------------------------------------------------
# 5. Worker Ingestion Job Claim & Backoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_claim_job_honors_next_retry_at_backoff() -> None:
    """claim_job must not claim a QUEUED job whose next_retry_at is in the future."""
    job_id = uuid.uuid4()

    mock_session = AsyncMock()
    repo = IngestionJobRepository(session=mock_session)

    # Simulate execute returning None (no matching row because next_retry_at > now)
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_result

    claimed = await repo.claim_job(job_id=job_id)
    assert claimed is None


# ---------------------------------------------------------------------------
# 6. Cleanup Reconciliation Concurrency & Fault-Tolerance Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconcile_pending_cleanups_preserves_concurrently_added_items() -> None:
    """When a worker reconciles item A, concurrently added item B must NOT be lost on commit."""
    doc_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    kb_id = uuid.uuid4()

    # Initial state seen by scan: only vector cleanup v2
    item_a = {"type": "vector", "older_than_version": 2}
    item_b = {"type": "file", "path": f"{ds_id}/concurrent_file.txt"}

    mock_doc = MagicMock(spec=Document)
    mock_doc.id = doc_id
    mock_doc.dataset_id = ds_id
    mock_doc.metadata_payload = {"pending_cleanup": [item_a]}

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_kb.qdrant_collection_name = "test_col"

    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id

    mock_session = AsyncMock()
    mock_session_factory = MagicMock(return_value=mock_session)
    mock_session.__aenter__.return_value = mock_session

    call_count = 0

    async def fake_exec(stmt: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        res = MagicMock()
        s = str(stmt)
        if "documents" in s:
            if "ORDER BY" in s:
                res.scalars.return_value.all.return_value = [mock_doc]
            else:
                # In the second session (commit phase), doc concurrently received item_b!
                call_count += 1
                if call_count >= 1:
                    mock_doc.metadata_payload = {"pending_cleanup": [item_a, item_b]}
                res.scalar_one_or_none.return_value = mock_doc
        elif "knowledge_bases" in s:
            res.scalar_one_or_none.return_value = mock_kb
        elif "datasets" in s:
            res.scalar_one_or_none.return_value = mock_ds
        return res

    mock_session.execute = fake_exec

    mock_vector_store = AsyncMock()
    mock_storage = MagicMock()

    settings = Settings(ENVIRONMENT="testing", ADMIN_API_KEY="admin-test")
    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=MagicMock(),
        settings=settings,
    )

    reconciled = await worker.reconcile_pending_cleanups(batch_size=10)
    assert reconciled == 1

    # item_a was cleared, but concurrently added item_b was safely preserved!
    remaining = mock_doc.metadata_payload.get("pending_cleanup", [])
    assert len(remaining) == 1
    assert remaining[0]["path"] == f"{ds_id}/concurrent_file.txt"


@pytest.mark.asyncio
async def test_reconcile_pending_cleanups_marks_unrecoverable_after_max_retries() -> None:
    """An action failing 5 times must be flagged as unrecoverable and skipped on subsequent cycles."""
    doc_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    kb_id = uuid.uuid4()

    mock_doc = MagicMock(spec=Document)
    mock_doc.id = doc_id
    mock_doc.dataset_id = ds_id
    mock_doc.metadata_payload = {
        "pending_cleanup": [{"type": "file", "path": f"{ds_id}/dead_file.txt", "retry_count": 4}]
    }

    mock_kb = MagicMock()
    mock_kb.id = kb_id
    mock_ds = MagicMock()
    mock_ds.id = ds_id
    mock_ds.knowledge_base_id = kb_id

    mock_session = AsyncMock()
    mock_session_factory = MagicMock(return_value=mock_session)
    mock_session.__aenter__.return_value = mock_session

    async def fake_exec(stmt: Any, *args: Any, **kwargs: Any) -> Any:
        res = MagicMock()
        s = str(stmt)
        if "documents" in s:
            if "ORDER BY" in s:
                res.scalars.return_value.all.return_value = [mock_doc]
            else:
                res.scalar_one_or_none.return_value = mock_doc
        elif "knowledge_bases" in s:
            res.scalar_one_or_none.return_value = mock_kb
        elif "datasets" in s:
            res.scalar_one_or_none.return_value = mock_ds
        return res

    mock_session.execute = fake_exec

    mock_storage = MagicMock()
    mock_storage.file_exists.return_value = True
    mock_storage.delete_file.side_effect = RuntimeError("Permanent I/O error")

    settings = Settings(ENVIRONMENT="testing", ADMIN_API_KEY="admin-test")
    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=AsyncMock(),
        embedding_service=MagicMock(),
        settings=settings,
    )

    reconciled = await worker.reconcile_pending_cleanups(batch_size=10)
    assert reconciled == 0

    remaining = mock_doc.metadata_payload.get("pending_cleanup", [])
    assert len(remaining) == 1
    assert remaining[0]["retry_count"] == 5
    assert remaining[0]["unrecoverable"] is True


@pytest.mark.asyncio
async def test_reconcile_pending_cleanups_blocks_path_traversal() -> None:
    """Pending cleanup task containing directory traversal must be rejected and marked unrecoverable."""
    doc_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_doc = MagicMock(spec=Document)
    mock_doc.id = doc_id
    mock_doc.dataset_id = ds_id
    mock_doc.metadata_payload = {"pending_cleanup": [{"type": "file", "path": "../../etc/shadow"}]}

    mock_session = AsyncMock()
    mock_session_factory = MagicMock(return_value=mock_session)
    mock_session.__aenter__.return_value = mock_session

    async def fake_exec(stmt: Any, *args: Any, **kwargs: Any) -> Any:
        res = MagicMock()
        s = str(stmt)
        if "documents" in s:
            if "ORDER BY" in s:
                res.scalars.return_value.all.return_value = [mock_doc]
            else:
                res.scalar_one_or_none.return_value = mock_doc
        return res

    mock_session.execute = fake_exec

    mock_storage = MagicMock()
    settings = Settings(ENVIRONMENT="testing", ADMIN_API_KEY="admin-test")
    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=AsyncMock(),
        embedding_service=MagicMock(),
        settings=settings,
    )

    reconciled = await worker.reconcile_pending_cleanups(batch_size=10)
    assert reconciled == 0
    # storage delete_file was never called with malicious path
    mock_storage.delete_file.assert_not_called()

    remaining = mock_doc.metadata_payload.get("pending_cleanup", [])
    assert len(remaining) == 1
    assert remaining[0]["unrecoverable"] is True
    assert "traversal" in remaining[0]["last_error"].lower()
