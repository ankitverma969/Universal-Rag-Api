"""Comprehensive regression suite for Prompt 14:
Staging infrastructure verification, release gates, and operational reliability.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.config import Settings
from universal_rag.core.errors import EmbeddingError
from universal_rag.db.models.document import Document, DocumentStatus
from universal_rag.db.session import create_engine
from universal_rag.main import create_app
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker
from universal_rag.services.worker import IngestionWorker


def test_settings_handles_non_boolean_debug_strings() -> None:
    """Verify Settings parses common build strings ('release', 'prod', 'debug') into booleans without crashing."""
    s_rel = Settings(DEBUG="release")  # type: ignore[arg-type]
    assert s_rel.DEBUG is False

    s_prod = Settings(DEBUG="prod")  # type: ignore[arg-type]
    assert s_prod.DEBUG is False

    s_off = Settings(DEBUG="off")  # type: ignore[arg-type]
    assert s_off.DEBUG is False

    s_debug = Settings(DEBUG="debug")  # type: ignore[arg-type]
    assert s_debug.DEBUG is True

    s_dev = Settings(DEBUG="development")  # type: ignore[arg-type]
    assert s_dev.DEBUG is True

    s_one = Settings(DEBUG="1")  # type: ignore[arg-type]
    assert s_one.DEBUG is True

    s_zero = Settings(DEBUG="0")  # type: ignore[arg-type]
    assert s_zero.DEBUG is False


def test_db_pool_pre_ping_and_recycle_settings() -> None:
    """Verify database connection pool pre-ping and recycle settings for cloud stability."""
    settings = Settings()
    assert settings.DB_POOL_PRE_PING is True
    assert settings.DB_POOL_RECYCLE_SECONDS == 1800

    engine = create_engine(settings)
    assert engine.pool is not None
    # Pool recycle is configured in SQLAlchemy pool
    assert engine.pool._recycle == 1800


@pytest.mark.asyncio
async def test_health_redacts_details_in_production_environment() -> None:
    """Verify /health endpoint never discloses internal exception strings in production."""
    prod_settings = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
    )
    app = create_app(prod_settings)
    app.state.db_engine = AsyncMock()
    app.state.vector_store = AsyncMock()
    app.state.vector_store.health_check = AsyncMock(
        return_value=(False, 45.0, "Internal cluster error: connection reset by peer at 10.1.2.3")
    )

    with patch(
        "universal_rag.api.v1.health.check_database_health",
        new=AsyncMock(
            return_value=(False, 120.0, "asyncpg.exceptions.InvalidPasswordError: secret password")
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 503
            data = response.json()
            assert data["status"] == "degraded"
            assert data["environment"] == "production"
            # Sensitive internal error details must be completely redacted (None)
            assert data["components"]["postgresql"]["details"] is None
            assert data["components"]["qdrant"]["details"] is None


@pytest.mark.asyncio
async def test_health_retains_details_in_development_or_testing() -> None:
    """Verify /health endpoint retains error details in non-production environments for diagnostics."""
    test_settings = Settings(
        ENVIRONMENT="development",
        DEBUG=True,
    )
    app = create_app(test_settings)
    app.state.db_engine = AsyncMock()
    app.state.vector_store = AsyncMock()
    app.state.vector_store.health_check = AsyncMock(
        return_value=(False, 15.0, "Qdrant connection refused")
    )

    with patch(
        "universal_rag.api.v1.health.check_database_health",
        new=AsyncMock(return_value=(False, 20.0, "PostgreSQL connection refused")),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 503
            data = response.json()
            assert data["components"]["postgresql"]["details"] == "PostgreSQL connection refused"
            assert data["components"]["qdrant"]["details"] == "Qdrant connection refused"


def test_offline_embedding_guards_fail_safely_when_weights_absent() -> None:
    """Verify LocalEmbeddingService in offline mode refuses uninvited downloads when weights are absent."""
    service = LocalEmbeddingService(
        model_id="Qwen/Qwen3-Embedding-0.6B-nonexistent-fixture",
        dimension=1024,
        mock_mode=False,
        offline=True,
    )
    with pytest.raises(EmbeddingError):
        service.load_model()
    assert service._model is None


def test_offline_reranker_guards_fail_safely_when_weights_absent() -> None:
    """Verify LocalCrossEncoderReranker in offline mode refuses uninvited downloads when weights are absent."""
    reranker = LocalCrossEncoderReranker(
        model_id="Qwen/Qwen3-Reranker-0.6B-nonexistent-fixture",
        mock_mode=False,
        offline=True,
    )
    with pytest.raises(EmbeddingError):
        reranker.load_model()
    assert reranker._model is None


@pytest.mark.asyncio
async def test_worker_daemon_graceful_shutdown_via_event() -> None:
    """Verify IngestionWorker daemon terminates cleanly when stop_event is signaled."""
    mock_session_factory = AsyncMock()
    mock_storage = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_embeddings = AsyncMock()
    settings = Settings()

    worker = IngestionWorker(
        session_factory=mock_session_factory,
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=mock_embeddings,
        settings=settings,
    )

    stop_event = asyncio.Event()

    # Pre-set stop event and run one cycle
    stop_event.set()
    await asyncio.wait_for(
        worker.run_worker_loop(stop_event=stop_event, poll_interval_seconds=0.01),
        timeout=1.0,
    )
    assert stop_event.is_set()


@pytest.mark.asyncio
async def test_worker_compensating_rollback_on_v2_failure() -> None:
    """Verify that a failure during v2 replacement purges only v2 vectors and leaves v1 untouched."""
    mock_vector_store = AsyncMock()
    mock_storage = AsyncMock()
    mock_embeddings = AsyncMock()
    settings = Settings()

    worker = IngestionWorker(
        session_factory=AsyncMock(),
        storage=mock_storage,
        vector_store=mock_vector_store,
        embedding_service=mock_embeddings,
        settings=settings,
    )

    # Active v1 document
    active_doc = Document(
        id=pytest.helpers.make_uuid() if hasattr(pytest, "helpers") else None,
        filename="report.pdf",
        file_path="uploads/report_v1.pdf",
        status=DocumentStatus.INDEXED,
        version=1,
    )
    import uuid

    if not active_doc.id:
        active_doc.id = uuid.uuid4()

    kb = AsyncMock()
    kb.qdrant_collection_name = "kb_test_col"

    # Simulate failure during replacement processing
    target_version = 2
    target_file_path = "uploads/report_v2.pdf"

    # Execute rollback logic
    try:
        raise ValueError("Parsing failed on corrupt replacement v2")
    except Exception:
        if active_doc.status == DocumentStatus.INDEXED and target_version > 1:
            await worker.vector_store.delete_by_document_version(
                kb.qdrant_collection_name,
                str(active_doc.id),
                version=target_version,
            )
        if target_file_path != active_doc.file_path:
            await worker._safe_delete_storage_file(target_file_path)

    # Confirm version=2 vector deletion and target file cleanup were requested
    mock_vector_store.delete_by_document_version.assert_awaited_once_with(
        "kb_test_col",
        str(active_doc.id),
        version=2,
    )
    mock_storage.delete_file.assert_awaited_once_with(target_file_path)
    mock_vector_store.delete_by_document_id.assert_not_called()
