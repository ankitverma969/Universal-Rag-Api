"""Tests for PostgreSQL SQLAlchemy data models, constraints, and session lifecycle."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.api.deps import get_db_session
from universal_rag.core.errors import DatabaseError
from universal_rag.db.base import Base
from universal_rag.db.models.document import DocumentStatus
from universal_rag.db.models.ingestion import JobStatus, SourceType


def test_models_metadata_registration() -> None:
    """Verify all domain models are registered with Base metadata."""
    tables = Base.metadata.tables.keys()
    assert "users" in tables
    assert "knowledge_bases" in tables
    assert "datasets" in tables
    assert "documents" in tables
    assert "ingestion_jobs" in tables
    assert "audit_logs" in tables


def test_dataset_knowledge_base_foreign_key_and_constraint() -> None:
    """Verify Dataset table has foreign key to knowledge_bases and unique constraint."""
    dataset_table = Base.metadata.tables["datasets"]
    fk_targets = [fk.target_fullname for fk in dataset_table.foreign_keys]
    assert "knowledge_bases.id" in fk_targets

    # Verify unique constraint on (knowledge_base_id, slug)
    uq_names = {c.name for c in dataset_table.constraints if hasattr(c, "name")}
    assert "uq_dataset_kb_slug" in uq_names


def test_document_dataset_foreign_key() -> None:
    """Verify Document table has foreign key to datasets and no raw content column."""
    doc_table = Base.metadata.tables["documents"]
    fk_targets = [fk.target_fullname for fk in doc_table.foreign_keys]
    assert "datasets.id" in fk_targets

    # Ensure PostgreSQL is not burdened with raw document content (chunks belong in Qdrant)
    column_names = doc_table.columns.keys()
    assert "content" not in column_names
    assert "raw_text" not in column_names
    assert "filename" in column_names
    assert "status" in column_names


def test_document_and_job_enums() -> None:
    """Verify validated enum constants for Document and IngestionJob status."""
    assert DocumentStatus.PENDING == "pending"
    assert DocumentStatus.INDEXED == "indexed"
    assert JobStatus.QUEUED == "queued"
    assert JobStatus.RUNNING == "running"
    assert SourceType.FILE_UPLOAD == "file_upload"


@pytest.mark.asyncio
async def test_session_lifecycle_commits_on_success() -> None:
    """Verify get_db_session commits when generator block executes cleanly."""
    mock_session = AsyncMock()
    mock_factory = MagicMock()
    mock_factory.return_value.__aenter__.return_value = mock_session

    mock_request = MagicMock()
    mock_request.app.state.session_factory = mock_factory

    generator = get_db_session(mock_request)
    session = await anext(generator)
    assert session is mock_session

    # Complete generator block
    with pytest.raises(StopAsyncIteration):
        await anext(generator)

    mock_session.commit.assert_awaited_once()
    mock_session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_lifecycle_rolls_back_on_error() -> None:
    """Verify get_db_session rolls back if an exception occurs during request execution."""
    mock_session = AsyncMock()
    mock_factory = MagicMock()
    mock_factory.return_value.__aenter__.return_value = mock_session

    mock_request = MagicMock()
    mock_request.app.state.session_factory = mock_factory

    generator = get_db_session(mock_request)
    await anext(generator)

    with pytest.raises(RuntimeError):
        await generator.athrow(RuntimeError("Simulated query failure"))

    mock_session.rollback.assert_awaited_once()
    mock_session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_db_session_raises_when_uninitialized() -> None:
    """Verify DatabaseError is raised if database session factory is missing."""
    mock_request = MagicMock()
    mock_request.app.state.session_factory = None

    generator = get_db_session(mock_request)
    with pytest.raises(DatabaseError) as exc_info:
        await anext(generator)
    assert "Database connection is currently unavailable" in str(exc_info.value.message)
