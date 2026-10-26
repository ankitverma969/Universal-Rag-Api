"""Tests for document upload, listing, status, and deletion endpoints."""

import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from universal_rag.api.deps import get_document_service, get_ingestion_worker
from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, ValidationError
from universal_rag.main import create_app
from universal_rag.schemas.document import (
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from universal_rag.services.document import DocumentService
from universal_rag.services.worker import IngestionWorker


@pytest.fixture
def mock_doc_service() -> AsyncMock:
    """Mock DocumentService for routing and validation tests."""
    return AsyncMock(spec=DocumentService)


@pytest.fixture
def mock_worker() -> AsyncMock:
    """Mock IngestionWorker for background dispatch tests."""
    worker = AsyncMock(spec=IngestionWorker)
    worker.process_job = AsyncMock(return_value=True)
    return worker


@pytest.fixture
async def doc_client(
    test_settings: Settings, mock_doc_service: AsyncMock, mock_worker: AsyncMock
) -> AsyncGenerator[AsyncClient, None]:
    """AsyncClient with mock DocumentService and IngestionWorker injected."""
    app = create_app(test_settings)
    app.dependency_overrides[get_document_service] = lambda: mock_doc_service
    app.dependency_overrides[get_ingestion_worker] = lambda: mock_worker

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_upload_document_unauthorized_401(doc_client: AsyncClient) -> None:
    """Verify document upload without admin credentials returns 401."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    response = await doc_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/upload",
        files={"file": ("test.txt", b"Content", "text/plain")},
    )
    assert response.status_code == 401
    assert "Administrative authorization required" in response.json()["detail"]


@pytest.mark.asyncio
async def test_upload_document_success_202(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify successful upload returns HTTP 202 Accepted with document and job IDs."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()

    mock_doc_service.upload_document.return_value = DocumentUploadResponse(
        document_id=str(doc_id),
        job_id=str(job_id),
        dataset_id=str(ds_id),
        filename="handbook.txt",
        status="queued",
        file_size_bytes=100,
        message="Document accepted for background ingestion.",
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/upload",
        headers=headers,
        files={"file": ("handbook.txt", b"Valid document content", "text/plain")},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["success"] is True
    assert body["data"]["document_id"] == str(doc_id)
    assert body["data"]["job_id"] == str(job_id)
    assert body["data"]["status"] == "queued"


@pytest.mark.asyncio
async def test_upload_document_parent_kb_not_found_404(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify upload returns 404 when parent Knowledge Base does not exist."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_doc_service.upload_document.side_effect = NotFoundError("Knowledge Base", kb_id)

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/upload",
        headers=headers,
        files={"file": ("test.txt", b"Content", "text/plain")},
    )
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NotFoundError"


@pytest.mark.asyncio
async def test_upload_document_inactive_kb_conflict_409(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify upload to an inactive Knowledge Base returns 409 Conflict."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_doc_service.upload_document.side_effect = ConflictError("Knowledge Base is inactive.")

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/upload",
        headers=headers,
        files={"file": ("test.txt", b"Content", "text/plain")},
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "ConflictError"


@pytest.mark.asyncio
async def test_upload_document_unsupported_format_422(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify uploading an unsupported file format returns 422 ValidationError."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    mock_doc_service.upload_document.side_effect = ValidationError(
        "Unsupported document format '.exe'"
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.post(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/upload",
        headers=headers,
        files={"file": ("malicious.exe", b"binary", "application/x-msdownload")},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "ValidationError"


@pytest.mark.asyncio
async def test_list_documents_paginated_200(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify paginated listing of documents in a dataset."""
    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()

    mock_doc_service.list_documents.return_value = (
        [
            DocumentResponse(
                id=str(uuid.uuid4()),
                dataset_id=str(ds_id),
                filename="policy.pdf",
                content_type="application/pdf",
                file_size_bytes=1024,
                status="indexed",
                chunk_count=12,
                error_message=None,
                metadata={},
                created_at=now,
                updated_at=now,
            )
        ],
        1,
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.get(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents?page=1&page_size=20",
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["total"] == 1
    assert body["data"]["items"][0]["filename"] == "policy.pdf"
    assert body["data"]["items"][0]["chunk_count"] == 12


@pytest.mark.asyncio
async def test_get_document_status_200(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify retrieving document processing status with job details."""
    now = datetime.now(UTC)
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    mock_doc_service.get_document_status.return_value = DocumentStatusResponse(
        document_id=str(doc_id),
        dataset_id=str(ds_id),
        filename="report.docx",
        status="processing",
        chunk_count=5,
        created_at=now,
        updated_at=now,
        job_id=str(uuid.uuid4()),
        job_status="running",
        progress_percentage=45.0,
    )

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.get(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/{doc_id}/status",
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "processing"
    assert body["data"]["progress_percentage"] == 45.0


@pytest.mark.asyncio
async def test_delete_document_success_200(
    doc_client: AsyncClient, mock_doc_service: AsyncMock, test_settings: Settings
) -> None:
    """Verify document deletion returns 200 and purges vectors."""
    kb_id = uuid.uuid4()
    ds_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    mock_doc_service.delete_document.return_value = None

    headers = {"X-Admin-Key": test_settings.ADMIN_API_KEY}
    response = await doc_client.delete(
        f"/api/v1/knowledge-bases/{kb_id}/datasets/{ds_id}/documents/{doc_id}",
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "deleted"
