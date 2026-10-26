"""Document management and upload routes scoped to Knowledge Bases and Datasets."""

import math
import uuid

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    UploadFile,
    status,
)

from universal_rag.api.deps import AdminAuthDep, DocumentServiceDep, WorkerDep
from universal_rag.schemas.common import APIResponse, PaginatedResponse, PaginationParams
from universal_rag.schemas.document import (
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)

router = APIRouter(
    prefix="/knowledge-bases/{knowledge_base_id}/datasets/{dataset_id}/documents",
    tags=["Documents & Ingestion"],
)


@router.post(
    "/upload",
    response_model=APIResponse[DocumentUploadResponse],
    summary="Upload document to dataset for background ingestion",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    service: DocumentServiceDep,
    worker: WorkerDep,
    admin_auth: AdminAuthDep,
    file: UploadFile = File(..., description="PDF, DOCX, TXT, or Markdown file to ingest"),
) -> APIResponse[DocumentUploadResponse]:
    """Validate, store durably, and enqueue a document for parsing and embedding."""
    actor = admin_auth.get("sub", "admin")
    upload_res = await service.upload_document(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        file=file,
        actor=actor,
    )

    # Dispatch asynchronous background ingestion
    background_tasks.add_task(worker.process_job, uuid.UUID(upload_res.job_id))

    return APIResponse(
        success=True,
        message=f"Document '{upload_res.filename}' accepted for background ingestion.",
        data=upload_res,
    )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[DocumentResponse]],
    summary="List documents in dataset",
    status_code=status.HTTP_200_OK,
)
async def list_documents(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    service: DocumentServiceDep,
    admin_auth: AdminAuthDep,
    pagination: PaginationParams = Depends(),
) -> APIResponse[PaginatedResponse[DocumentResponse]]:
    """List paginated documents belonging to a dataset with indexing status."""
    items, total = await service.list_documents(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    total_pages = math.ceil(total / pagination.page_size) if total > 0 else 0

    return APIResponse(
        success=True,
        message="Documents fetched successfully.",
        data=PaginatedResponse(
            items=items,
            total=total,
            page=pagination.page,
            page_size=pagination.page_size,
            total_pages=total_pages,
        ),
    )


@router.get(
    "/{document_id}",
    response_model=APIResponse[DocumentResponse],
    summary="Get document details",
    status_code=status.HTTP_200_OK,
)
async def get_document(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    document_id: uuid.UUID,
    service: DocumentServiceDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[DocumentResponse]:
    """Retrieve metadata and indexing state for a single document."""
    doc_response = await service.get_document(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        document_id=document_id,
    )
    return APIResponse(
        success=True,
        message="Document details fetched successfully.",
        data=doc_response,
    )


@router.get(
    "/{document_id}/status",
    response_model=APIResponse[DocumentStatusResponse],
    summary="Get document processing status and job progress",
    status_code=status.HTTP_200_OK,
)
async def get_document_status(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    document_id: uuid.UUID,
    service: DocumentServiceDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[DocumentStatusResponse]:
    """Inspect background ingestion progress, status, and error details."""
    status_res = await service.get_document_status(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        document_id=document_id,
    )
    return APIResponse(
        success=True,
        message="Document status fetched successfully.",
        data=status_res,
    )


@router.delete(
    "/{document_id}",
    response_model=APIResponse[dict[str, str]],
    summary="Delete document",
    status_code=status.HTTP_200_OK,
)
async def delete_document(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    document_id: uuid.UUID,
    service: DocumentServiceDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[dict[str, str]]:
    """Delete document, purge indexed vector points from Qdrant, and remove stored file."""
    actor = admin_auth.get("sub", "admin")
    await service.delete_document(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        document_id=document_id,
        actor=actor,
    )
    return APIResponse(
        success=True,
        message=f"Document '{document_id}' and all associated vector embeddings deleted successfully.",
        data={"id": str(document_id), "status": "deleted"},
    )
