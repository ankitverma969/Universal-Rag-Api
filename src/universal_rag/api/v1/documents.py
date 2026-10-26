"""Document management and file upload routes."""

import uuid

from fastapi import APIRouter, HTTPException, UploadFile, status

from universal_rag.schemas.common import APIResponse, PaginatedResponse
from universal_rag.schemas.document import DocumentResponse

router = APIRouter(prefix="/datasets/{dataset_id}/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=APIResponse[DocumentResponse],
    summary="Upload document to dataset",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def upload_document(
    dataset_id: uuid.UUID,
    file: UploadFile,
) -> APIResponse[DocumentResponse]:
    """Upload and validate a file (PDF, DOCX, TXT, MD) and enqueue for background processing."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Document upload and storage pipeline will be activated in Phase 3.",
    )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[DocumentResponse]],
    summary="List documents in dataset",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def list_documents(dataset_id: uuid.UUID) -> APIResponse[PaginatedResponse[DocumentResponse]]:
    """List documents belonging to the dataset with status and chunk stats."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Document listing will be activated in Phase 3.",
    )


@router.get(
    "/{document_id}",
    response_model=APIResponse[DocumentResponse],
    summary="Get document details",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def get_document(
    dataset_id: uuid.UUID,
    document_id: uuid.UUID,
) -> APIResponse[DocumentResponse]:
    """Retrieve metadata and indexing state for a single document."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Document detail retrieval will be activated in Phase 3.",
    )


@router.delete(
    "/{document_id}",
    response_model=APIResponse[dict[str, str]],
    summary="Delete document",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def delete_document(
    dataset_id: uuid.UUID,
    document_id: uuid.UUID,
) -> APIResponse[dict[str, str]]:
    """Delete document and purge all associated vector embeddings from Qdrant."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Document deletion will be activated in Phase 3.",
    )
