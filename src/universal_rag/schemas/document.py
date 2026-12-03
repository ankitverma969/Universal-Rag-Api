"""Document metadata, upload, and status schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["pending", "processing", "indexed", "failed"]


class DocumentResponse(BaseModel):
    """Schema for document representation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    dataset_id: str
    filename: str
    content_type: str
    file_size_bytes: int
    status: DocumentStatus
    version: int = 1
    chunk_count: int = 0
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    """Schema returned upon successful durable upload and job acceptance (HTTP 202)."""

    document_id: str
    job_id: str
    dataset_id: str
    filename: str
    status: str
    file_size_bytes: int
    message: str = "Document accepted for ingestion"


class DocumentStatusResponse(BaseModel):
    """Schema for detailed document processing status."""

    document_id: str
    dataset_id: str
    filename: str
    status: DocumentStatus
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    job_id: str | None = None
    job_status: str | None = None
    progress_percentage: float | None = None


class DocumentUpdate(BaseModel):
    """Schema for updating document metadata."""

    model_config = ConfigDict(extra="forbid")

    metadata: dict[str, Any]
