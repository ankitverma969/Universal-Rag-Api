"""Document metadata and status schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["pending", "processing", "indexed", "failed"]


class DocumentResponse(BaseModel):
    """Schema for document representation."""

    id: str
    dataset_id: str
    filename: str
    content_type: str
    file_size_bytes: int
    status: DocumentStatus
    chunk_count: int = 0
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentUpdate(BaseModel):
    """Schema for updating document metadata."""

    metadata: dict[str, Any]
