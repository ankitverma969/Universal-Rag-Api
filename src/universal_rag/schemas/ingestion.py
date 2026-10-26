"""Ingestion job schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class IngestionJobResponse(BaseModel):
    """Schema for ingestion job status."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    knowledge_base_id: str | None = None
    dataset_id: str
    document_id: str | None = None
    source_type: Literal["file_upload", "web_crawl", "api"]
    status: JobStatus
    progress_percentage: float = 0.0
    processed_chunks: int = 0
    total_chunks: int = 0
    error_details: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class WebCrawlRequest(BaseModel):
    """Schema to trigger controlled official website ingestion."""

    dataset_id: str
    target_url: str = Field(description="URL of approved official website")
    max_depth: int = Field(default=2, ge=1, le=5)
    max_pages: int = Field(default=20, ge=1, le=100)
    allowed_domains: list[str] = Field(default_factory=list)
