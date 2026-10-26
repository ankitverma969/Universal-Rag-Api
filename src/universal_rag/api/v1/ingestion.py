"""Ingestion tracking and website crawling routes."""

import uuid

from fastapi import APIRouter, HTTPException, status

from universal_rag.schemas.common import APIResponse
from universal_rag.schemas.ingestion import IngestionJobResponse, WebCrawlRequest

router = APIRouter(prefix="/ingestion", tags=["Ingestion & Web Crawling"])


@router.get(
    "/jobs/{job_id}",
    response_model=APIResponse[IngestionJobResponse],
    summary="Get ingestion job status",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def get_job_status(job_id: uuid.UUID) -> APIResponse[IngestionJobResponse]:
    """Inspect background ingestion progress, status, and error logs."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Ingestion job inspection will be activated in Phase 3.",
    )


@router.post(
    "/crawl",
    response_model=APIResponse[IngestionJobResponse],
    summary="Trigger official website crawling",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def trigger_web_crawl(payload: WebCrawlRequest) -> APIResponse[IngestionJobResponse]:
    """Enqueue controlled crawl of approved official web domains."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Official website crawling will be activated in Phase 5.",
    )
