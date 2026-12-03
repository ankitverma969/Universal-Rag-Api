"""Ingestion tracking and website crawling routes."""

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from universal_rag.api.deps import AdminAuthDep, JobRepoDep, WorkerDep
from universal_rag.core.errors import NotFoundError
from universal_rag.schemas.common import APIResponse
from universal_rag.schemas.ingestion import IngestionJobResponse, WebCrawlRequest

router = APIRouter(prefix="/ingestion", tags=["Ingestion & Web Crawling"])


@router.post(
    "/recover",
    response_model=APIResponse[dict[str, Any]],
    summary="Recover and reprocess stuck ingestion jobs",
    status_code=status.HTTP_200_OK,
)
async def recover_jobs(
    worker: WorkerDep,
    admin_auth: AdminAuthDep,
    batch_size: int = Query(default=10, ge=1, le=100),
) -> APIResponse[dict[str, Any]]:
    """Scan for stuck or expired ingestion jobs and attempt recovery."""
    recovered_ids = await worker.recover_stuck_jobs(batch_size=batch_size)
    return APIResponse(
        success=True,
        message=f"Recovered {len(recovered_ids)} ingestion jobs.",
        data={"recovered_count": len(recovered_ids), "job_ids": [str(j) for j in recovered_ids]},
    )


@router.get(
    "/jobs/{job_id}",
    response_model=APIResponse[IngestionJobResponse],
    summary="Get ingestion job status",
    status_code=status.HTTP_200_OK,
)
async def get_job_status(
    job_id: uuid.UUID,
    job_repo: JobRepoDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[IngestionJobResponse]:
    """Inspect background ingestion progress, status, and error logs."""
    job = await job_repo.get_by_id(job_id)
    if job is None:
        raise NotFoundError("IngestionJob", job_id)

    return APIResponse(
        success=True,
        message="Ingestion job status fetched successfully.",
        data=IngestionJobResponse(
            id=str(job.id),
            knowledge_base_id=str(job.knowledge_base_id),
            dataset_id=str(job.dataset_id),
            document_id=str(job.document_id) if job.document_id else None,
            source_type=job.source_type,  # type: ignore[arg-type]
            status=job.status,  # type: ignore[arg-type]
            progress_percentage=job.progress_percentage,
            processed_chunks=job.processed_chunks,
            total_chunks=job.total_chunks,
            error_details=job.error_details,
            created_at=job.created_at,
            updated_at=job.updated_at,
        ),
    )


@router.post(
    "/crawl",
    response_model=APIResponse[IngestionJobResponse],
    summary="Trigger official website crawling",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def trigger_web_crawl(payload: WebCrawlRequest) -> APIResponse[IngestionJobResponse]:
    """Enqueue controlled crawl of approved official web domains (Phase 5)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Official website crawling will be activated in Phase 5.",
    )
