"""Dataset management routes scoped to Knowledge Bases."""

import math
import uuid

from fastapi import APIRouter, Depends, Query, status

from universal_rag.api.deps import AdminAuthDep, DatasetServiceDep
from universal_rag.schemas.common import APIResponse, PaginatedResponse, PaginationParams
from universal_rag.schemas.dataset import DatasetCreate, DatasetResponse, DatasetUpdate

router = APIRouter(
    prefix="/knowledge-bases/{knowledge_base_id}/datasets",
    tags=["Datasets"],
)


@router.post(
    "",
    response_model=APIResponse[DatasetResponse],
    summary="Create a new dataset in a Knowledge Base",
    status_code=status.HTTP_201_CREATED,
)
async def create_dataset(
    knowledge_base_id: uuid.UUID,
    payload: DatasetCreate,
    service: DatasetServiceDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[DatasetResponse]:
    """Create a logical dataset scoped to a Knowledge Base."""
    actor = admin_auth.get("sub", "admin")
    dataset_response = await service.create_dataset(
        knowledge_base_id=knowledge_base_id,
        payload=payload,
        actor=actor,
    )
    return APIResponse(
        success=True,
        message=f"Dataset '{dataset_response.name}' created successfully.",
        data=dataset_response,
    )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[DatasetResponse]],
    summary="List datasets within a Knowledge Base",
    status_code=status.HTTP_200_OK,
)
async def list_datasets(
    knowledge_base_id: uuid.UUID,
    service: DatasetServiceDep,
    pagination: PaginationParams = Depends(),
) -> APIResponse[PaginatedResponse[DatasetResponse]]:
    """Fetch paginated datasets belonging to a specific Knowledge Base with document counts."""
    items, total = await service.list_datasets(
        knowledge_base_id=knowledge_base_id,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    total_pages = math.ceil(total / pagination.page_size) if total > 0 else 0

    return APIResponse(
        success=True,
        message="Datasets fetched successfully.",
        data=PaginatedResponse(
            items=items,
            total=total,
            page=pagination.page,
            page_size=pagination.page_size,
            total_pages=total_pages,
        ),
    )


@router.get(
    "/{dataset_id}",
    response_model=APIResponse[DatasetResponse],
    summary="Get dataset by ID within a Knowledge Base",
    status_code=status.HTTP_200_OK,
)
async def get_dataset(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    service: DatasetServiceDep,
) -> APIResponse[DatasetResponse]:
    """Retrieve metadata and document count for a single dataset within its parent Knowledge Base."""
    dataset_response = await service.get_dataset(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
    )
    return APIResponse(
        success=True,
        message="Dataset fetched successfully.",
        data=dataset_response,
    )


@router.patch(
    "/{dataset_id}",
    response_model=APIResponse[DatasetResponse],
    summary="Update dataset metadata",
    status_code=status.HTTP_200_OK,
)
async def update_dataset(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    payload: DatasetUpdate,
    service: DatasetServiceDep,
    admin_auth: AdminAuthDep,
) -> APIResponse[DatasetResponse]:
    """Update name, description, or metadata for an existing dataset."""
    actor = admin_auth.get("sub", "admin")
    dataset_response = await service.update_dataset(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        payload=payload,
        actor=actor,
    )
    return APIResponse(
        success=True,
        message=f"Dataset '{dataset_response.name}' updated successfully.",
        data=dataset_response,
    )


@router.delete(
    "/{dataset_id}",
    response_model=APIResponse[dict[str, str]],
    summary="Delete dataset",
    status_code=status.HTTP_200_OK,
)
async def delete_dataset(
    knowledge_base_id: uuid.UUID,
    dataset_id: uuid.UUID,
    service: DatasetServiceDep,
    admin_auth: AdminAuthDep,
    force: bool = Query(
        default=False,
        description="Force deletion including all contained documents and purged vectors.",
    ),
) -> APIResponse[dict[str, str]]:
    """Delete dataset record from PostgreSQL and purge associated vector points from Qdrant."""
    actor = admin_auth.get("sub", "admin")
    await service.delete_dataset(
        knowledge_base_id=knowledge_base_id,
        dataset_id=dataset_id,
        force=force,
        actor=actor,
    )
    return APIResponse(
        success=True,
        message=f"Dataset '{dataset_id}' and associated vector points deleted successfully.",
        data={"id": str(dataset_id), "status": "deleted"},
    )
