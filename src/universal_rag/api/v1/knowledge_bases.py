"""Knowledge Base management routes."""

import math
import uuid

from fastapi import APIRouter, Depends, Query, status

from universal_rag.api.deps import AdminAuthDep, KBServiceDep
from universal_rag.schemas.common import APIResponse, PaginatedResponse, PaginationParams
from universal_rag.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)

router = APIRouter(prefix="/knowledge-bases", tags=["Knowledge Bases"])


@router.post(
    "",
    response_model=APIResponse[KnowledgeBaseResponse],
    summary="Create a new Knowledge Base",
    status_code=status.HTTP_201_CREATED,
)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    admin_auth: AdminAuthDep,
    service: KBServiceDep,
) -> APIResponse[KnowledgeBaseResponse]:
    """Create a new Knowledge Base, provision its Qdrant collection, and persist metadata."""
    actor = admin_auth.get("sub", "admin")
    kb_response = await service.create_knowledge_base(payload, actor=actor)
    return APIResponse(
        success=True,
        message=f"Knowledge Base '{kb_response.name}' created successfully.",
        data=kb_response,
    )


@router.get(
    "",
    response_model=APIResponse[PaginatedResponse[KnowledgeBaseResponse]],
    summary="List all Knowledge Bases",
    status_code=status.HTTP_200_OK,
)
async def list_knowledge_bases(
    service: KBServiceDep,
    pagination: PaginationParams = Depends(),
) -> APIResponse[PaginatedResponse[KnowledgeBaseResponse]]:
    """Fetch paginated active Knowledge Bases with dataset counts."""
    items, total = await service.list_knowledge_bases(
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    total_pages = math.ceil(total / pagination.page_size) if total > 0 else 0

    return APIResponse(
        success=True,
        message="Knowledge bases fetched successfully.",
        data=PaginatedResponse(
            items=items,
            total=total,
            page=pagination.page,
            page_size=pagination.page_size,
            total_pages=total_pages,
        ),
    )


@router.get(
    "/{knowledge_base_id}",
    response_model=APIResponse[KnowledgeBaseResponse],
    summary="Get Knowledge Base by ID",
    status_code=status.HTTP_200_OK,
)
async def get_knowledge_base(
    knowledge_base_id: uuid.UUID,
    service: KBServiceDep,
) -> APIResponse[KnowledgeBaseResponse]:
    """Retrieve metadata, vector configuration, and dataset count for a Knowledge Base."""
    kb_response = await service.get_knowledge_base(knowledge_base_id)
    return APIResponse(
        success=True,
        message="Knowledge Base fetched successfully.",
        data=kb_response,
    )


@router.patch(
    "/{knowledge_base_id}",
    response_model=APIResponse[KnowledgeBaseResponse],
    summary="Update Knowledge Base",
    status_code=status.HTTP_200_OK,
)
async def update_knowledge_base(
    knowledge_base_id: uuid.UUID,
    payload: KnowledgeBaseUpdate,
    admin_auth: AdminAuthDep,
    service: KBServiceDep,
) -> APIResponse[KnowledgeBaseResponse]:
    """Update supported metadata fields for an existing Knowledge Base."""
    actor = admin_auth.get("sub", "admin")
    kb_response = await service.update_knowledge_base(knowledge_base_id, payload, actor=actor)
    return APIResponse(
        success=True,
        message=f"Knowledge Base '{kb_response.name}' updated successfully.",
        data=kb_response,
    )


@router.delete(
    "/{knowledge_base_id}",
    response_model=APIResponse[dict[str, str]],
    summary="Delete Knowledge Base",
    status_code=status.HTTP_200_OK,
)
async def delete_knowledge_base(
    knowledge_base_id: uuid.UUID,
    admin_auth: AdminAuthDep,
    service: KBServiceDep,
    force: bool = Query(
        default=False,
        description="Force deletion including all contained datasets and vectors.",
    ),
) -> APIResponse[dict[str, str]]:
    """Safely delete Knowledge Base metadata from PostgreSQL and drop its Qdrant collection."""
    actor = admin_auth.get("sub", "admin")
    await service.delete_knowledge_base(knowledge_base_id, force=force, actor=actor)
    return APIResponse(
        success=True,
        message=f"Knowledge Base '{knowledge_base_id}' and associated Qdrant collection deleted successfully.",
        data={"id": str(knowledge_base_id), "status": "deleted"},
    )
