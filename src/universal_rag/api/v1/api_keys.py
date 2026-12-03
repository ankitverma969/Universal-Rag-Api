"""Administrative API routes for managing consumer retrieval API keys."""

import uuid

from fastapi import APIRouter, Query, status

from universal_rag.api.deps import AdminAuthDep, ConsumerApiKeyServiceDep
from universal_rag.schemas.api_key import (
    ConsumerApiKeyCreate,
    ConsumerApiKeyCreatedResponse,
    ConsumerApiKeyResponse,
)
from universal_rag.schemas.common import APIResponse

router = APIRouter(prefix="/consumer-keys", tags=["Consumer API Keys"])


@router.post(
    "",
    response_model=APIResponse[ConsumerApiKeyCreatedResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Create a scoped consumer API key (Admin only)",
)
async def create_consumer_api_key(
    payload: ConsumerApiKeyCreate,
    admin_auth: AdminAuthDep,
    service: ConsumerApiKeyServiceDep,
) -> APIResponse[ConsumerApiKeyCreatedResponse]:
    """Create a high-entropy consumer API key authorized for specific Knowledge Bases.

    Discloses the raw secret API key only once in the creation response.
    The secret is hashed before storage; it cannot be recovered afterwards.
    """
    key_response = await service.create_key(payload)
    return APIResponse(
        success=True,
        message="Consumer API key created successfully. Store the raw_key securely; it will not be displayed again.",
        data=key_response,
    )


@router.get(
    "",
    response_model=APIResponse[list[ConsumerApiKeyResponse]],
    status_code=status.HTTP_200_OK,
    summary="List consumer API keys (Admin only)",
)
async def list_consumer_api_keys(
    admin_auth: AdminAuthDep,
    service: ConsumerApiKeyServiceDep,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
) -> APIResponse[list[ConsumerApiKeyResponse]]:
    """List metadata for consumer API keys without disclosing plaintext secrets or full hashes."""
    keys = await service.list_keys(offset=offset, limit=limit)
    return APIResponse(
        success=True,
        message=f"Retrieved {len(keys)} consumer API key(s).",
        data=keys,
    )


@router.delete(
    "/{key_id}",
    response_model=APIResponse[dict[str, str]],
    status_code=status.HTTP_200_OK,
    summary="Revoke a consumer API key (Admin only)",
)
async def revoke_consumer_api_key(
    key_id: uuid.UUID,
    admin_auth: AdminAuthDep,
    service: ConsumerApiKeyServiceDep,
) -> APIResponse[dict[str, str]]:
    """Revoke a consumer API key immediately. Revoked keys cannot authenticate for retrieval."""
    await service.revoke_key(key_id)
    return APIResponse(
        success=True,
        message=f"Consumer API key '{key_id}' has been revoked.",
        data={"key_id": str(key_id), "status": "revoked"},
    )
