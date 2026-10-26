"""Retrieval API routes for external chatbots and LLM applications."""

from fastapi import APIRouter, HTTPException, status

from universal_rag.schemas.common import APIResponse
from universal_rag.schemas.query import (
    RetrievalRequest,
    RetrievalResponse,
)

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post(
    "",
    response_model=APIResponse[RetrievalResponse],
    summary="Retrieve relevant chunks for a raw-text query",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def retrieve(payload: RetrievalRequest) -> APIResponse[RetrievalResponse]:
    """Accept raw text queries, encode with local embedding model, and return matching chunks.

    Consuming chatbots will independently handle their system prompt and send the
    retrieved chunks to their own LLM.
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Retrieval pipeline will be activated in Phase 4.",
    )
