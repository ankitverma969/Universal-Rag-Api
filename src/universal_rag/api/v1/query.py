"""Retrieval and query API routes for external chatbots and LLM applications."""

import uuid

from fastapi import APIRouter, HTTPException, status

from universal_rag.api.deps import RetrievalAuthDep, RetrievalServiceDep
from universal_rag.schemas.common import APIResponse
from universal_rag.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrievalRequest,
    RetrievalResponse,
)

router = APIRouter(tags=["Retrieval"])


@router.post(
    "/knowledge-bases/{knowledge_base_id}/query",
    response_model=APIResponse[QueryResponse],
    summary="Query relevant chunks from a Knowledge Base",
    status_code=status.HTTP_200_OK,
)
async def query_knowledge_base(
    knowledge_base_id: uuid.UUID,
    payload: QueryRequest,
    auth: RetrievalAuthDep,
    service: RetrievalServiceDep,
) -> APIResponse[QueryResponse]:
    """Execute raw text query, generate local embeddings, and retrieve ranked chunks from Qdrant.

    Accepts administrative credentials or scoped consumer API keys.
    Returns ranked context passages, cosine similarity scores, and source metadata.
    Does NOT generate chatbot answers using an LLM.
    """
    # Enforce Knowledge Base scope for consumer keys prior to any embedding or Qdrant search
    if auth.get("role") == "consumer":
        authorized_kbs = [str(k).lower() for k in auth.get("authorized_kb_ids", [])]
        if str(knowledge_base_id).lower() not in authorized_kbs:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: API key is not authorized to access this Knowledge Base.",
            )

    response_data = await service.query(
        knowledge_base_id=knowledge_base_id,
        query=payload.query,
        dataset_ids=payload.dataset_ids,
        limit=payload.limit,
        score_threshold=payload.score_threshold,
        filter_metadata=payload.filter_metadata,
        search_mode=payload.search_mode,
        enable_reranking=payload.enable_reranking,
        candidate_pool_size=payload.candidate_pool_size,
        reranker_model_id=payload.reranker_model_id,
        diversity_mode=payload.diversity_mode,
        mmr_lambda=payload.mmr_lambda,
        max_context_tokens=payload.max_context_tokens,
        max_tokens_per_chunk=payload.max_tokens_per_chunk,
        expand_neighbors=payload.expand_neighbors,
        neighbor_window=payload.neighbor_window,
    )
    return APIResponse(
        success=True,
        message=f"Retrieved {response_data.total_results} matching context passages.",
        data=response_data,
    )


@router.post(
    "/retrieval",
    response_model=APIResponse[RetrievalResponse],
    summary="Retrieve relevant chunks (Legacy/Alternative endpoint)",
    status_code=status.HTTP_200_OK,
)
async def retrieve(
    payload: RetrievalRequest,
    auth: RetrievalAuthDep,
    service: RetrievalServiceDep,
) -> APIResponse[RetrievalResponse]:
    """Alternative retrieval endpoint accepting knowledge_base_id in the request body."""
    # Enforce Knowledge Base scope for consumer keys prior to any embedding or Qdrant search
    if auth.get("role") == "consumer":
        authorized_kbs = [str(k).lower() for k in auth.get("authorized_kb_ids", [])]
        if str(payload.knowledge_base_id).lower() not in authorized_kbs:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: API key is not authorized to access this Knowledge Base.",
            )

    response_data = await service.query(
        knowledge_base_id=payload.knowledge_base_id,
        query=payload.query,
        dataset_ids=payload.dataset_ids,
        limit=payload.limit,
        score_threshold=payload.score_threshold,
        filter_metadata=payload.filter_metadata,
    )
    return APIResponse(
        success=True,
        message=f"Retrieved {response_data.total_results} matching context passages.",
        data=RetrievalResponse(
            knowledge_base_id=response_data.knowledge_base_id,
            query=response_data.query,
            total_results=response_data.total_results,
            results=response_data.results,
        ),
    )
