"""Aggregated v1 API routing."""

from fastapi import APIRouter

from universal_rag.api.v1 import (
    auth_router,
    consumer_keys_router,
    datasets_router,
    documents_router,
    health_router,
    ingestion_router,
    knowledge_bases_router,
    retrieval_router,
)

api_v1_router = APIRouter()

api_v1_router.include_router(health_router)
api_v1_router.include_router(auth_router)
api_v1_router.include_router(consumer_keys_router)
api_v1_router.include_router(knowledge_bases_router)
api_v1_router.include_router(datasets_router)
api_v1_router.include_router(documents_router)
api_v1_router.include_router(ingestion_router)
api_v1_router.include_router(retrieval_router)
