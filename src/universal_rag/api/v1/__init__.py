"""API v1 routers."""

from universal_rag.api.v1.auth import router as auth_router
from universal_rag.api.v1.datasets import router as datasets_router
from universal_rag.api.v1.documents import router as documents_router
from universal_rag.api.v1.health import router as health_router
from universal_rag.api.v1.ingestion import router as ingestion_router
from universal_rag.api.v1.knowledge_bases import router as knowledge_bases_router
from universal_rag.api.v1.query import router as retrieval_router

__all__ = [
    "auth_router",
    "datasets_router",
    "documents_router",
    "health_router",
    "ingestion_router",
    "knowledge_bases_router",
    "retrieval_router",
]
