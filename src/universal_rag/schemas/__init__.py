"""Pydantic request and response schemas."""

from universal_rag.schemas.auth import (
    AdminLoginRequest,
    OTPRequest,
    OTPVerifyRequest,
    TokenResponse,
    UserProfile,
)
from universal_rag.schemas.common import APIResponse, PaginatedResponse, PaginationParams
from universal_rag.schemas.dataset import DatasetCreate, DatasetResponse, DatasetUpdate
from universal_rag.schemas.document import DocumentResponse, DocumentUpdate
from universal_rag.schemas.health import HealthResponse, ServiceComponentHealth
from universal_rag.schemas.ingestion import IngestionJobResponse, WebCrawlRequest
from universal_rag.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from universal_rag.schemas.query import RetrievalRequest, RetrievalResponse, RetrievedChunk

__all__ = [
    "AdminLoginRequest",
    "APIResponse",
    "DatasetCreate",
    "DatasetResponse",
    "DatasetUpdate",
    "DocumentResponse",
    "DocumentUpdate",
    "HealthResponse",
    "IngestionJobResponse",
    "KnowledgeBaseCreate",
    "KnowledgeBaseResponse",
    "KnowledgeBaseUpdate",
    "OTPRequest",
    "OTPVerifyRequest",
    "PaginatedResponse",
    "PaginationParams",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrievedChunk",
    "ServiceComponentHealth",
    "TokenResponse",
    "UserProfile",
    "WebCrawlRequest",
]
