import hashlib
import logging
import secrets
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from universal_rag.config import Settings, get_settings
from universal_rag.core.errors import DatabaseError, VectorStoreError
from universal_rag.core.security import decode_access_token
from universal_rag.db.repositories.api_key_repo import ConsumerApiKeyRepository
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.document_repo import DocumentRepository
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.services.api_key import ConsumerApiKeyService
from universal_rag.services.audit import AuditService
from universal_rag.services.dataset import DatasetService
from universal_rag.services.document import DocumentService
from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.knowledge_base import KnowledgeBaseService
from universal_rag.services.retrieval.service import RetrievalService
from universal_rag.services.storage.base import BaseDocumentStorage
from universal_rag.services.storage.local import LocalStorage
from universal_rag.services.worker import IngestionWorker
from universal_rag.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)

security_bearer = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Provide application settings, preferring app.state.settings if configured."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    if app_settings is not None:
        return app_settings
    return get_settings()


async def get_db_session(
    request: Request,
) -> AsyncGenerator[AsyncSession, None]:
    """Provide scoped database session from application state sessionmaker."""
    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise DatabaseError("Database connection is currently unavailable.")

    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_vector_store(request: Request) -> BaseVectorStore:
    """Provide configured vector store from application state."""
    vector_store: BaseVectorStore | None = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        raise VectorStoreError("Vector store client is currently unavailable.")
    return vector_store


def get_document_storage(
    request: Request, settings: Annotated[Settings, Depends(get_app_settings)]
) -> BaseDocumentStorage:
    """Provide configured document storage from application state or local filesystem."""
    storage: BaseDocumentStorage | None = getattr(request.app.state, "document_storage", None)
    if storage is not None:
        return storage
    return LocalStorage(settings.STORAGE_LOCAL_DIR)


def get_embedding_service(
    request: Request, settings: Annotated[Settings, Depends(get_app_settings)]
) -> BaseLocalEmbeddingProvider:
    """Provide local embedding inference service."""
    service: BaseLocalEmbeddingProvider | None = getattr(
        request.app.state, "embedding_service", None
    )
    if service is not None:
        return service
    return LocalEmbeddingService(
        model_id=settings.LOCAL_EMBEDDING_MODEL_ID,
        dimension=settings.LOCAL_EMBEDDING_DIMENSION,
        device=settings.LOCAL_EMBEDDING_DEVICE,
        batch_size=settings.LOCAL_EMBEDDING_BATCH_SIZE,
        normalize=settings.LOCAL_EMBEDDING_NORMALIZE,
        query_prefix=settings.LOCAL_EMBEDDING_QUERY_PREFIX,
        mock_mode=settings.is_testing,
        offline=settings.LOCAL_EMBEDDING_OFFLINE,
    )


# Typed dependency annotations
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
VectorStoreDep = Annotated[BaseVectorStore, Depends(get_vector_store)]
StorageDep = Annotated[BaseDocumentStorage, Depends(get_document_storage)]
EmbeddingServiceDep = Annotated[BaseLocalEmbeddingProvider, Depends(get_embedding_service)]


async def require_admin_auth(
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    bearer_creds: Annotated[HTTPAuthorizationCredentials | None, Depends(security_bearer)] = None,
) -> dict[str, Any]:
    """Validate administrative credentials via X-Admin-Key / X-API-Key header or Bearer JWT token."""
    # 1. Check administrative API key headers
    key = x_admin_key or x_api_key
    if key and secrets.compare_digest(key, settings.ADMIN_API_KEY):
        return {"sub": "admin", "role": "admin", "auth_method": "admin_api_key"}

    # 2. Check Bearer JWT token if provided
    if bearer_creds and bearer_creds.credentials:
        try:
            payload = decode_access_token(bearer_creds.credentials, settings.SECRET_KEY)
            if payload.get("role") == "admin" or payload.get("sub") == "admin":
                return {**payload, "auth_method": "jwt_bearer"}
        except Exception:
            pass

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Administrative authorization required. Provide a valid 'X-Admin-Key' header or admin Bearer token.",
        headers={"WWW-Authenticate": "Bearer"},
    )


AdminAuthDep = Annotated[dict[str, Any], Depends(require_admin_auth)]


async def require_retrieval_auth(
    settings: SettingsDep,
    request: Request,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    bearer_creds: Annotated[HTTPAuthorizationCredentials | None, Depends(security_bearer)] = None,
) -> dict[str, Any]:
    """Validate credentials for retrieval endpoints.

    Accepts:
    1. Administrative credentials (X-Admin-Key, X-API-Key matching admin key, or admin JWT).
    2. Read-only scoped consumer API keys (X-API-Key).
    """
    # 1. Check administrative API key headers
    key = x_admin_key or x_api_key
    if key and secrets.compare_digest(key, settings.ADMIN_API_KEY):
        return {"sub": "admin", "role": "admin", "auth_method": "admin_api_key"}

    # 2. Check Bearer JWT token if provided
    if bearer_creds and bearer_creds.credentials:
        try:
            payload = decode_access_token(bearer_creds.credentials, settings.SECRET_KEY)
            if payload.get("role") == "admin" or payload.get("sub") == "admin":
                return {**payload, "auth_method": "jwt_bearer"}
        except Exception:
            pass

    # 3. Check Scoped Consumer API key
    if x_api_key:
        session_factory = getattr(request.app.state, "session_factory", None)
        if session_factory is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service is temporarily unavailable.",
            )

        hashed = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
        async with session_factory() as session:
            key_repo = ConsumerApiKeyRepository(session)
            api_key_record = await key_repo.get_by_hashed_key(hashed)
            if api_key_record and secrets.compare_digest(hashed, api_key_record.hashed_key):
                if not api_key_record.is_active:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Consumer API key has been revoked.",
                    )
                if api_key_record.expires_at:
                    exp = api_key_record.expires_at
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=UTC)
                    if datetime.now(UTC) > exp:
                        raise HTTPException(
                            status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Consumer API key has expired.",
                        )

                # Update last used timestamp safely
                try:
                    await key_repo.record_usage(api_key_record.id)
                    await session.commit()
                except Exception as usage_err:
                    logger.warning(
                        "Failed recording API key usage for %s: %s",
                        api_key_record.id,
                        usage_err,
                    )
                    await session.rollback()

                return {
                    "sub": f"consumer:{api_key_record.id}",
                    "role": "consumer",
                    "key_id": str(api_key_record.id),
                    "authorized_kb_ids": [
                        str(kb_id) for kb_id in api_key_record.knowledge_base_ids
                    ],
                    "auth_method": "consumer_api_key",
                }

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or unauthorized API key.",
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide a valid 'X-API-Key' or 'X-Admin-Key'.",
    )


RetrievalAuthDep = Annotated[dict[str, Any], Depends(require_retrieval_auth)]


def get_consumer_api_key_service(session: DBSessionDep) -> ConsumerApiKeyService:
    """Provide ConsumerApiKeyService bound to request database session."""
    return ConsumerApiKeyService(session)


ConsumerApiKeyServiceDep = Annotated[ConsumerApiKeyService, Depends(get_consumer_api_key_service)]


def get_knowledge_base_repository(session: DBSessionDep) -> KnowledgeBaseRepository:
    """Provide KnowledgeBaseRepository bound to request session."""
    return KnowledgeBaseRepository(session)


def get_dataset_repository(session: DBSessionDep) -> DatasetRepository:
    """Provide DatasetRepository bound to request session."""
    return DatasetRepository(session)


def get_document_repository(session: DBSessionDep) -> DocumentRepository:
    """Provide DocumentRepository bound to request session."""
    return DocumentRepository(session)


def get_ingestion_job_repository(session: DBSessionDep) -> IngestionJobRepository:
    """Provide IngestionJobRepository bound to request session."""
    return IngestionJobRepository(session)


def get_audit_service(session: DBSessionDep) -> AuditService:
    """Provide AuditService instance bound to session."""
    return AuditService(session)


KBRepoDep = Annotated[KnowledgeBaseRepository, Depends(get_knowledge_base_repository)]
DatasetRepoDep = Annotated[DatasetRepository, Depends(get_dataset_repository)]
DocRepoDep = Annotated[DocumentRepository, Depends(get_document_repository)]
JobRepoDep = Annotated[IngestionJobRepository, Depends(get_ingestion_job_repository)]
AuditServiceDep = Annotated[AuditService, Depends(get_audit_service)]


def get_knowledge_base_service(
    session: DBSessionDep,
    vector_store: VectorStoreDep,
    settings: SettingsDep,
    audit_service: AuditServiceDep,
) -> KnowledgeBaseService:
    """Provide configured KnowledgeBaseService."""
    return KnowledgeBaseService(
        session=session,
        vector_store=vector_store,
        settings=settings,
        audit_service=audit_service,
    )


def get_dataset_service(
    session: DBSessionDep,
    vector_store: VectorStoreDep,
    settings: SettingsDep,
    audit_service: AuditServiceDep,
) -> DatasetService:
    """Provide configured DatasetService."""
    return DatasetService(
        session=session,
        vector_store=vector_store,
        settings=settings,
        audit_service=audit_service,
    )


def get_document_service(
    session: DBSessionDep,
    storage: StorageDep,
    vector_store: VectorStoreDep,
    settings: SettingsDep,
    audit_service: AuditServiceDep,
) -> DocumentService:
    """Provide configured DocumentService."""
    return DocumentService(
        session=session,
        storage=storage,
        vector_store=vector_store,
        settings=settings,
        audit_service=audit_service,
    )


def get_ingestion_worker(
    request: Request,
    storage: StorageDep,
    vector_store: VectorStoreDep,
    embedding_service: EmbeddingServiceDep,
    settings: SettingsDep,
) -> IngestionWorker:
    """Provide IngestionWorker bound to application state sessionmaker."""
    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise DatabaseError("Database connection is currently unavailable.")
    return IngestionWorker(
        session_factory=session_factory,
        storage=storage,
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
    )


def get_retrieval_service(
    request: Request,
    session: DBSessionDep,
    vector_store: VectorStoreDep,
    embedding_service: EmbeddingServiceDep,
    settings: SettingsDep,
) -> RetrievalService:
    """Provide configured RetrievalService bound to the scoped DB session and singleton reranker."""
    reranker = getattr(request.app.state, "reranker", None)
    return RetrievalService(
        session=session,
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
        reranker=reranker,
    )


KBServiceDep = Annotated[KnowledgeBaseService, Depends(get_knowledge_base_service)]
DatasetServiceDep = Annotated[DatasetService, Depends(get_dataset_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
WorkerDep = Annotated[IngestionWorker, Depends(get_ingestion_worker)]
RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]
