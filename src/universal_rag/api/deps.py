"""FastAPI dependency injection providers."""

import secrets
from collections.abc import AsyncGenerator
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from universal_rag.config import Settings, get_settings
from universal_rag.core.errors import DatabaseError, VectorStoreError
from universal_rag.core.security import decode_access_token
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.services.audit import AuditService
from universal_rag.services.dataset import DatasetService
from universal_rag.services.knowledge_base import KnowledgeBaseService
from universal_rag.vectorstore.base import BaseVectorStore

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


# Typed dependency annotations
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
VectorStoreDep = Annotated[BaseVectorStore, Depends(get_vector_store)]


async def require_admin_auth(
    settings: SettingsDep,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    bearer_creds: HTTPAuthorizationCredentials | None = Depends(security_bearer),
) -> dict[str, Any]:
    """Validate administrative credentials via X-Admin-Key header or Bearer JWT token."""
    # 1. Check X-Admin-Key header
    if x_admin_key and secrets.compare_digest(x_admin_key, settings.ADMIN_API_KEY):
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


def get_knowledge_base_repository(session: DBSessionDep) -> KnowledgeBaseRepository:
    """Provide KnowledgeBaseRepository bound to request session."""
    return KnowledgeBaseRepository(session)


def get_dataset_repository(session: DBSessionDep) -> DatasetRepository:
    """Provide DatasetRepository bound to request session."""
    return DatasetRepository(session)


def get_audit_service(session: DBSessionDep) -> AuditService:
    """Provide AuditService instance bound to session."""
    return AuditService(session)


KBRepoDep = Annotated[KnowledgeBaseRepository, Depends(get_knowledge_base_repository)]
DatasetRepoDep = Annotated[DatasetRepository, Depends(get_dataset_repository)]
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


KBServiceDep = Annotated[KnowledgeBaseService, Depends(get_knowledge_base_service)]
DatasetServiceDep = Annotated[DatasetService, Depends(get_dataset_service)]
