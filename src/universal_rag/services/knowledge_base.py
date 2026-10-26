"""Knowledge Base management service coordinating PostgreSQL and Qdrant."""

import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.config import Settings
from universal_rag.core.errors import (
    ConflictError,
    NotFoundError,
    ValidationError,
    VectorStoreError,
)
from universal_rag.db.models.knowledge_base import KnowledgeBase
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from universal_rag.services.audit import AuditService
from universal_rag.services.embeddings.registry import EMBEDDING_REGISTRY
from universal_rag.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)


class KnowledgeBaseService:
    """Service orchestrating Knowledge Base lifecycle across DB and Qdrant."""

    def __init__(
        self,
        session: AsyncSession,
        vector_store: BaseVectorStore,
        settings: Settings,
        audit_service: AuditService | None = None,
    ) -> None:
        self.session = session
        self.vector_store = vector_store
        self.settings = settings
        self.kb_repo = KnowledgeBaseRepository(session)
        self.audit_service = audit_service or AuditService(session)

    def _to_response(self, kb: KnowledgeBase, dataset_count: int = 0) -> KnowledgeBaseResponse:
        """Convert ORM KnowledgeBase to API response DTO."""
        return KnowledgeBaseResponse(
            id=str(kb.id),
            name=kb.name,
            slug=kb.slug,
            description=kb.description,
            embedding_model_id=kb.embedding_model_id,
            embedding_dimension=kb.embedding_dimension,
            qdrant_collection_name=kb.qdrant_collection_name,
            metadata=kb.metadata_payload or {},
            is_active=kb.is_active,
            created_at=kb.created_at,
            updated_at=kb.updated_at,
            dataset_count=dataset_count,
        )

    async def create_knowledge_base(
        self, payload: KnowledgeBaseCreate, actor: str = "admin"
    ) -> KnowledgeBaseResponse:
        """Create a Knowledge Base, provision its Qdrant collection, and persist metadata."""
        # 1. Check for slug conflict
        existing_kb = await self.kb_repo.get_by_slug(payload.slug)
        if existing_kb is not None:
            raise ConflictError(
                f"Knowledge Base with slug '{payload.slug}' already exists.",
                details={"slug": payload.slug},
            )

        # 2. Determine and validate embedding model and dimension
        model_id = payload.embedding_model_id or self.settings.LOCAL_EMBEDDING_MODEL_ID
        spec = EMBEDDING_REGISTRY.get_model_spec(model_id)
        if spec is None:
            supported = ", ".join(EMBEDDING_REGISTRY.list_supported_models())
            raise ValidationError(
                f"Unsupported embedding model '{model_id}'. Supported models are: {supported}",
                details={"provided_model": model_id, "supported_models": supported},
            )
        dimension = spec.dimension

        # 3. Generate server-managed identifiers
        kb_id = uuid.uuid4()
        clean_slug = payload.slug.replace("-", "_").lower()
        collection_name = f"kb_{kb_id.hex[:12]}_{clean_slug[:30]}"

        # 4. Provision Qdrant collection with dimension verification
        await self.vector_store.ensure_collection(
            collection_name=collection_name,
            dimension=dimension,
            distance="Cosine",
        )

        # 5. Persist to PostgreSQL with compensating rollback if persistence fails
        try:
            kb = await self.kb_repo.create(
                id=kb_id,
                name=payload.name,
                slug=payload.slug,
                description=payload.description,
                embedding_model_id=model_id,
                embedding_dimension=dimension,
                qdrant_collection_name=collection_name,
                metadata_payload=payload.metadata,
                is_active=True,
            )
            await self.session.flush()

            await self.audit_service.log_action(
                action="knowledge_base.create",
                resource_type="knowledge_base",
                resource_id=str(kb.id),
                details={
                    "slug": kb.slug,
                    "collection": collection_name,
                    "model": model_id,
                    "dimension": dimension,
                    "actor": actor,
                },
            )
        except Exception as exc:
            logger.error(
                "PostgreSQL persistence failed for KB '%s'. Initiating compensating Qdrant cleanup for '%s'. Error: %s",
                payload.slug,
                collection_name,
                exc,
            )
            try:
                await self.vector_store.delete_collection(collection_name)
            except Exception as cleanup_err:
                logger.error(
                    "Compensating cleanup failed to delete collection '%s': %s",
                    collection_name,
                    cleanup_err,
                )
            raise

        return self._to_response(kb, dataset_count=0)

    async def list_knowledge_bases(
        self, offset: int = 0, limit: int = 50
    ) -> tuple[list[KnowledgeBaseResponse], int]:
        """Fetch paginated knowledge bases with deterministic ordering and total count."""
        total = await self.kb_repo.count_all()
        rows = await self.kb_repo.list_with_dataset_counts(offset=offset, limit=limit)
        items = [self._to_response(kb, count) for kb, count in rows]
        return items, total

    async def get_knowledge_base(self, kb_id: uuid.UUID) -> KnowledgeBaseResponse:
        """Retrieve a single Knowledge Base by its UUID."""
        row = await self.kb_repo.get_with_dataset_count(kb_id)
        if row is None:
            raise NotFoundError("Knowledge Base", kb_id)
        kb, count = row
        return self._to_response(kb, count)

    async def update_knowledge_base(
        self, kb_id: uuid.UUID, payload: KnowledgeBaseUpdate, actor: str = "admin"
    ) -> KnowledgeBaseResponse:
        """Update supported metadata fields for a Knowledge Base."""
        kb = await self.kb_repo.get_by_id(kb_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", kb_id)

        # Slug update check
        if payload.slug is not None and payload.slug != kb.slug:
            existing = await self.kb_repo.get_by_slug(payload.slug)
            if existing is not None and existing.id != kb.id:
                raise ConflictError(
                    f"Knowledge Base with slug '{payload.slug}' already exists.",
                    details={"slug": payload.slug},
                )
            kb.slug = payload.slug

        if payload.name is not None:
            kb.name = payload.name
        if payload.description is not None:
            kb.description = payload.description
        if payload.metadata is not None:
            kb.metadata_payload = payload.metadata
        if payload.is_active is not None:
            kb.is_active = payload.is_active

        await self.session.flush()

        await self.audit_service.log_action(
            action="knowledge_base.update",
            resource_type="knowledge_base",
            resource_id=str(kb.id),
            details={"slug": kb.slug, "is_active": kb.is_active, "actor": actor},
        )

        # Refresh dataset count
        row = await self.kb_repo.get_with_dataset_count(kb_id)
        count = row[1] if row else 0
        return self._to_response(kb, count)

    async def delete_knowledge_base(
        self, kb_id: uuid.UUID, force: bool = False, actor: str = "admin"
    ) -> None:
        """Safely delete a Knowledge Base and drop its Qdrant collection."""
        row = await self.kb_repo.get_with_dataset_count(kb_id)
        if row is None:
            raise NotFoundError("Knowledge Base", kb_id)
        kb, dataset_count = row

        # Safe deletion policy: check dependent datasets
        if dataset_count > 0 and not force:
            raise ConflictError(
                f"Cannot delete Knowledge Base '{kb.name}' because it contains {dataset_count} dataset(s). "
                "Delete all datasets first or specify 'force=true' to confirm cascade deletion.",
                details={"dataset_count": dataset_count, "knowledge_base_id": str(kb_id)},
            )

        # Delete Qdrant collection first to ensure vector cleanup
        try:
            await self.vector_store.delete_collection(kb.qdrant_collection_name)
        except Exception as exc:
            logger.error(
                "Qdrant collection deletion failed for '%s': %s. Aborting DB deletion.",
                kb.qdrant_collection_name,
                exc,
            )
            raise VectorStoreError(
                f"Failed to delete Qdrant collection '{kb.qdrant_collection_name}'. "
                "Knowledge Base deletion aborted to prevent metadata/vector inconsistency."
            ) from exc

        # Once Qdrant collection is safely dropped, delete from PostgreSQL
        await self.kb_repo.delete_by_id(kb_id)
        await self.session.flush()

        await self.audit_service.log_action(
            action="knowledge_base.delete",
            resource_type="knowledge_base",
            resource_id=str(kb_id),
            details={
                "slug": kb.slug,
                "collection": kb.qdrant_collection_name,
                "force": force,
                "actor": actor,
            },
        )
