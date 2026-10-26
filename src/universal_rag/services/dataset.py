"""Dataset management service scoped to Knowledge Bases."""

import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, VectorStoreError
from universal_rag.db.models.dataset import Dataset
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.schemas.dataset import DatasetCreate, DatasetResponse, DatasetUpdate
from universal_rag.services.audit import AuditService
from universal_rag.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)


class DatasetService:
    """Service orchestrating Dataset lifecycle scoped to a parent Knowledge Base."""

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
        self.dataset_repo = DatasetRepository(session)
        self.audit_service = audit_service or AuditService(session)

    def _to_response(self, dataset: Dataset, document_count: int = 0) -> DatasetResponse:
        """Convert ORM Dataset to API response DTO."""
        return DatasetResponse(
            id=str(dataset.id),
            knowledge_base_id=str(dataset.knowledge_base_id),
            name=dataset.name,
            slug=dataset.slug,
            description=dataset.description,
            metadata=dataset.metadata_payload or {},
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
            document_count=document_count,
        )

    async def create_dataset(
        self,
        knowledge_base_id: uuid.UUID,
        payload: DatasetCreate,
        actor: str = "admin",
    ) -> DatasetResponse:
        """Create a new logical dataset inside a validated parent Knowledge Base."""
        # 1. Verify parent Knowledge Base exists
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        # 2. Enforce slug uniqueness within the parent Knowledge Base
        existing = await self.dataset_repo.get_by_slug(knowledge_base_id, payload.slug)
        if existing is not None:
            raise ConflictError(
                f"Dataset with slug '{payload.slug}' already exists in Knowledge Base '{kb.name}'.",
                details={"slug": payload.slug, "knowledge_base_id": str(knowledge_base_id)},
            )

        # 3. Persist dataset record
        dataset_id = uuid.uuid4()
        dataset = await self.dataset_repo.create(
            id=dataset_id,
            knowledge_base_id=knowledge_base_id,
            name=payload.name,
            slug=payload.slug,
            description=payload.description,
            metadata_payload=payload.metadata,
        )
        await self.session.flush()

        await self.audit_service.log_action(
            action="dataset.create",
            resource_type="dataset",
            resource_id=str(dataset.id),
            details={
                "slug": dataset.slug,
                "knowledge_base_id": str(knowledge_base_id),
                "name": dataset.name,
                "actor": actor,
            },
        )

        return self._to_response(dataset, document_count=0)

    async def list_datasets(
        self,
        knowledge_base_id: uuid.UUID,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[DatasetResponse], int]:
        """Fetch paginated datasets scoped to a parent Knowledge Base with document counts."""
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        total = await self.dataset_repo.count_by_knowledge_base(knowledge_base_id)
        rows = await self.dataset_repo.list_by_knowledge_base_with_doc_counts(
            knowledge_base_id=knowledge_base_id, offset=offset, limit=limit
        )
        items = [self._to_response(dataset, count) for dataset, count in rows]
        return items, total

    async def get_dataset(
        self, knowledge_base_id: uuid.UUID, dataset_id: uuid.UUID
    ) -> DatasetResponse:
        """Fetch a single dataset, ensuring it belongs to the specified Knowledge Base."""
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        row = await self.dataset_repo.get_with_document_count(knowledge_base_id, dataset_id)
        if row is None:
            raise NotFoundError("Dataset", dataset_id)

        dataset, doc_count = row
        return self._to_response(dataset, doc_count)

    async def update_dataset(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        payload: DatasetUpdate,
        actor: str = "admin",
    ) -> DatasetResponse:
        """Update dataset metadata while enforcing parent-child ownership."""
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        # Enforce slug uniqueness within the parent KB if updated
        if payload.slug is not None and payload.slug != dataset.slug:
            existing = await self.dataset_repo.get_by_slug(knowledge_base_id, payload.slug)
            if existing is not None and existing.id != dataset.id:
                raise ConflictError(
                    f"Dataset with slug '{payload.slug}' already exists in Knowledge Base '{kb.name}'.",
                    details={"slug": payload.slug, "knowledge_base_id": str(knowledge_base_id)},
                )
            dataset.slug = payload.slug

        if payload.name is not None:
            dataset.name = payload.name
        if payload.description is not None:
            dataset.description = payload.description
        if payload.metadata is not None:
            dataset.metadata_payload = payload.metadata

        await self.session.flush()

        await self.audit_service.log_action(
            action="dataset.update",
            resource_type="dataset",
            resource_id=str(dataset.id),
            details={"slug": dataset.slug, "actor": actor},
        )

        doc_count = await self.dataset_repo.get_document_count(dataset_id)
        return self._to_response(dataset, doc_count)

    async def delete_dataset(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        force: bool = False,
        actor: str = "admin",
    ) -> None:
        """Safely delete a dataset and purge all its indexed vectors from Qdrant."""
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        row = await self.dataset_repo.get_with_document_count(knowledge_base_id, dataset_id)
        if row is None:
            raise NotFoundError("Dataset", dataset_id)

        dataset, doc_count = row

        # Safe deletion policy: check dependent documents
        if doc_count > 0 and not force:
            raise ConflictError(
                f"Cannot delete Dataset '{dataset.name}' because it contains {doc_count} document(s). "
                "Delete all documents first or specify 'force=true' to confirm cascade deletion.",
                details={"document_count": doc_count, "dataset_id": str(dataset_id)},
            )

        # Purge vector store points for this dataset from Qdrant
        try:
            await self.vector_store.delete_by_dataset_id(
                collection_name=kb.qdrant_collection_name,
                dataset_id=str(dataset_id),
            )
        except Exception as exc:
            logger.error(
                "Qdrant point purge failed for dataset '%s' in collection '%s': %s",
                dataset_id,
                kb.qdrant_collection_name,
                exc,
            )
            raise VectorStoreError(
                f"Failed to purge Qdrant vectors for dataset '{dataset_id}'. "
                "Dataset deletion aborted to prevent orphaned vectors."
            ) from exc

        # Once Qdrant points are purged, delete PostgreSQL record
        await self.dataset_repo.delete_by_id(dataset_id)
        await self.session.flush()

        await self.audit_service.log_action(
            action="dataset.delete",
            resource_type="dataset",
            resource_id=str(dataset_id),
            details={
                "slug": dataset.slug,
                "knowledge_base_id": str(knowledge_base_id),
                "force": force,
                "actor": actor,
            },
        )
