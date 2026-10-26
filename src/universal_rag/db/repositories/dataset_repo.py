"""Dataset repository for knowledge base entity persistence."""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.dataset import Dataset
from universal_rag.db.models.document import Document
from universal_rag.db.repositories.base import BaseRepository


class DatasetRepository(BaseRepository[Dataset]):
    """Data access layer for datasets."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(Dataset, session)

    async def get_by_slug(self, knowledge_base_id: uuid.UUID, slug: str) -> Dataset | None:
        """Fetch dataset by unique slug within a knowledge base."""
        stmt = select(Dataset).where(
            Dataset.knowledge_base_id == knowledge_base_id,
            Dataset.slug == slug,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_with_document_count(
        self, knowledge_base_id: uuid.UUID, dataset_id: uuid.UUID
    ) -> tuple[Dataset, int] | None:
        """Fetch a single dataset within a knowledge base along with its document count."""
        stmt = (
            select(Dataset, func.count(Document.id).label("document_count"))
            .outerjoin(Document, Dataset.id == Document.dataset_id)
            .where(Dataset.id == dataset_id, Dataset.knowledge_base_id == knowledge_base_id)
            .group_by(Dataset.id)
        )
        result = await self.session.execute(stmt)
        row = result.first()
        if row is None:
            return None
        dataset, count = row
        return dataset, int(count)

    async def list_by_knowledge_base(
        self, knowledge_base_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> Sequence[Dataset]:
        """Fetch paginated datasets belonging to a specific knowledge base."""
        stmt = (
            select(Dataset)
            .where(Dataset.knowledge_base_id == knowledge_base_id)
            .order_by(Dataset.created_at.desc(), Dataset.id.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def list_by_knowledge_base_with_doc_counts(
        self, knowledge_base_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> Sequence[tuple[Dataset, int]]:
        """Fetch paginated datasets with document counts and deterministic ordering."""
        stmt = (
            select(Dataset, func.count(Document.id).label("document_count"))
            .outerjoin(Document, Dataset.id == Document.dataset_id)
            .where(Dataset.knowledge_base_id == knowledge_base_id)
            .group_by(Dataset.id)
            .order_by(Dataset.created_at.desc(), Dataset.id.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        rows = result.all()
        return [(row[0], int(row[1])) for row in rows]

    async def count_by_knowledge_base(self, knowledge_base_id: uuid.UUID) -> int:
        """Return count of datasets within a knowledge base."""
        stmt = select(func.count(Dataset.id)).where(Dataset.knowledge_base_id == knowledge_base_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def get_document_count(self, dataset_id: uuid.UUID) -> int:
        """Return the count of documents associated with a dataset."""
        stmt = select(func.count(Document.id)).where(Document.dataset_id == dataset_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0
