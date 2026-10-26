"""Knowledge Base repository for persistence and lookups."""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.dataset import Dataset
from universal_rag.db.models.knowledge_base import KnowledgeBase
from universal_rag.db.repositories.base import BaseRepository


class KnowledgeBaseRepository(BaseRepository[KnowledgeBase]):
    """Data access layer for Knowledge Bases."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(KnowledgeBase, session)

    async def get_by_slug(self, slug: str) -> KnowledgeBase | None:
        """Fetch knowledge base by unique slug."""
        stmt = select(KnowledgeBase).where(KnowledgeBase.slug == slug)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_collection_name(self, collection_name: str) -> KnowledgeBase | None:
        """Fetch knowledge base by its unique Qdrant collection name."""
        stmt = select(KnowledgeBase).where(KnowledgeBase.qdrant_collection_name == collection_name)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_with_dataset_count(self, kb_id: uuid.UUID) -> tuple[KnowledgeBase, int] | None:
        """Fetch a knowledge base along with its active dataset count."""
        stmt = (
            select(KnowledgeBase, func.count(Dataset.id).label("dataset_count"))
            .outerjoin(Dataset, KnowledgeBase.id == Dataset.knowledge_base_id)
            .where(KnowledgeBase.id == kb_id)
            .group_by(KnowledgeBase.id)
        )
        result = await self.session.execute(stmt)
        row = result.first()
        if row is None:
            return None
        kb, count = row
        return kb, int(count)

    async def list_with_dataset_counts(
        self, offset: int = 0, limit: int = 50
    ) -> Sequence[tuple[KnowledgeBase, int]]:
        """Fetch paginated knowledge bases with deterministic ordering and dataset counts."""
        stmt = (
            select(KnowledgeBase, func.count(Dataset.id).label("dataset_count"))
            .outerjoin(Dataset, KnowledgeBase.id == Dataset.knowledge_base_id)
            .group_by(KnowledgeBase.id)
            .order_by(KnowledgeBase.created_at.desc(), KnowledgeBase.id.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        rows = result.all()
        return [(row[0], int(row[1])) for row in rows]

    async def count_all(self) -> int:
        """Return total count of knowledge bases."""
        stmt = select(func.count(KnowledgeBase.id))
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def list_active(self, offset: int = 0, limit: int = 50) -> Sequence[KnowledgeBase]:
        """Fetch paginated active knowledge bases."""
        stmt = (
            select(KnowledgeBase)
            .where(KnowledgeBase.is_active.is_(True))
            .order_by(KnowledgeBase.created_at.desc(), KnowledgeBase.id.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()
