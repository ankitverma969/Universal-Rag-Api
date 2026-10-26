"""Document repository for file metadata and processing state."""

import uuid
from collections.abc import Sequence

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.document import Document
from universal_rag.db.repositories.base import BaseRepository


class DocumentRepository(BaseRepository[Document]):
    """Data access layer for document records."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(Document, session)

    async def list_by_dataset(
        self, dataset_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> Sequence[Document]:
        """Fetch paginated documents belonging to a specific dataset."""
        stmt = select(Document).where(Document.dataset_id == dataset_id).offset(offset).limit(limit)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def update_status(
        self,
        document_id: uuid.UUID,
        status: str,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> Document | None:
        """Update processing status and chunk statistics safely."""
        values: dict[str, object] = {"status": status}
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if error_message is not None:
            values["error_message"] = error_message

        stmt = (
            update(Document).where(Document.id == document_id).values(**values).returning(Document)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()
