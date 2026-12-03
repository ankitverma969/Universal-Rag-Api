"""Document repository for file metadata and processing state."""

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.document import Document
from universal_rag.db.repositories.base import BaseRepository


class DocumentRepository(BaseRepository[Document]):
    """Data access layer for document records."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(Document, session)

    async def get_by_id_and_dataset(
        self, document_id: uuid.UUID, dataset_id: uuid.UUID
    ) -> Document | None:
        """Fetch a document ensuring it belongs to the specified dataset."""
        stmt = select(Document).where(
            Document.id == document_id,
            Document.dataset_id == dataset_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_dataset_and_filename(
        self, dataset_id: uuid.UUID, filename: str
    ) -> Document | None:
        """Fetch existing document with the same filename in a dataset."""
        stmt = select(Document).where(
            Document.dataset_id == dataset_id,
            Document.filename == filename,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_dataset(
        self, dataset_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> Sequence[Document]:
        """Fetch paginated documents belonging to a dataset with deterministic ordering."""
        stmt = (
            select(Document)
            .where(Document.dataset_id == dataset_id)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def count_by_dataset(self, dataset_id: uuid.UUID) -> int:
        """Return total count of documents in a dataset."""
        stmt = select(func.count(Document.id)).where(Document.dataset_id == dataset_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def update_status(
        self,
        document_id: uuid.UUID,
        status: str,
        chunk_count: int | None = None,
        error_message: str | None = None,
        metadata_payload: dict[str, Any] | None = None,
    ) -> Document | None:
        """Update processing status, chunk statistics, and metadata safely."""
        values: dict[str, Any] = {"status": status}
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if error_message is not None:
            values["error_message"] = error_message
        if metadata_payload is not None:
            values["metadata_payload"] = metadata_payload

        stmt = (
            update(Document).where(Document.id == document_id).values(**values).returning(Document)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def activate_version(
        self,
        document_id: uuid.UUID,
        version: int,
        file_path: str,
        chunk_count: int,
        file_size_bytes: int | None = None,
        content_type: str | None = None,
        metadata_payload: dict[str, Any] | None = None,
    ) -> Document | None:
        """Atomically promote newly indexed target version to active version."""
        from universal_rag.db.models.document import DocumentStatus

        values: dict[str, Any] = {
            "version": version,
            "file_path": file_path,
            "chunk_count": chunk_count,
            "status": DocumentStatus.INDEXED,
            "error_message": None,
        }
        if file_size_bytes is not None:
            values["file_size_bytes"] = file_size_bytes
        if content_type is not None:
            values["content_type"] = content_type
        if metadata_payload is not None:
            values["metadata_payload"] = metadata_payload

        stmt = (
            update(Document)
            .where(
                Document.id == document_id,
                or_(
                    Document.version < version,
                    Document.version.is_(None),
                    (Document.version == version) & (Document.status != DocumentStatus.INDEXED),
                ),
            )
            .values(**values)
            .returning(Document)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def find_documents_with_pending_cleanup(self, limit: int = 20) -> Sequence[Document]:
        """Fetch documents having recorded pending cleanups that require reconciliation."""
        stmt = (
            select(Document)
            .where(Document.metadata_payload.is_not(None))
            .order_by(Document.updated_at.desc())
            .limit(limit * 3)
        )
        result = await self.session.execute(stmt)
        docs = result.scalars().all()
        matching = [
            d
            for d in docs
            if isinstance(d.metadata_payload, dict)
            and bool(d.metadata_payload.get("pending_cleanup"))
        ]
        return matching[:limit]
