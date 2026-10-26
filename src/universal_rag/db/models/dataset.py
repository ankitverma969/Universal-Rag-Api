"""Dataset entity PostgreSQL model."""

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from universal_rag.db.base import IdentifiableBase

if TYPE_CHECKING:
    from universal_rag.db.models.document import Document
    from universal_rag.db.models.knowledge_base import KnowledgeBase


class Dataset(IdentifiableBase):
    """Logical document grouping within a Knowledge Base."""

    __tablename__ = "datasets"

    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    slug: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    knowledge_base: Mapped["KnowledgeBase"] = relationship(
        "KnowledgeBase",
        back_populates="datasets",
    )

    documents: Mapped[list["Document"]] = relationship(
        "Document",
        back_populates="dataset",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (UniqueConstraint("knowledge_base_id", "slug", name="uq_dataset_kb_slug"),)
