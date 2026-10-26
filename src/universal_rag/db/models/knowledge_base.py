"""Knowledge Base entity PostgreSQL model."""

from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, Boolean, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from universal_rag.db.base import IdentifiableBase

if TYPE_CHECKING:
    from universal_rag.db.models.dataset import Dataset


class KnowledgeBase(IdentifiableBase):
    """Independently addressable collection of knowledge mapped to a Qdrant collection."""

    __tablename__ = "knowledge_bases"

    name: Mapped[str] = mapped_column(String(100), nullable=False)
    slug: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Local embedding configuration bound to this knowledge base
    embedding_model_id: Mapped[str] = mapped_column(
        String(100), default="Qwen/Qwen3-Embedding-0.6B", nullable=False
    )
    embedding_dimension: Mapped[int] = mapped_column(Integer, default=1024, nullable=False)
    qdrant_collection_name: Mapped[str] = mapped_column(
        String(100), unique=True, index=True, nullable=False
    )

    metadata_payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    datasets: Mapped[list["Dataset"]] = relationship(
        "Dataset",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
