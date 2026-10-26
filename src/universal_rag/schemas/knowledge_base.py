"""Knowledge Base DTO schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeBaseCreate(BaseModel):
    """Schema for creating an independently addressable Knowledge Base."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=100)
    slug: str = Field(min_length=2, max_length=100, pattern=r"^[a-z0-9_-]+$")
    description: str | None = None
    embedding_model_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseUpdate(BaseModel):
    """Schema for updating an existing Knowledge Base."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=2, max_length=100)
    slug: str | None = Field(default=None, min_length=2, max_length=100, pattern=r"^[a-z0-9_-]+$")
    description: str | None = None
    metadata: dict[str, Any] | None = None
    is_active: bool | None = None


class KnowledgeBaseResponse(BaseModel):
    """Schema for Knowledge Base response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    slug: str
    description: str | None
    embedding_model_id: str
    embedding_dimension: int
    qdrant_collection_name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    is_active: bool
    created_at: datetime
    updated_at: datetime
    dataset_count: int = 0
