"""Schemas for consumer API key creation, listing, and one-time secret disclosure."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ConsumerApiKeyCreate(BaseModel):
    """Payload for creating a scoped consumer retrieval API key."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Descriptive identifier for the consuming application.",
    )
    knowledge_base_ids: list[uuid.UUID] = Field(
        ...,
        min_length=1,
        description="Explicit list of authorized Knowledge Base IDs for this key.",
    )
    expires_at: datetime | None = Field(
        default=None,
        description="Optional ISO expiration timestamp. If null, key does not expire automatically.",
    )


class ConsumerApiKeyResponse(BaseModel):
    """Metadata response for consumer API key without plaintext secret or full hash."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    key_prefix: str
    knowledge_base_ids: list[str]
    is_active: bool
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    created_at: datetime


class ConsumerApiKeyCreatedResponse(BaseModel):
    """Response returned only once upon creation, disclosing the raw plaintext secret."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    key_prefix: str
    raw_key: str = Field(..., description="Secret API key credential. Disclosed only once.")
    knowledge_base_ids: list[str]
    is_active: bool
    expires_at: datetime | None = None
    created_at: datetime
    message: str = "Consumer API key created. Copy the raw_key now; it cannot be retrieved later."
