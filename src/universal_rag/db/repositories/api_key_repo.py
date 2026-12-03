"""Consumer API Key repository for scoped read-only retrieval authentication."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.api_key import ConsumerApiKey
from universal_rag.db.repositories.base import BaseRepository


class ConsumerApiKeyRepository(BaseRepository[ConsumerApiKey]):
    """Data access layer for consumer API keys."""

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(ConsumerApiKey, session)

    async def get_by_hashed_key(self, hashed_key: str) -> ConsumerApiKey | None:
        """Find consumer API key record by SHA-256 hash."""
        stmt = select(ConsumerApiKey).where(ConsumerApiKey.hashed_key == hashed_key)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_keys(self, offset: int = 0, limit: int = 50) -> Sequence[ConsumerApiKey]:
        """List consumer API keys with pagination ordered by creation time."""
        stmt = (
            select(ConsumerApiKey)
            .order_by(ConsumerApiKey.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def revoke_key(self, key_id: uuid.UUID) -> bool:
        """Mark consumer API key as inactive/revoked."""
        stmt = (
            update(ConsumerApiKey)
            .where(ConsumerApiKey.id == key_id)
            .values(is_active=False)
            .returning(ConsumerApiKey.id)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def record_usage(self, key_id: uuid.UUID) -> None:
        """Update last_used_at timestamp on successful authenticated retrieval."""
        now = datetime.now(UTC)
        stmt = update(ConsumerApiKey).where(ConsumerApiKey.id == key_id).values(last_used_at=now)
        await self.session.execute(stmt)
