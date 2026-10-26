"""Generic repository pattern base class for database operations."""

import uuid
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.base import IdentifiableBase

ModelT = TypeVar("ModelT", bound=IdentifiableBase)


class BaseRepository(Generic[ModelT]):
    """Generic CRUD operations isolating database access from HTTP route handlers."""

    def __init__(self, model_class: type[ModelT], session: AsyncSession) -> None:
        self.model_class = model_class
        self.session = session

    async def get_by_id(self, entity_id: uuid.UUID) -> ModelT | None:
        """Fetch a single record by its UUID."""
        stmt = select(self.model_class).where(self.model_class.id == entity_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self, offset: int = 0, limit: int = 50) -> Sequence[ModelT]:
        """Fetch paginated records."""
        stmt = select(self.model_class).offset(offset).limit(limit)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def create(self, **kwargs: Any) -> ModelT:
        """Instantiate and persist a new model entity."""
        instance = self.model_class(**kwargs)
        self.session.add(instance)
        await self.session.flush()
        return instance

    async def delete_by_id(self, entity_id: uuid.UUID) -> bool:
        """Delete record by ID. Returns True if deleted, False otherwise."""
        stmt = (
            delete(self.model_class)
            .where(self.model_class.id == entity_id)
            .returning(self.model_class.id)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none() is not None
