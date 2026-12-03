"""Service orchestrating consumer API key generation, scoping, and lifecycle."""

import hashlib
import logging
import secrets
import uuid
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.core.errors import ConflictError, NotFoundError
from universal_rag.db.repositories.api_key_repo import ConsumerApiKeyRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.schemas.api_key import (
    ConsumerApiKeyCreate,
    ConsumerApiKeyCreatedResponse,
    ConsumerApiKeyResponse,
)

logger = logging.getLogger(__name__)


class ConsumerApiKeyService:
    """Service managing scoped consumer API keys for read-only retrieval."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.key_repo = ConsumerApiKeyRepository(session)
        self.kb_repo = KnowledgeBaseRepository(session)

    async def create_key(self, payload: ConsumerApiKeyCreate) -> ConsumerApiKeyCreatedResponse:
        """Create a new high-entropy consumer API key scoped to specified Knowledge Bases."""
        # 1. Validate that all specified Knowledge Bases exist and are active
        authorized_kb_strs: list[str] = []
        for kb_id in payload.knowledge_base_ids:
            kb = await self.kb_repo.get_by_id(kb_id)
            if kb is None:
                raise NotFoundError("Knowledge Base", kb_id)
            if not kb.is_active:
                raise ConflictError(
                    f"Knowledge Base '{kb.name}' ({kb_id}) is inactive. Cannot scope keys to inactive knowledge bases.",
                    details={"knowledge_base_id": str(kb_id)},
                )
            authorized_kb_strs.append(str(kb.id))

        # 2. Generate high-entropy secret API key
        entropy_token = secrets.token_urlsafe(32)
        raw_key = f"rag_{entropy_token}"
        key_prefix = raw_key[:12]
        hashed_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

        # 3. Persist record with hashed secret
        key_record = await self.key_repo.create(
            id=uuid.uuid4(),
            name=payload.name,
            key_prefix=key_prefix,
            hashed_key=hashed_key,
            knowledge_base_ids=authorized_kb_strs,
            is_active=True,
            expires_at=payload.expires_at,
        )
        await self.session.commit()

        logger.info(
            "Created consumer API key %s ('%s', prefix='%s') authorized for %d knowledge base(s)",
            key_record.id,
            key_record.name,
            key_prefix,
            len(authorized_kb_strs),
        )

        return ConsumerApiKeyCreatedResponse(
            id=str(key_record.id),
            name=key_record.name,
            key_prefix=key_record.key_prefix,
            raw_key=raw_key,
            knowledge_base_ids=key_record.knowledge_base_ids,
            is_active=key_record.is_active,
            expires_at=key_record.expires_at,
            created_at=key_record.created_at or datetime.now(UTC),
        )

    async def list_keys(self, offset: int = 0, limit: int = 50) -> list[ConsumerApiKeyResponse]:
        """List consumer API key metadata (never exposing plaintext or full hash)."""
        keys = await self.key_repo.list_keys(offset=offset, limit=limit)
        return [
            ConsumerApiKeyResponse(
                id=str(k.id),
                name=k.name,
                key_prefix=k.key_prefix,
                knowledge_base_ids=k.knowledge_base_ids,
                is_active=k.is_active,
                expires_at=k.expires_at,
                last_used_at=k.last_used_at,
                created_at=k.created_at,
            )
            for k in keys
        ]

    async def revoke_key(self, key_id: uuid.UUID) -> bool:
        """Revoke a consumer API key immediately."""
        key = await self.key_repo.get_by_id(key_id)
        if key is None:
            raise NotFoundError("Consumer API Key", key_id)

        revoked = await self.key_repo.revoke_key(key_id)
        await self.session.commit()
        logger.info("Revoked consumer API key %s", key_id)
        return revoked
