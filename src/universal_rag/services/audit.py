"""Audit trail logging service."""

import logging
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.db.models.audit import AuditLog

logger = logging.getLogger(__name__)


class AuditService:
    """Service for recording administrative events into PostgreSQL audit_logs table."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def log_action(
        self,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        user_id: uuid.UUID | None = None,
        ip_address: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Create and persist an audit record."""
        try:
            audit = AuditLog(
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                user_id=user_id,
                ip_address=ip_address,
                details=details or {},
            )
            self.session.add(audit)
            await self.session.flush()
        except Exception as exc:
            # Audit logging should never crash the main operation, but warn
            logger.warning(
                "Failed to persist audit log for %s on %s: %s", action, resource_type, exc
            )
