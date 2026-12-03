"""Async PostgreSQL session management and engine lifecycle."""

import asyncio
import logging
import re
import time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from universal_rag.config import Settings

logger = logging.getLogger(__name__)


def create_engine(settings: Settings) -> AsyncEngine:
    """Create a configured SQLAlchemy async engine for PostgreSQL."""
    return create_async_engine(
        settings.DATABASE_URL,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        echo=settings.DB_ECHO,
        pool_pre_ping=settings.DB_POOL_PRE_PING,
        pool_recycle=settings.DB_POOL_RECYCLE_SECONDS,
        future=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the provided engine."""
    return async_sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=AsyncSession,
    )


def sanitize_db_error(error_str: str) -> str:
    """Strip passwords and credential tokens from error messages."""
    return re.sub(r"://([^:]+):([^@]+)@", r"://\1:********@", error_str)


async def check_database_health(
    engine: AsyncEngine, timeout: float = 3.0
) -> tuple[bool, float, str | None]:
    """Verify connectivity to PostgreSQL with bounded timeout.

    Returns:
        (is_healthy, latency_ms, sanitized_error_message)
    """
    start_time = time.perf_counter()

    async def _ping() -> None:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    try:
        await asyncio.wait_for(_ping(), timeout=timeout)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return True, round(latency_ms, 2), None
    except TimeoutError:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        logger.warning("Database health check timed out after %.2fs", timeout)
        return False, round(latency_ms, 2), f"Connection timed out after {timeout}s"
    except Exception as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = sanitize_db_error(str(exc))
        logger.warning("Database health check failed: %s", safe_msg)
        return False, round(latency_ms, 2), safe_msg
