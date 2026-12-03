r"""Opt-in PostgreSQL migration verification suite for Alembic schema evolution.

Safety Guarantees:
- Strictly fail-closed: requires TEST_DATABASE_URL and ALLOW_MIGRATION_TESTS=true.
- Accidental execution against production or unidentified database is forbidden.
- Credentials and connection strings are masked at all times.
- Skips cleanly when disposable database is not configured.
"""

import asyncio
import os

import pytest
from alembic import command
from alembic.config import Config
from alembic.util.exc import CommandError
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from universal_rag.core.safety import (
    SafetyViolationError,
    sanitize_database_url,
    validate_disposable_database_url,
)

TEST_DB_URL = os.environ.get("TEST_DATABASE_URL", "").strip()
MIGRATION_TESTS_ENABLED = os.environ.get("ALLOW_MIGRATION_TESTS", "").lower() in ("true", "1")

# Mask credentials for safe logging
SAFE_DISPLAY_URL = sanitize_database_url(TEST_DB_URL)


def is_safe_test_db(url: str) -> bool:
    """Fail-closed safety check validating URL strictly against disposable database criteria."""
    try:
        validate_disposable_database_url(url)
        return True
    except SafetyViolationError:
        return False


@pytest.mark.integration
@pytest.mark.skipif(
    not MIGRATION_TESTS_ENABLED or not TEST_DB_URL,
    reason=(
        "TEST_DATABASE_URL is not configured with disposable test database. "
        "Live migration verification against PostgreSQL skipped to prevent accidental mutation of non-test databases."
    ),
)
class TestDatabaseMigrationEvolution:
    """Verifies Alembic migrations from base to head, upgrade paths, and schema constraints."""

    @pytest.fixture(autouse=True)
    def verify_safety_guard(self) -> None:
        """Fail closed if database URL does not satisfy safety criteria."""
        try:
            validate_disposable_database_url(TEST_DB_URL)
        except SafetyViolationError as exc:
            pytest.fail(f"SAFETY VIOLATION: {exc}")

    def get_alembic_config(self) -> Config:
        """Build Alembic configuration pointing to the disposable test database."""
        cfg = Config("alembic.ini")
        cfg.set_main_option("sqlalchemy.url", TEST_DB_URL)
        return cfg

    async def test_migration_fresh_install_and_upgrade_path(self) -> None:
        """Verify: 0001 -> insert records -> 0002 -> verify records -> 0003 -> verify final schema."""
        cfg = self.get_alembic_config()
        engine = create_async_engine(TEST_DB_URL)

        try:
            # 1. Downgrade to base on disposable database
            await asyncio.to_thread(command.downgrade, cfg, "base")

            # 2. Upgrade to 0001_initial_schema
            await asyncio.to_thread(command.upgrade, cfg, "0001_initial_schema")

            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
            for expected_tbl in [
                "users",
                "knowledge_bases",
                "datasets",
                "documents",
                "ingestion_jobs",
                "audit_logs",
            ]:
                assert expected_tbl in tables, f"Table {expected_tbl} missing after 0001 migration"

            # 3. Populate representative v1 records
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        """
                        INSERT INTO users (id, email, hashed_password, is_active, is_admin)
                        VALUES ('a0000000-0000-0000-0000-000000000001', 'admin@example.com', 'hash123', true, true)
                        """
                    )
                )
                await conn.execute(
                    text(
                        """
                        INSERT INTO knowledge_bases (id, name, slug, qdrant_collection_name, embedding_model_id, embedding_dimension)
                        VALUES ('b0000000-0000-0000-0000-000000000001', 'Test KB', 'test-kb', 'test_kb_col', 'Qwen/Qwen3-Embedding-0.6B', 1024)
                        """
                    )
                )
                await conn.execute(
                    text(
                        """
                        INSERT INTO datasets (id, knowledge_base_id, name, slug)
                        VALUES ('c0000000-0000-0000-0000-000000000001', 'b0000000-0000-0000-0000-000000000001', 'Test Dataset', 'test-ds')
                        """
                    )
                )
                await conn.execute(
                    text(
                        """
                        INSERT INTO documents (id, dataset_id, filename, file_path, file_size_bytes, content_type, status)
                        VALUES ('d0000000-0000-0000-0000-000000000001', 'c0000000-0000-0000-0000-000000000001', 'doc.txt', '/tmp/doc.txt', 100, 'text/plain', 'INDEXED')
                        """
                    )
                )
                await conn.execute(
                    text(
                        """
                        INSERT INTO ingestion_jobs (id, knowledge_base_id, dataset_id, document_id, source_type, status)
                        VALUES ('e0000000-0000-0000-0000-000000000001', 'b0000000-0000-0000-0000-000000000001', 'c0000000-0000-0000-0000-000000000001', 'd0000000-0000-0000-0000-000000000001', 'file_upload', 'COMPLETED')
                        """
                    )
                )

            # 4. Upgrade to 0002_job_recovery_fields
            await asyncio.to_thread(command.upgrade, cfg, "0002_job_recovery_fields")

            # Verify existing records remain readable and new columns have defaults
            async with engine.connect() as conn:
                job_cols = await conn.run_sync(
                    lambda sc: {c["name"]: c for c in inspect(sc).get_columns("ingestion_jobs")}
                )
                assert "retry_count" in job_cols
                assert "lease_expires_at" in job_cols
                assert "heartbeat_at" in job_cols
                assert "next_retry_at" in job_cols
                assert "error_category" in job_cols

                res = await conn.execute(
                    text(
                        "SELECT status, retry_count, max_retries FROM ingestion_jobs WHERE id = 'e0000000-0000-0000-0000-000000000001'"
                    )
                )
                row = res.fetchone()
                assert row is not None
                assert row[0] == "COMPLETED"
                assert row[1] == 0
                assert row[2] == 3

            # 5. Upgrade to 0003_safe_replace_consumer_keys
            await asyncio.to_thread(command.upgrade, cfg, "0003_safe_replace_consumer_keys")

            async with engine.connect() as conn:
                doc_cols = await conn.run_sync(
                    lambda sc: {c["name"]: c for c in inspect(sc).get_columns("documents")}
                )
                assert "version" in doc_cols

                tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
                assert "consumer_api_keys" in tables

                doc_res = await conn.execute(
                    text(
                        "SELECT version, filename FROM documents WHERE id = 'd0000000-0000-0000-0000-000000000001'"
                    )
                )
                doc_row = doc_res.fetchone()
                assert doc_row is not None
                assert doc_row[0] == 1
                assert doc_row[1] == "doc.txt"

            # 6. Verify downgrade behavior
            await asyncio.to_thread(command.downgrade, cfg, "0002_job_recovery_fields")
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
                assert "consumer_api_keys" not in tables

            await asyncio.to_thread(command.downgrade, cfg, "base")
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
                assert "users" not in tables

            # 7. Verify re-upgrade idempotency back to head
            await asyncio.to_thread(command.upgrade, cfg, "head")
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
            for expected_tbl in [
                "users",
                "knowledge_bases",
                "datasets",
                "documents",
                "ingestion_jobs",
                "audit_logs",
                "consumer_api_keys",
            ]:
                assert expected_tbl in tables, (
                    f"Table {expected_tbl} missing after re-upgrade to head"
                )

        finally:
            await engine.dispose()

    async def test_migration_runner_detects_invalid_revision(self) -> None:
        """Verify Alembic runner fails cleanly when given an invalid revision identifier."""
        cfg = self.get_alembic_config()
        with pytest.raises(CommandError, match="Can't locate revision"):
            await asyncio.to_thread(command.upgrade, cfg, "nonexistent_revision_xyz")

    def test_safety_guard_rejects_configured_app_database(self) -> None:
        """Verify that attempting to point migration tests to settings.DATABASE_URL fails closed."""
        from universal_rag.config import get_settings

        settings = get_settings()
        assert is_safe_test_db(settings.DATABASE_URL) is False
        with pytest.raises(SafetyViolationError):
            validate_disposable_database_url(settings.DATABASE_URL)
