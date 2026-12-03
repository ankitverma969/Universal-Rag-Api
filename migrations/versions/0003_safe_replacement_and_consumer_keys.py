"""Add versioning for safe document replacement and create consumer_api_keys table.

Revision ID: 0003_safe_replacement_and_consumer_keys
Revises: 0002_job_recovery_fields
Create Date: 2026-10-26 19:40:00 UTC
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0003_safe_replace_consumer_keys"
down_revision: str | None = "0002_job_recovery_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Add version to documents table
    op.add_column(
        "documents",
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
    )

    # 2. Add target_version and target_file_path to ingestion_jobs table
    op.add_column(
        "ingestion_jobs",
        sa.Column("target_version", sa.Integer(), server_default="1", nullable=False),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("target_file_path", sa.String(length=1024), nullable=True),
    )

    # 3. Create consumer_api_keys table
    op.create_table(
        "consumer_api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("hashed_key", sa.String(length=128), nullable=False),
        sa.Column("knowledge_base_ids", sa.JSON(), server_default="[]", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ix_consumer_api_keys_key_prefix",
        "consumer_api_keys",
        ["key_prefix"],
    )
    op.create_index(
        "ix_consumer_api_keys_hashed_key",
        "consumer_api_keys",
        ["hashed_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_consumer_api_keys_hashed_key", table_name="consumer_api_keys")
    op.drop_index("ix_consumer_api_keys_key_prefix", table_name="consumer_api_keys")
    op.drop_table("consumer_api_keys")

    op.drop_column("ingestion_jobs", "target_file_path")
    op.drop_column("ingestion_jobs", "target_version")
    op.drop_column("documents", "version")
