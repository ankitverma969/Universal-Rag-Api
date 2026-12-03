"""Add job recovery, lease, and retry fields to ingestion_jobs table.

Revision ID: 0002_job_recovery_fields
Revises: 0001_initial_schema
Create Date: 2026-10-26 19:25:00 UTC
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_job_recovery_fields"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "ingestion_jobs",
        sa.Column("retry_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("max_retries", sa.Integer(), server_default="3", nullable=False),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("error_category", sa.String(length=50), nullable=True),
    )

    op.create_index(
        "ix_ingestion_jobs_lease_expires_at",
        "ingestion_jobs",
        ["lease_expires_at"],
    )
    op.create_index(
        "ix_ingestion_jobs_next_retry_at",
        "ingestion_jobs",
        ["next_retry_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_ingestion_jobs_next_retry_at", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_lease_expires_at", table_name="ingestion_jobs")

    op.drop_column("ingestion_jobs", "error_category")
    op.drop_column("ingestion_jobs", "next_retry_at")
    op.drop_column("ingestion_jobs", "heartbeat_at")
    op.drop_column("ingestion_jobs", "lease_expires_at")
    op.drop_column("ingestion_jobs", "max_retries")
    op.drop_column("ingestion_jobs", "retry_count")
