"""Add idempotency_key and request_hash to assessment_job.

Supports optional ``Idempotency-Key`` deduplication on ``POST /v1/assessments``
(issue #164) while keeping multiple ``assessment_id`` runs per ``claim_id`` as
intentional re-assessment history.

Both columns are nullable: submissions without an ``Idempotency-Key`` leave them
``NULL``, and PostgreSQL ``UNIQUE (idempotency_key)`` allows unlimited ``NULL``
rows while enforcing uniqueness across all non-``NULL`` keys. A named ``CHECK``
constraint enforces that the key and request fingerprint are always paired.

Revision ID: 20261219_01
Revises: 20260904_01
Create Date: 2026-12-19 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261219_01"
down_revision: str | None = "20260904_01"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable idempotency columns and constraints to ``assessment_job``."""
    op.add_column(
        "assessment_job",
        sa.Column("idempotency_key", sa.Text(), nullable=True),
    )
    op.add_column(
        "assessment_job",
        sa.Column("request_hash", sa.Text(), nullable=True),
    )
    op.create_unique_constraint(
        op.f("uq_assessment_job_idempotency_key"),
        "assessment_job",
        ["idempotency_key"],
    )
    op.create_check_constraint(
        "idempotency_key_paired_with_hash",
        "assessment_job",
        "(idempotency_key IS NULL) = (request_hash IS NULL)",
    )


def downgrade() -> None:
    """Drop the idempotency constraints and columns from ``assessment_job``."""
    op.drop_constraint(
        op.f("ck_assessment_job_idempotency_key_paired_with_hash"),
        "assessment_job",
        type_="check",
    )
    op.drop_constraint(
        op.f("uq_assessment_job_idempotency_key"),
        "assessment_job",
        type_="unique",
    )
    op.drop_column("assessment_job", "request_hash")
    op.drop_column("assessment_job", "idempotency_key")
