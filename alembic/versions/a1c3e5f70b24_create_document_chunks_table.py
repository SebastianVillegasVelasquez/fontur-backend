"""create document chunks table

Revision ID: a1c3e5f70b24
Revises: 4dba28eb96cd
Create Date: 2026-10-25 21:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a1c3e5f70b24"
down_revision: str | Sequence[str] | None = "4dba28eb96cd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "document_chunks",
        sa.Column("document_id", sa.String(length=512), nullable=False),
        sa.Column("start_index", sa.Integer(), nullable=False),
        sa.Column("ingestion_id", sa.UUID(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("embeddings", Vector(384), nullable=False),
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "start_index",
            name="uq_document_chunks_document_position",
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("document_chunks")
