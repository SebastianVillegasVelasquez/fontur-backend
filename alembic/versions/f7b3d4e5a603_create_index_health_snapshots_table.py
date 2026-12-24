"""create index health snapshots table

Revision ID: f7b3d4e5a603
Revises: e6a2c3d4f502
Create Date: 2026-12-24 11:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f7b3d4e5a603"
down_revision: str | Sequence[str] | None = "e6a2c3d4f502"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "index_health_snapshots",
        sa.Column("total_chunks", sa.Integer(), nullable=False),
        sa.Column("orphan_chunks", sa.Integer(), nullable=False),
        sa.Column("duplicate_chunks", sa.Integer(), nullable=False),
        sa.Column("stale_documents", sa.Integer(), nullable=False),
        sa.Column("unindexed_documents", sa.Integer(), nullable=False),
        sa.Column("embedding_model_mismatch", sa.Integer(), nullable=False),
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("index_health_snapshots")
