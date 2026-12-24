"""drop the legacy evaluation_runs table

Replaced by rag_evaluation_runs and rag_evaluation_results.

Revision ID: c4e8a1f6d209
Revises: b7d2f4a91c35
Create Date: 2026-12-23 20:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c4e8a1f6d209"
down_revision: str | Sequence[str] | None = "b7d2f4a91c35"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_table("evaluation_runs")


def downgrade() -> None:
    """Downgrade schema. Recreates the table, its rows are not recovered."""
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("query", sa.String(), nullable=True),
        sa.Column("reference", sa.String(), nullable=True),
        sa.Column("answer", sa.String(), nullable=True),
        sa.Column("faithfulness", sa.Float(), nullable=True),
        sa.Column("answer_relevancy", sa.Float(), nullable=True),
        sa.Column("context_precision", sa.Float(), nullable=True),
        sa.Column("context_recall", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
