"""create rag evaluation tables

Revision ID: b7d2f4a91c35
Revises: 1bb6965cd156
Create Date: 2026-12-23 18:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7d2f4a91c35"
down_revision: str | Sequence[str] | None = "1bb6965cd156"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _base_columns() -> list[sa.Column]:
    return [
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "rag_evaluation_runs",
        sa.Column("llm_model", sa.String(length=100), nullable=False),
        sa.Column("embedding_model", sa.String(length=100), nullable=False),
        sa.Column("reranker_model", sa.String(length=100), nullable=False),
        sa.Column("top_k", sa.Integer(), nullable=False),
        sa.Column("top_n", sa.Integer(), nullable=False),
        sa.Column("similarity_cutoff", sa.Float(), nullable=True),
        *_base_columns(),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "rag_evaluation_results",
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("question_id", sa.String(length=16), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("reference", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("contexts", sa.JSON(), nullable=False),
        sa.Column("faithfulness", sa.Float(), nullable=True),
        sa.Column("answer_relevancy", sa.Float(), nullable=True),
        sa.Column("context_precision", sa.Float(), nullable=True),
        sa.Column("context_recall", sa.Float(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        *_base_columns(),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["run_id"], ["rag_evaluation_runs.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "run_id", "question_id", name="uq_rag_eval_result_question"
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("rag_evaluation_results")
    op.drop_table("rag_evaluation_runs")
