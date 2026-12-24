"""track the evaluation runs

Runs stored before this revision measured the production configuration and
had already ended.

Revision ID: a8c4e5f6b704
Revises: f7b3d4e5a603
Create Date: 2026-12-24 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a8c4e5f6b704"
down_revision: str | Sequence[str] | None = "f7b3d4e5a603"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RUNS = "rag_evaluation_runs"


def upgrade() -> None:
    """Upgrade schema."""
    required = {
        "status": (sa.String(length=24), "completed"),
        "cancel_requested": (sa.Boolean(), sa.false()),
        "configuration_id": (sa.String(length=64), "recursive-256-20"),
    }
    for name, (type_, existing) in required.items():
        op.add_column(
            RUNS, sa.Column(name, type_, nullable=False, server_default=existing)
        )
        op.alter_column(RUNS, name, server_default=None)
    for column in (
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(length=32), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("dataset_version", sa.String(length=16), nullable=True),
        sa.Column("question_count", sa.Integer(), nullable=True),
        sa.Column("number", sa.Integer(), sa.Identity(), nullable=False),
    ):
        op.add_column(RUNS, column)
    op.create_unique_constraint("rag_evaluation_runs_number_key", RUNS, ["number"])
    op.execute(
        "UPDATE rag_evaluation_runs AS run SET question_count = ("
        "SELECT count(*) FROM rag_evaluation_results WHERE run_id = run.id)"
    )
    op.add_column(
        "rag_evaluation_results",
        sa.Column("context_sources", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("rag_evaluation_results", "context_sources")
    for name in (
        "number",
        "question_count",
        "dataset_version",
        "error_message",
        "error_code",
        "finished_at",
        "started_at",
        "configuration_id",
        "cancel_requested",
        "status",
    ):
        op.drop_column(RUNS, name)
