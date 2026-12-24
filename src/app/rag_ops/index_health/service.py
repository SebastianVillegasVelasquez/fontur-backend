from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag_ops.models import IndexHealthSnapshot
from app.rag_ops.schemas import HealthStatus

CheckKey = Literal[
    "orphan_chunks",
    "duplicate_chunks",
    "stale_documents",
    "unindexed_documents",
    "embedding_model_mismatch",
]

# Headings repeated across courses are normal, so a small share is accepted.
DUPLICATE_WARNING_RATE = 0.05
DUPLICATE_CRITICAL_RATE = 0.20

_SEVERITY: list[HealthStatus] = ["ok", "warning", "critical"]


class IndexHealthCheck(BaseModel):
    key: CheckKey
    count: int
    status: HealthStatus


class IndexHealth(BaseModel):
    last_reconciled_at: datetime | None = Field(description="Null if it never ran.")
    status: HealthStatus | None = Field(description="The worst of the checks.")
    checks: list[IndexHealthCheck]


def _duplicate_status(count: int, total: int) -> HealthStatus:
    rate = count / total if total else 0
    if rate > DUPLICATE_CRITICAL_RATE:
        return "critical"
    return "warning" if rate > DUPLICATE_WARNING_RATE else "ok"


def evaluate(snapshot: IndexHealthSnapshot) -> list[IndexHealthCheck]:
    """Applies the thresholds. The console only paints the result."""

    def check(key: CheckKey, status_if_any: HealthStatus) -> IndexHealthCheck:
        count = getattr(snapshot, key)
        return IndexHealthCheck(
            key=key, count=count, status=status_if_any if count else "ok"
        )

    return [
        check("orphan_chunks", "warning"),
        IndexHealthCheck(
            key="duplicate_chunks",
            count=snapshot.duplicate_chunks,
            status=_duplicate_status(snapshot.duplicate_chunks, snapshot.total_chunks),
        ),
        check("stale_documents", "warning"),
        check("unindexed_documents", "warning"),
        # Distances between vectors of different models mean nothing.
        check("embedding_model_mismatch", "critical"),
    ]


async def get_index_health(session: AsyncSession) -> IndexHealth:
    snapshot = await session.scalar(
        select(IndexHealthSnapshot)
        .order_by(IndexHealthSnapshot.created_at.desc())
        .limit(1)
    )
    if snapshot is None:
        return IndexHealth(last_reconciled_at=None, status=None, checks=[])
    checks = evaluate(snapshot)
    return IndexHealth(
        last_reconciled_at=snapshot.created_at,
        status=max((check.status for check in checks), key=_SEVERITY.index),
        checks=checks,
    )
