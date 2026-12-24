"""Reads and requests about ingestion jobs. The work itself is in 'queue'."""

from collections.abc import Collection, Sequence
from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag_ops.configurations import CONFIGURATIONS
from app.rag_ops.ingestion.schemas import DocumentCounts, IngestionJobResponse
from app.rag_ops.models import IngestionJob, IngestionJobDocument

ACTIVE = ("queued", "running")
RETRYABLE = ("completed_with_errors", "failed")


def ensure_known_configurations(configuration_ids: Collection[str]) -> list[str]:
    """Rejects unknown ids and removes the repeated ones."""
    if unknown := sorted(set(configuration_ids) - CONFIGURATIONS.keys()):
        raise HTTPException(422, f"Unknown configurations: {', '.join(unknown)}")
    return list(dict.fromkeys(configuration_ids))


async def describe(
    session: AsyncSession, jobs: Sequence[IngestionJob]
) -> list[IngestionJobResponse]:
    document = IngestionJobDocument
    by_status = {
        name: func.count().filter(document.status == name)
        for name in ("pending", "failed", "skipped")
    }
    by_change = {
        name: func.count().filter(document.change_type == name)
        for name in ("new", "modified", "unchanged", "deleted")
    }
    columns = {"total": func.count(), **by_status, **by_change}
    rows = await session.execute(
        select(
            document.job_id,
            func.min(document.document_id),
            *(column.label(name) for name, column in columns.items()),
        )
        .where(document.job_id.in_([job.id for job in jobs]))
        .group_by(document.job_id)
    )
    found = {
        row[0]: (row[1], DocumentCounts(**dict(zip(columns, row[2:], strict=True))))
        for row in rows
    }
    described = []
    for job in jobs:
        document_id, counts = found.get(job.id, (None, DocumentCounts()))
        described.append(
            IngestionJobResponse(
                id=job.number,
                kind=job.kind,  # ty: ignore[invalid-argument-type]
                status=job.status,  # ty: ignore[invalid-argument-type]
                configuration_ids=job.configuration_ids,
                delete_missing=job.delete_missing,
                cancel_requested=job.cancel_requested,
                created_at=job.created_at,
                started_at=job.started_at,
                finished_at=job.finished_at,
                error_code=job.error_code,
                error_message=job.error_message,
                document_id=document_id if job.kind == "single" else None,
                counts=counts,
            )
        )
    return described


async def get_job(session: AsyncSession, number: int) -> IngestionJob:
    job = await session.scalar(
        select(IngestionJob).where(IngestionJob.number == number)
    )
    if job is None:
        raise HTTPException(404, f"Job {number} does not exist")
    return job


async def create_job(session: AsyncSession, job: IngestionJob) -> IngestionJob:
    """Queues a job, unless one of the same kind is still active.

    Creations are serialized, so two simultaneous requests cannot both pass the
    check. Readers and the runner are not blocked.
    """
    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtext("ingestion_jobs.create")))
    )
    active = await session.scalar(
        select(IngestionJob.number).where(
            IngestionJob.kind == job.kind, IngestionJob.status.in_(ACTIVE)
        )
    )
    if active is not None and job.kind != "single":
        raise HTTPException(409, f"Job {active} has not finished yet")
    session.add(job)
    await session.flush()
    await session.refresh(job)
    return job


async def cancel_job(session: AsyncSession, number: int) -> IngestionJob:
    """Cancels a waiting job, or asks the runner to stop the one in progress."""
    job = await get_job(session, number)
    cancelled = await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job.id, IngestionJob.status == "queued")
        .values(status="cancelled", finished_at=datetime.now(UTC))
        .returning(IngestionJob.id)
    )
    if cancelled.first() is None:
        requested = await session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job.id, IngestionJob.status == "running")
            .values(cancel_requested=True)
            .returning(IngestionJob.id)
        )
        if requested.first() is None:
            raise HTTPException(409, "The job has already finished")
    await session.commit()
    await session.refresh(job)
    return job


async def retry_job(session: AsyncSession, number: int) -> IngestionJob:
    """Queues again a job that failed, only with what it did not complete."""
    job = await get_job(session, number)
    if job.status not in RETRYABLE:
        raise HTTPException(409, "Only a job that ended with errors can be retried")
    await session.execute(
        update(IngestionJobDocument)
        .where(
            IngestionJobDocument.job_id == job.id,
            IngestionJobDocument.status == "failed",
        )
        .values(status="pending")
    )
    job.status = "queued"
    job.cancel_requested = False
    await session.commit()
    await session.refresh(job)
    return job
