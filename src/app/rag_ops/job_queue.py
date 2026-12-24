import uuid
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


class SqlJobQueue:
    """State changes shared by every queue stored in a table with 'JobMixin'.

    Subclasses add 'run', which completes the 'JobQueue' protocol.
    """

    def __init__(self, engine: AsyncEngine, model) -> None:
        self._engine = engine
        self._model = model

    def _session(self) -> AsyncSession:
        return AsyncSession(self._engine, expire_on_commit=False)

    async def next_queued(self) -> tuple[datetime, uuid.UUID] | None:
        async with self._session() as session:
            rows = await session.execute(
                select(self._model.created_at, self._model.id)
                .where(self._model.status == "queued")
                .order_by(self._model.number)
                .limit(1)
            )
            found = rows.first()
            return (found[0], found[1]) if found else None

    async def is_cancel_requested(self, job_id: uuid.UUID) -> bool:
        async with self._session() as session:
            query = select(self._model.cancel_requested)
            return bool(await session.scalar(query.where(self._model.id == job_id)))

    async def mark_cancelled(self, job_id: uuid.UUID) -> None:
        await self._mark_finished(job_id, "cancelled")

    async def mark_failed(self, job_id: uuid.UUID, code: str, message: str) -> None:
        await self._mark_finished(
            job_id, "failed", error_code=code, error_message=message
        )

    async def fail_interrupted(self) -> None:
        """Fails the jobs a runner started and never finished.

        A command line evaluation is also 'running', but has no 'started_at'.
        """
        async with self._session() as session:
            running = await session.scalars(
                select(self._model.id).where(
                    self._model.status == "running",
                    self._model.started_at.is_not(None),
                )
            )
            job_ids = list(running)
        for job_id in job_ids:
            await self.mark_failed(job_id, "interrupted", "The server was restarted")

    async def _mark_running(self, job_id: uuid.UUID) -> None:
        await self._update(
            job_id,
            status="running",
            started_at=datetime.now(UTC),
            finished_at=None,
            error_code=None,
            error_message=None,
        )

    async def _mark_finished(self, job_id: uuid.UUID, status: str, **values) -> None:
        await self._update(
            job_id, status=status, finished_at=datetime.now(UTC), **values
        )

    async def _update(self, job_id: uuid.UUID, **values) -> None:
        async with self._session() as session:
            await session.execute(
                update(self._model).where(self._model.id == job_id).values(**values)
            )
            await session.commit()
