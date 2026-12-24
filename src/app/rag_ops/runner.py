import asyncio
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.rag.adapters.pgvector_adapter import INGESTION_LOCK_KEY

logger = structlog.get_logger()

RUNNER_LOCK_KEY = 7_340_002


class JobError(Exception):
    """A job cannot continue for a reason the operator can understand."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class JobQueue(Protocol):
    """A kind of work stored in the database."""

    async def next_queued(self) -> tuple[datetime, uuid.UUID] | None:
        """Creation date and id of the oldest job waiting."""
        ...

    async def run(self, job_id: uuid.UUID) -> None:
        """Executes the job and stores how it ended, unless it raises."""
        ...

    async def is_cancel_requested(self, job_id: uuid.UUID) -> bool: ...

    async def mark_cancelled(self, job_id: uuid.UUID) -> None: ...

    async def mark_failed(self, job_id: uuid.UUID, code: str, message: str) -> None: ...

    async def fail_interrupted(self) -> None:
        """Fails the jobs left as running by a process that no longer exists."""
        ...


class JobRunner:
    """Runs the queued jobs one at a time, inside the API process.

    Several API processes may start a runner. A Postgres advisory lock, held by a
    dedicated connection, elects one, and is released if that process dies.
    While a job runs the runner also holds the ingestion lock, so the command
    line ingestion cannot change the index at the same time.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        queues: Sequence[JobQueue],
        poll_seconds: float = 2.0,
    ) -> None:
        self._engine = engine
        self._queues = queues
        self._poll_seconds = poll_seconds
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run_forever())

    async def stop(self) -> None:
        """Stops at once. A job in progress is failed by the next runner."""
        if self._task:
            self._task.cancel()
            await asyncio.wait({self._task})

    async def _run_forever(self) -> None:
        while True:
            try:
                await self._lead()
            except Exception:
                logger.exception("job_runner_failed")
            await asyncio.sleep(self._poll_seconds)

    async def _lead(self) -> None:
        async with self._engine.connect() as connection:
            connection = await connection.execution_options(
                isolation_level="AUTOCOMMIT"
            )
            try:
                if not await self._try_lock(connection, RUNNER_LOCK_KEY):
                    return
                for queue in self._queues:
                    await queue.fail_interrupted()
                while True:
                    if not await self._run_next(connection):
                        await asyncio.sleep(self._poll_seconds)
            finally:
                # Closes the connection for real: the locks belong to it.
                await connection.invalidate()

    @staticmethod
    async def _try_lock(connection: AsyncConnection, key: int) -> bool:
        return bool(await connection.scalar(select(func.pg_try_advisory_lock(key))))

    async def _run_next(self, connection: AsyncConnection) -> bool:
        """Runs the oldest job. Returns False when there is nothing to do."""
        # Also proves that the connection holding the locks is still alive.
        await connection.scalar(select(1))
        waiting = [
            (*queued, queue)
            for queue in self._queues
            if (queued := await queue.next_queued())
        ]
        if not waiting:
            return False
        if not await self._try_lock(connection, INGESTION_LOCK_KEY):
            return False
        try:
            _, job_id, queue = min(waiting, key=lambda item: item[0])
            await self._supervise(queue, job_id)
        finally:
            await connection.scalar(select(func.pg_advisory_unlock(INGESTION_LOCK_KEY)))
        return True

    async def _supervise(self, queue: JobQueue, job_id: uuid.UUID) -> None:
        job = asyncio.create_task(queue.run(job_id))
        try:
            while not job.done():
                await asyncio.wait({job}, timeout=self._poll_seconds)
                if not job.done() and await queue.is_cancel_requested(job_id):
                    job.cancel()
                    await asyncio.wait({job})
        finally:
            job.cancel()
            await asyncio.wait({job})

        if job.cancelled():
            await queue.mark_cancelled(job_id)
        elif error := job.exception():
            logger.error("job_failed", job_id=str(job_id), exc_info=error)
            code = error.code if isinstance(error, JobError) else "internal"
            await queue.mark_failed(job_id, code, f"{type(error).__name__}: {error}")
