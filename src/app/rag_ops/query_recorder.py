import asyncio

import structlog
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.rag.use_cases.answer_query import QueryOutcome
from app.rag_ops.models import QueryEvent

logger = structlog.get_logger()


class QueryRecorder:
    """Stores the outcome of the queries without making the student wait.

    'record' is synchronous because it runs while an answer is being closed, even
    when the client left and awaiting is no longer possible. A failure to store
    an event is logged and never reaches the chat.
    """

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._pending: set[asyncio.Task[None]] = set()

    def record(self, outcome: QueryOutcome) -> None:
        task = asyncio.get_running_loop().create_task(self._save(outcome))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def flush(self) -> None:
        """Waits for the events that are still being stored."""
        await asyncio.gather(*self._pending)

    async def _save(self, outcome: QueryOutcome) -> None:
        try:
            async with AsyncSession(self._engine) as session:
                session.add(
                    QueryEvent(
                        status=outcome.status,
                        latency_ms=outcome.latency_ms,
                        chunk_count=outcome.chunk_count,
                    )
                )
                await session.commit()
        except Exception:
            logger.warning("query_event_not_stored", exc_info=True)
