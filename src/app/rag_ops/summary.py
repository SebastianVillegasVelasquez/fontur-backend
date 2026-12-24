from datetime import UTC, date, datetime, timedelta, timezone

from sqlalchemy import Date, case, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.lab_evaluation.domain.models import StrategyFeedBack
from app.rag_ops.configurations import PRODUCTION, count_chunks
from app.rag_ops.index_health.service import get_index_health
from app.rag_ops.models import QueryEvent
from app.rag_ops.schemas import (
    ConfigurationResponse,
    ConfigurationSummary,
    DailyUsage,
    DocumentTotals,
    FeedbackTotals,
    OpsSummary,
    QueryTotals,
    TimeWindow,
)

LOCAL_TIMEZONE = "America/Bogota"
# Colombia has no daylight saving time, so Python does not need the tz database.
_BOGOTA = timezone(timedelta(hours=-5))
WINDOWS: dict[TimeWindow, timedelta] = {
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "90d": timedelta(days=90),
}

_answered = QueryEvent.status == "answered"
_latency_p95 = (
    func.percentile_cont(0.95).within_group(QueryEvent.latency_ms).filter(_answered)
)


def _rounded(value: float | None) -> int | None:
    return None if value is None else round(value)


def fill_days(
    rows: dict[date, tuple[int, float | None]], first: date, last: date
) -> list[DailyUsage]:
    """Adds the days without queries, so a chart does not hide the gaps."""
    days = (first + timedelta(days=n) for n in range((last - first).days + 1))
    return [
        DailyUsage(
            day=day,
            queries=rows.get(day, (0, None))[0],
            latency_p95_ms=_rounded(rows.get(day, (0, None))[1]),
        )
        for day in days
    ]


async def _daily_usage(
    session: AsyncSession, since: datetime, now: datetime
) -> list[DailyUsage]:
    day = cast(func.timezone(LOCAL_TIMEZONE, QueryEvent.created_at), Date)
    result = await session.execute(
        select(day, func.count(), _latency_p95)
        .where(QueryEvent.created_at >= since)
        .group_by(day)
    )
    return fill_days(
        {row[0]: (row[1], row[2]) for row in result},
        since.astimezone(_BOGOTA).date(),
        now.astimezone(_BOGOTA).date(),
    )


async def build_summary(session: AsyncSession, window: TimeWindow) -> OpsSummary:
    now = datetime.now(UTC)
    since = now - WINDOWS[window]

    first_seen = (
        select(func.min(PRODUCTION.model.created_at).label("at"))
        .group_by(PRODUCTION.model.document_id)
        .subquery()
    )
    documents = (
        await session.execute(
            select(func.count(), func.count().filter(first_seen.c.at >= since))
        )
    ).one()
    queries = (
        await session.execute(
            select(
                func.count(),
                func.count().filter(QueryEvent.status == "failed"),
                func.count().filter(QueryEvent.status == "cancelled"),
                _latency_p95,
                func.avg(case((QueryEvent.chunk_count == 0, 1.0), else_=0.0)).filter(
                    QueryEvent.chunk_count.is_not(None)
                ),
            ).where(QueryEvent.created_at >= since)
        )
    ).one()
    votes = (
        await session.execute(
            select(
                func.count(),
                func.avg(case((StrategyFeedBack.is_useful, 1.0), else_=0.0)),
            ).where(StrategyFeedBack.created_at >= since)
        )
    ).one()
    chunks = await count_chunks(session)

    return OpsSummary(
        window=window,
        generated_at=now,
        production=ConfigurationSummary(
            **ConfigurationResponse.model_validate(PRODUCTION).model_dump(),
            chunk_count=chunks[PRODUCTION.id],
        ),
        index_health=(await get_index_health(session)).status,
        indexed_configuration_count=sum(count > 0 for count in chunks.values()),
        source_documents=DocumentTotals(
            total=documents[0], added_in_window=documents[1]
        ),
        queries=QueryTotals(total=queries[0], failed=queries[1], cancelled=queries[2]),
        latency_p95_ms=_rounded(queries[3]),
        zero_result_rate=queries[4],
        feedback=FeedbackTotals(vote_count=votes[0], positive_rate=votes[1]),
        daily=await _daily_usage(session, since, now),
    )
