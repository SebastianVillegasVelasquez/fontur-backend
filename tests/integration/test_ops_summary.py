"""Usage metrics against a real Postgres. Run it with RUN_INTEGRATION=1."""

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import DocumentChunk
from app.rag.use_cases.answer_query import QueryOutcome
from app.rag_ops.models import QueryEvent
from app.rag_ops.query_recorder import QueryRecorder
from tests.database import temporary_database
from tests.integration.ops_support import run_ops

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"
)


@pytest.fixture(scope="module")
def database():
    with temporary_database() as name:
        yield name


def test_the_summary_goes_from_no_data_to_real_figures(database):
    async def scenario(client, app):
        empty = (await client.get("/summary")).json()

        recorder = QueryRecorder(app.state.async_engine)
        recorder.record(QueryOutcome("answered", 1000, 3))
        recorder.record(QueryOutcome("answered", 2000, 0))
        recorder.record(QueryOutcome("failed", 90_000, None))
        await recorder.flush()
        async with AsyncSession(app.state.async_engine) as session:
            old = datetime.now(UTC) - timedelta(days=20)
            session.add(
                QueryEvent(
                    status="cancelled", latency_ms=5, chunk_count=3, created_at=old
                )
            )
            chunk = DocumentChunk(
                content="texto",
                metadata={"document_id": "a.md", "start_index": 0},
                embeddings=[1.0] + [0.0] * 383,
            )
            await PGVectorDocumentRepository(session).upsert_batch(
                [chunk], uuid.uuid4()
            )
            await session.commit()

        week = (await client.get("/summary")).json()
        month = (await client.get("/summary", params={"window": "30d"})).json()
        configurations = (await client.get("/configurations")).json()
        return empty, week, month, configurations

    empty, week, month, configurations = run_ops(database, scenario)

    assert empty["queries"]["total"] == 0
    assert empty["latency_p95_ms"] is None
    assert empty["zero_result_rate"] is None
    assert empty["feedback"] == {"positive_rate": None, "vote_count": 0}

    assert week["queries"] == {"total": 3, "failed": 1, "cancelled": 0}
    assert week["latency_p95_ms"] == 1950
    assert week["zero_result_rate"] == 0.5
    assert week["source_documents"] == {"total": 1, "added_in_window": 1}
    assert week["production"]["chunk_count"] == 1
    assert week["daily"][-1]["queries"] == 3

    assert month["queries"] == {"total": 4, "failed": 1, "cancelled": 1}
    assert len(month["daily"]) == 31
    assert len(configurations) == 8


def test_an_unknown_window_is_a_problem_document(database):
    async def scenario(client, _app):
        return await client.get("/summary", params={"window": "1y"})

    response = run_ops(database, scenario)
    assert response.status_code == 422
    assert response.json()["title"].startswith("Unprocessable")
