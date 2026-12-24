"""Evaluations against a real Postgres, without LLM calls. RUN_INTEGRATION=1."""

import os
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import DocumentChunk
from app.rag.evaluation.models.answer_scores import AnswerScores
from app.rag_ops.evaluations.queue import EvaluationQueue
from tests.database import temporary_database
from tests.integration.ops_support import (
    FakeEmbedder,
    run_ops,
    running_jobs,
    wait_for,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"
)

PRODUCTION = "recursive-256-20"
ENDED = ("completed", "completed_with_errors", "failed", "cancelled")


class FakeLlm:
    def __init__(self):
        self.calls = 0
        self.error = None
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_kwargs):
        if self.error:
            raise self.error
        self.calls += 1
        message = SimpleNamespace(content="respuesta")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeJudge:
    def __init__(self, *scores):
        self.scores = list(scores)

    async def score(self, **_kwargs):
        return self.scores.pop(0)


GOOD = AnswerScores(1.0, 1.0, 1.0, 1.0)
WEAK = AnswerScores(0.6, 1.0, 1.0, 1.0)
INCOMPLETE = AnswerScores(None, 1.0, 1.0, 1.0, error="faithfulness: timeout")


@pytest.fixture
def database():
    with temporary_database() as name:
        yield name


async def index_one_chunk(app):
    async with AsyncSession(app.state.async_engine) as session:
        chunk = DocumentChunk(
            content="contexto",
            metadata={"document_id": "a.md", "start_index": 0},
            embeddings=[1.0] + [0.0] * 383,
        )
        await PGVectorDocumentRepository(session).upsert_batch([chunk], uuid.uuid4())
        await session.commit()


def queue(app, llm, judge):
    reranker = SimpleNamespace(predict=lambda pairs: [1.0 for _ in pairs])
    return EvaluationQueue(app.state.async_engine, FakeEmbedder(), reranker, llm, judge)


async def start(client, limit=2):
    body = {"configuration_ids": [PRODUCTION], "question_limit": limit}
    response = await client.post("/evaluations", json=body)
    assert response.status_code == 202, response.text
    return f"/evaluations/{response.json()[0]['id']}"


def faithfulness(run):
    return next(m for m in run["metrics"] if m["key"] == "faithfulness")


def test_runs_are_compared_and_only_the_missing_scores_are_repeated(database):
    llm = FakeLlm()
    judge = FakeJudge(GOOD, GOOD, WEAK, INCOMPLETE, GOOD, GOOD)

    async def scenario(client, app):
        await index_one_chunk(app)
        async with running_jobs(app, queue(app, llm, judge)):
            first = await wait_for(client, await start(client), *ENDED)
            path = await start(client)
            partial = await wait_for(client, path, *ENDED)
            calls = llm.calls
            await client.post(f"{path}/retry")
            complete = await wait_for(client, path, "completed")
            repeated = llm.calls - calls
            cases = (await client.get(f"{path}/cases")).json()
            shorter = await wait_for(client, await start(client, limit=1), *ENDED)
            runs = (await client.get("/evaluations")).json()
        return first, partial, complete, repeated, cases, shorter, runs

    first, partial, complete, repeated, cases, shorter, runs = run_ops(
        database, scenario
    )

    assert (first["status"], first["gate"]) == ("completed", "pass")
    assert faithfulness(first)["previous_value"] is None
    assert partial["status"] == "completed_with_errors"
    assert (partial["incomplete_count"], partial["below_threshold_count"]) == (1, 1)
    assert repeated == 1
    assert faithfulness(complete)["value"] == pytest.approx(0.8)
    assert faithfulness(complete)["previous_value"] == 1.0
    assert complete["gate"] == "review"
    assert [case["question_id"] for case in cases] == ["q001", "q002"]
    assert cases[0]["contexts"] == [{"source": "a.md", "text": "contexto"}]
    assert faithfulness(shorter)["previous_value"] is None
    assert [run["id"] for run in runs] == [3, 2, 1]


def test_a_failure_keeps_what_was_answered(database):
    llm = FakeLlm()

    async def scenario(client, app):
        await index_one_chunk(app)
        llm.error = RuntimeError("groq is down")
        async with running_jobs(app, queue(app, llm, FakeJudge(GOOD, GOOD))):
            path = await start(client)
            failed = await wait_for(client, path, *ENDED)
            llm.error = None
            await client.post(f"{path}/retry")
            return failed, await wait_for(client, path, "completed")

    failed, completed = run_ops(database, scenario)
    assert (failed["status"], failed["error_code"], failed["gate"]) == (
        "failed",
        "internal",
        None,
    )
    assert (completed["answered_count"], completed["error_code"]) == (2, None)


def test_requests_that_make_no_sense_are_rejected(database):
    async def scenario(client, app):
        body = {"configuration_ids": [PRODUCTION]}
        not_indexed = await client.post("/evaluations", json=body)
        await index_one_chunk(app)
        path = await start(client)
        busy = await client.post("/evaluations", json=body)
        cancelled = (await client.post(f"{path}/cancel")).json()
        again = await client.post(f"{path}/cancel")
        missing = await client.get("/evaluations/999/cases")
        dataset = (await client.get("/evaluations/dataset")).json()
        return not_indexed, busy, cancelled, again, missing, dataset

    not_indexed, busy, cancelled, again, missing, dataset = run_ops(database, scenario)
    assert (not_indexed.status_code, busy.status_code) == (422, 409)
    assert cancelled["status"] == "cancelled"
    assert (again.status_code, missing.status_code) == (409, 404)
    assert dataset["question_count"] == 30
