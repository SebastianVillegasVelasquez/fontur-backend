import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.shared import AnswerQueryInput
from app.rag.domain.models import DocumentChunk
from app.rag.use_cases.answer_query import AnswerQueryUseCase

CHUNK = DocumentChunk(content="contexto", metadata={})


def token(text):
    delta = SimpleNamespace(delta=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[delta])


class FakeLlm:
    def __init__(self, error=None):
        self.error = error
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_kwargs):
        async def stream():
            yield token("hola")
            if self.error:
                raise self.error
            yield token(" mundo")

        return stream()


class FakeRepository:
    def __init__(self, chunks):
        self.chunks = chunks

    async def search_similar(self, query_embedding, limit):  # noqa: ARG002
        return self.chunks


def build(outcomes, chunks=(CHUNK,), error=None):
    return AnswerQueryUseCase(
        reranker=SimpleNamespace(predict=lambda pairs: [1.0] * len(pairs)),
        llm=FakeLlm(error),
        llm_model="llm",
        embedding_model=SimpleNamespace(encode=lambda **_: np.array([1.0])),
        pgvector_repo=FakeRepository(list(chunks)),
        on_finished=outcomes.append,
    )


async def read_all(use_case):
    return "".join([t async for t in use_case.execute(AnswerQueryInput(query="?"))])


def test_an_answered_query_is_reported_once():
    outcomes = []
    assert asyncio.run(read_all(build(outcomes))) == "hola mundo"
    (outcome,) = outcomes
    assert (outcome.status, outcome.chunk_count) == ("answered", 1)
    assert outcome.latency_ms >= 0


def test_a_query_without_context_reports_zero_chunks():
    outcomes = []
    asyncio.run(read_all(build(outcomes, chunks=())))
    assert (outcomes[0].status, outcomes[0].chunk_count) == ("answered", 0)


def test_a_failure_is_reported_and_still_raised():
    outcomes = []
    with pytest.raises(RuntimeError):
        asyncio.run(read_all(build(outcomes, error=RuntimeError("groq"))))
    assert outcomes[0].status == "failed"


def test_a_client_that_leaves_is_reported_as_cancelled():
    outcomes = []

    async def scenario():
        answer = build(outcomes).execute(AnswerQueryInput(query="?"))
        await anext(answer)
        await answer.aclose()

    asyncio.run(scenario())
    assert outcomes[0].status == "cancelled"
