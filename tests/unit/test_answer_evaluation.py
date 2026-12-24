import asyncio
import itertools
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.shared import BaseORMModel
from app.rag.domain.models import DocumentChunk
from app.rag.evaluation.adapters.ragas_answer_judge import RagasAnswerJudge
from app.rag.evaluation.adapters.sqlalchemy_evaluation_repository import (
    SQLAlchemyEvaluationRepository,
)
from app.rag.evaluation.models.answer_scores import AnswerScores
from app.rag.evaluation.models.golden_entry import GoldenEntry
from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun
from app.rag.evaluation.use_cases.evaluate_answers import EvaluateAnswersUseCase


class AsyncSessionOverSqlite:
    """Async facade over a real sync session, so the SQL really runs."""

    def __init__(self, session):
        self.session = session

    def add(self, instance):
        self.session.add(instance)

    async def commit(self):
        self.session.commit()

    async def get(self, model, key):
        return self.session.get(model, key)

    async def scalars(self, query):
        return self.session.scalars(query)


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    BaseORMModel.metadata.create_all(
        engine,
        tables=[RagEvaluationRun.__table__, RagEvaluationResult.__table__],
    )
    with Session(engine, expire_on_commit=False) as session:
        yield session
    engine.dispose()


@pytest.fixture
def repository(session):
    return SQLAlchemyEvaluationRepository(AsyncSessionOverSqlite(session))


# Postgres numbers the runs by itself; SQLite cannot.
run_numbers = itertools.count(1)


def new_run(**changes):
    values = {
        "number": next(run_numbers),
        "llm_model": "llm",
        "embedding_model": "embedder",
        "reranker_model": "reranker",
        "top_k": 5,
        "top_n": 3,
    }
    return RagEvaluationRun(**(values | changes))


def new_result(run_id, **changes):
    values = {
        "run_id": run_id,
        "question_id": "q001",
        "question": "?",
        "reference": "ref",
        "answer": "answer",
        "contexts": ["uno", "dos"],
    }
    return RagEvaluationResult(**(values | changes))


def test_a_result_is_stored_with_its_contexts_and_empty_metrics(repository):
    async def scenario():
        run = await repository.create_run(new_run())
        await repository.save_result(new_result(run.id))
        return await repository.list_results(run.id)

    (stored,) = asyncio.run(scenario())
    assert stored.contexts == ["uno", "dos"]
    assert stored.faithfulness is None
    assert stored.id is not None
    assert stored.created_at is not None


def test_saving_the_same_question_again_replaces_it(repository):
    async def scenario():
        run = await repository.create_run(new_run())
        await repository.save_result(new_result(run.id, error="boom"))
        await repository.save_result(new_result(run.id, faithfulness=0.5))
        return await repository.list_results(run.id)

    (stored,) = asyncio.run(scenario())
    assert (stored.faithfulness, stored.error) == (0.5, None)


def test_a_question_cannot_be_duplicated_within_a_run(session):
    run = new_run()
    session.add(run)
    session.commit()
    session.add_all([new_result(run.id), new_result(run.id)])
    with pytest.raises(IntegrityError):
        session.commit()


class FakeEmbedder:
    def encode(self, **_kwargs):
        return np.array([1.0])


class FakeReranker:
    def predict(self, pairs):
        return [1.0 for _ in pairs]


class FakeChunks:
    async def search_similar(self, **_kwargs):
        return [DocumentChunk(content="contexto", metadata={"document_id": "a.md"})]


class FakeLlm:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_kwargs):
        self.calls += 1
        message = SimpleNamespace(content="respuesta")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeJudge:
    def __init__(self, scores):
        self.scores = scores

    async def score(self, **_kwargs):
        return self.scores


COMPLETE = AnswerScores(1.0, 0.8, 0.6, 0.4)
PARTIAL = AnswerScores(1.0, None, 0.6, 0.4, error="answer_relevancy: boom")
ENTRY = GoldenEntry(id="q001", question="?", evidence=(), reference="ref")


def use_case(repository, scores, llm=None):
    return EvaluateAnswersUseCase(
        FakeEmbedder(),
        FakeReranker(),
        FakeChunks(),
        llm or FakeLlm(),
        FakeJudge(scores),
        repository,
    )


def test_each_answer_is_scored_and_persisted(repository):
    async def scenario():
        run_id = await use_case(repository, COMPLETE).execute([ENTRY], new_run())
        return await repository.list_results(run_id)

    (stored,) = asyncio.run(scenario())
    assert stored.answer == "respuesta"
    assert stored.contexts == ["contexto"]
    assert stored.answer_relevancy == 0.8
    assert stored.context_recall == 0.4


@pytest.mark.parametrize(("first", "calls"), [(COMPLETE, 0), (PARTIAL, 1)])
def test_resuming_only_repeats_incomplete_questions(repository, first, calls):
    llm = FakeLlm()

    async def scenario():
        run_id = await use_case(repository, first).execute([ENTRY], new_run())
        await use_case(repository, COMPLETE, llm).execute(
            [ENTRY], new_run(), resume_run_id=run_id
        )
        return await repository.list_results(run_id)

    (stored,) = asyncio.run(scenario())
    assert llm.calls == calls
    assert stored.answer_relevancy == 0.8


def test_a_run_cannot_be_resumed_with_another_configuration(repository):
    async def scenario():
        run_id = await use_case(repository, COMPLETE).execute([ENTRY], new_run())
        await use_case(repository, COMPLETE).execute(
            [ENTRY], new_run(top_n=1), resume_run_id=run_id
        )

    with pytest.raises(ValueError, match="top_n"):
        asyncio.run(scenario())


def test_an_unknown_run_cannot_be_resumed(repository):
    with pytest.raises(ValueError, match="does not exist"):
        asyncio.run(
            use_case(repository, COMPLETE).execute(
                [ENTRY], new_run(), resume_run_id=uuid.uuid4()
            )
        )


def test_a_reference_answer_is_required(repository):
    entry = GoldenEntry(id="q002", question="?", evidence=())
    with pytest.raises(ValueError, match="q002"):
        asyncio.run(use_case(repository, COMPLETE).execute([entry], new_run()))


def entries(count):
    return [
        GoldenEntry(id=f"q{n:03d}", question="?", evidence=(), reference="ref")
        for n in range(1, count + 1)
    ]


@pytest.mark.parametrize(("limit", "evaluated"), [(None, 3), (2, 2), (10, 3)])
def test_limit_bounds_the_questions_and_defaults_to_all(repository, limit, evaluated):
    async def scenario():
        run_id = await use_case(repository, COMPLETE).execute(
            entries(3), new_run(), limit=limit
        )
        return await repository.list_results(run_id)

    assert len(asyncio.run(scenario())) == evaluated


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_is_rejected(repository, limit):
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(
            use_case(repository, COMPLETE).execute(entries(2), new_run(), limit=limit)
        )


class StubMetric:
    def __init__(self, value):
        self.value = value

    async def ascore(self, **_kwargs):
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value)


def test_a_failing_metric_does_not_lose_the_others():
    judge = object.__new__(RagasAnswerJudge)
    judge.faithfulness = StubMetric(0.9)
    judge.answer_relevancy = StubMetric(RuntimeError("limit"))
    judge.context_precision = StubMetric(float("nan"))
    judge.context_recall = StubMetric(1.0)

    scores = asyncio.run(judge.score("?", "a", ["c"], "r"))

    assert (scores.faithfulness, scores.context_recall) == (0.9, 1.0)
    assert scores.answer_relevancy is None
    assert scores.context_precision is None
    assert "limit" in scores.error
