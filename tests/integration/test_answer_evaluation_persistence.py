"""Evaluation storage against a real Postgres. No LLM calls.

Run it with RUN_INTEGRATION=1 and the PGVECTOR_* variables pointing to a server
whose user can create databases.
"""

import asyncio
import os
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import DocumentChunk
from app.rag.evaluation.adapters.sqlalchemy_evaluation_repository import (
    SQLAlchemyEvaluationRepository,
)
from app.rag.evaluation.models.answer_scores import AnswerScores
from app.rag.evaluation.models.golden_entry import GoldenEntry
from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun
from app.rag.evaluation.use_cases.evaluate_answers import EvaluateAnswersUseCase
from tests.database import engine_for, run_python, temporary_database

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"
)

VECTOR = [1.0] + [0.0] * 383


@pytest.fixture(scope="module")
def database():
    with temporary_database() as name:
        yield name


def in_session(database, scenario):
    async def run():
        engine = engine_for(database)
        try:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                return await scenario(session)
        finally:
            await engine.dispose()

    return asyncio.run(run())


async def table_names(session):
    rows = await session.execute(
        text("select tablename from pg_tables where schemaname = 'public'")
    )
    return set(rows.scalars())


class FakeEmbedder:
    def encode(self, **_kwargs):
        return np.array(VECTOR)


class FakeReranker:
    def predict(self, pairs):
        return [1.0 for _ in pairs]


class FakeLlm:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_kwargs):
        message = SimpleNamespace(content="respuesta")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeJudge:
    async def score(self, **_kwargs):
        return AnswerScores(1.0, 0.8, 0.6, 0.4)


def new_run():
    return RagEvaluationRun(
        llm_model="llm",
        embedding_model="embedder",
        reranker_model="reranker",
        top_k=5,
        top_n=3,
    )


def test_the_migrations_replace_the_legacy_table(database):
    async def scenario(session):
        return await table_names(session)

    names = in_session(database, scenario)
    assert {"rag_evaluation_runs", "rag_evaluation_results"} <= names
    assert "evaluation_runs" not in names


def test_the_last_migrations_can_be_reverted_and_applied_again(database):
    async def scenario(session):
        return await table_names(session)

    run_python(database, "alembic", "downgrade", "1bb6965cd156")
    reverted = in_session(database, scenario)
    run_python(database, "alembic", "upgrade", "head")

    assert "evaluation_runs" in reverted
    assert "rag_evaluation_runs" not in reverted


def test_a_limited_evaluation_is_persisted_with_its_four_metrics(database):
    entries = [
        GoldenEntry(id=f"q{n:03d}", question="?", evidence=(), reference="ref")
        for n in (1, 2, 3)
    ]

    async def scenario(session):
        chunks = PGVectorDocumentRepository(session=session)
        chunk = DocumentChunk(
            content="contexto",
            metadata={"document_id": "a.md", "start_index": 0},
            embeddings=VECTOR,
        )
        await chunks.upsert_batch([chunk], ingestion_id=uuid.uuid4())
        await chunks.commit()

        repository = SQLAlchemyEvaluationRepository(session)
        use_case = EvaluateAnswersUseCase(
            FakeEmbedder(),
            FakeReranker(),
            chunks,
            FakeLlm(),
            FakeJudge(),
            repository,
        )
        run_id = await use_case.execute(entries, new_run(), limit=2)
        return await repository.list_results(run_id)

    results = in_session(database, scenario)

    assert [r.question_id for r in results] == ["q001", "q002"]
    stored = results[0]
    assert stored.contexts == ["contexto"]
    assert (
        stored.faithfulness,
        stored.answer_relevancy,
        stored.context_precision,
        stored.context_recall,
    ) == (1.0, 0.8, 0.6, 0.4)


def test_deleting_a_run_deletes_its_results(database):
    async def scenario(session):
        repository = SQLAlchemyEvaluationRepository(session)
        run = await repository.create_run(new_run())
        await repository.save_result(
            RagEvaluationResult(
                run_id=run.id,
                question_id="q001",
                question="?",
                reference="ref",
                answer="answer",
                contexts=[],
            )
        )
        await session.delete(run)
        await session.commit()
        return await session.scalar(
            select(func.count())
            .select_from(RagEvaluationResult)
            .where(RagEvaluationResult.run_id == run.id)
        )

    assert in_session(database, scenario) == 0
