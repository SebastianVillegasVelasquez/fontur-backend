"""The evaluation with real models, real Postgres and the real Groq judge.

It spends LLM quota: one golden question and two controlled cases. Run it with
RUN_E2E=1, the PGVECTOR_* variables and LLM_KEY.
"""

import asyncio
import os
import re
import uuid

import pytest
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_config
from app.core.models import build_embedding_model
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.evaluation.adapters.ragas_answer_judge import (
    E5RagasEmbedding,
    RagasAnswerJudge,
    build_judge_llm,
)
from app.rag.evaluation.models.orm import RagEvaluationResult
from app.rag.evaluation.use_cases.evaluate_answers import METRICS
from app.rag.use_cases.streaming_ingest_pipeline import (
    StreamingIngestPipeline,
    build_file_readers,
)
from tests.database import engine_for, run_python, temporary_database

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_E2E") != "1", reason="set RUN_E2E=1 to run (uses LLM quota)"
)

DOCUMENT = """# El curso

Cada unidad te lleva por tres momentos: Preparar el viaje, Vivir la experiencia
y Promover el destino.
"""


@pytest.fixture(scope="module")
def embedding_model():
    return build_embedding_model(get_config(), structlog.get_logger())


def test_the_command_scores_and_persists_a_limited_run(embedding_model, tmp_path):
    (tmp_path / "curso.md").write_text(DOCUMENT, encoding="utf-8")

    async def ingest(database):
        engine = engine_for(database)
        async with AsyncSession(engine) as session:
            await StreamingIngestPipeline(
                embedding_model=embedding_model,
                read_use_cases=build_file_readers(tmp_path),
                repository=PGVectorDocumentRepository(session=session),
            ).execute()
        await engine.dispose()

    async def stored_results(database):
        engine = engine_for(database)
        async with AsyncSession(engine) as session:
            rows = list(await session.scalars(select(RagEvaluationResult)))
        await engine.dispose()
        return rows

    with temporary_database() as database:
        asyncio.run(ingest(database))
        output = run_python(
            database, "app.rag.scripts.run_answer_evaluation", "--limit", "1"
        )
        results = asyncio.run(stored_results(database))

    run_id = uuid.UUID(re.search(r"run (\S+)", output).group(1))
    (result,) = results
    assert (result.run_id, result.question_id) == (run_id, "q001")
    assert result.error is None
    assert result.answer
    assert result.contexts
    for metric in METRICS:
        assert 0.0 <= getattr(result, metric) <= 1.000001, metric


def test_the_metrics_tell_a_good_answer_from_a_bad_one(embedding_model):
    config = get_config()
    judge = RagasAnswerJudge(
        llm=build_judge_llm(config.LLM_KEY, config.LLM_MODEL),
        embeddings=E5RagasEmbedding(embedding_model),
    )
    question = "¿Cuánto necesito para aprobar la evaluación final?"
    reference = "Necesitas mínimo 80 de 100."
    relevant = ["Para aprobar la evaluación final necesitas mínimo 80 de 100."]
    unrelated = ["El avistamiento de aves se practica al amanecer."]

    async def scenario():
        good = await judge.score(
            question, "Necesitas mínimo 80 de 100.", relevant, reference
        )
        bad = await judge.score(
            question,
            "Los colibríes viven en los bosques de niebla.",
            unrelated,
            reference,
        )
        return good, bad

    good, bad = asyncio.run(scenario())

    assert (good.error, bad.error) == (None, None)
    for metric in METRICS:
        assert getattr(good, metric) > getattr(bad, metric), (metric, good, bad)
