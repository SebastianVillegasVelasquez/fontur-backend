"""Command line entry point that scores the tutor answers and stores them.

Run it with:

    python -m app.rag.scripts.run_answer_evaluation
    python -m app.rag.scripts.run_answer_evaluation --limit 3
    python -m app.rag.scripts.run_answer_evaluation --resume <run_id>
"""

import argparse
import asyncio
import logging
import sys
import uuid
from datetime import UTC, datetime

import structlog
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from uuid6 import uuid7

from app.core.config import get_config
from app.core.database import build_async_engine
from app.core.models import (
    build_embedding_model,
    build_llm_model,
    build_reranker_model,
)
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.evaluation.adapters.jsonl_golden_set import (
    golden_set_version,
    load_golden_set,
)
from app.rag.evaluation.adapters.ragas_answer_judge import (
    E5RagasEmbedding,
    RagasAnswerJudge,
    build_judge_llm,
)
from app.rag.evaluation.adapters.sqlalchemy_evaluation_repository import (
    SQLAlchemyEvaluationRepository,
)
from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun
from app.rag.evaluation.use_cases.evaluate_answers import (
    METRICS,
    EvaluateAnswersUseCase,
)


def format_row(result: RagEvaluationResult) -> str:
    values = [getattr(result, name) for name in METRICS]
    cells = "  ".join("  -  " if v is None else f"{v:.3f}" for v in values)
    return f"{result.question_id}  {cells}"


def format_averages(results: list[RagEvaluationResult]) -> str:
    """Averages each metric over the questions where it could be computed."""
    lines = []
    for name in METRICS:
        values = [v for r in results if (v := getattr(r, name)) is not None]
        average = f"{sum(values) / len(values):.3f}" if values else "-"
        lines.append(f"{name:<18} {average}  ({len(values)}/{len(results)})")
    return "\n".join(lines)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


async def close_run(session: AsyncSession, run_id: uuid.UUID, status: str) -> None:
    """Records how the run ended, so the operators console can show it."""
    await session.execute(
        update(RagEvaluationRun)
        .where(RagEvaluationRun.id == run_id)
        .values(status=status, finished_at=datetime.now(UTC))
    )
    await session.commit()


async def main(resume: uuid.UUID | None, limit: int | None) -> None:
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    config = get_config()
    entries = load_golden_set()
    embedding_model = build_embedding_model(config, structlog.get_logger())
    run = RagEvaluationRun(
        id=uuid7(),
        llm_model=config.LLM_MODEL,
        embedding_model=config.EMBEDDING_MODEL,
        reranker_model=config.RERANKER_MODEL,
        top_k=5,
        top_n=config.RERANKER_TOP_N,
        similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
        dataset_version=golden_set_version(),
        question_count=len(entries[:limit]),
    )
    engine = build_async_engine(config=config)

    def show(result: RagEvaluationResult) -> None:
        print(format_row(result), flush=True)
        if result.error:
            print(result.error, file=sys.stderr, flush=True)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            repository = SQLAlchemyEvaluationRepository(session)
            use_case = EvaluateAnswersUseCase(
                embedding_model=embedding_model,
                reranker=build_reranker_model(config),
                chunks=PGVectorDocumentRepository(session=session),
                llm=build_llm_model(config).with_options(max_retries=10),
                judge=RagasAnswerJudge(
                    llm=build_judge_llm(config.LLM_KEY, config.LLM_MODEL),
                    embeddings=E5RagasEmbedding(embedding_model),
                ),
                results=repository,
            )
            # Printed before the slow work so an interrupted run can be resumed.
            print(f"run {resume or run.id}", flush=True)
            print("id    faith  relev  prec   recall", flush=True)
            try:
                run_id = await use_case.execute(
                    entries, run, resume, on_result=show, limit=limit
                )
            except BaseException:
                await session.rollback()
                await close_run(session, resume or run.id, "failed")
                raise
            await close_run(session, run_id, "completed")
            print(format_averages(await repository.list_results(run_id)))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=uuid.UUID, help="run id to complete")
    parser.add_argument(
        "--limit", type=positive_int, help="only the first N questions (default: all)"
    )
    arguments = parser.parse_args()
    asyncio.run(main(arguments.resume, arguments.limit))
