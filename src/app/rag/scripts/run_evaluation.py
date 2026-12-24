"""Command line entry point that measures retrieval against the golden set.

Run it with:

    python -m app.rag.scripts.run_evaluation
"""

import asyncio
import logging
import sys

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_config
from app.core.database import build_async_engine
from app.core.models import build_embedding_model, build_reranker_model
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.evaluation.adapters.jsonl_golden_set import load_golden_set
from app.rag.evaluation.use_cases.evaluate_retrieval import (
    EvaluateRetrievalUseCase,
    RetrievalReport,
    StageMetrics,
)


def format_report(report: RetrievalReport) -> str:
    def stage(name: str, metrics: StageMetrics) -> str:
        return (
            f"{name:<10} hit@1 {metrics.hit_at_1:.3f}  "
            f"hit@{metrics.k} {metrics.hit_at_k:.3f}  MRR {metrics.mrr:.3f}"
        )

    lines = ["id     search  rerank  question"]
    lines += [
        f"{q.id:<6} {q.retrieval_rank or '-':^6}  {q.rerank_rank or '-':^6}  "
        f"{q.question}"
        for q in report.questions
    ]
    lines += [
        "",
        f"Questions: {len(report.questions)}",
        stage("search", report.retrieval),
        stage("rerank", report.rerank),
    ]
    return "\n".join(lines)


async def main() -> None:
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    config = get_config()
    entries = load_golden_set()
    embedding_model = build_embedding_model(config, structlog.get_logger())
    reranker = build_reranker_model(config)
    engine = build_async_engine(config=config)

    try:
        async with AsyncSession(engine) as session:
            report = await EvaluateRetrievalUseCase(
                embedding_model=embedding_model,
                reranker=reranker,
                repository=PGVectorDocumentRepository(session=session),
                top_n=config.RERANKER_TOP_N,
                similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
                min_coverage=config.MIN_COVERAGE,
            ).execute(entries)
    finally:
        await engine.dispose()

    print(format_report(report))


if __name__ == "__main__":
    asyncio.run(main())
