from collections.abc import AsyncGenerator, Callable

import structlog
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.utils import DATA_DIR
from app.lab_evaluation.domain.strategies import (
    build_strategy_table_name,
    parameterless_strategies,
    parameters,
    strategies,
)
from app.lab_evaluation.presentation.schemas import StrategyEvaluation
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import build_chunk_model
from app.rag.use_cases.streaming_ingest_pipeline import StreamingIngestPipeline
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)

logger = structlog.get_logger(__name__)


async def evaluate_chunking_strategies() -> AsyncGenerator[StrategyEvaluation, None]:
    """Builds every strategy/parameter combination to be ingested.

    Parameterless strategies are yielded only once.

    Yields:
        One 'StrategyEvaluation' per combination, each holding an already
        instantiated text splitter.
    """
    for strategy_name, factory in strategies.items():
        if strategy_name in parameterless_strategies:
            logger.info("Evaluating chunking strategy", strategy=strategy_name)
            yield StrategyEvaluation(
                strategy_name=strategy_name,
                chunk_size=None,
                chunk_overlap=None,
                strategy=factory(),
            )
            continue

        for parameter_name, parameter_values in parameters.items():
            logger.info(
                "Evaluating chunking strategy",
                strategy=strategy_name,
                parameters=parameter_name,
                values=parameter_values,
            )
            yield StrategyEvaluation(
                strategy_name=strategy_name,
                chunk_size=parameter_values["chunk_size"],
                chunk_overlap=parameter_values["chunk_overlap"],
                strategy=factory(**parameter_values),
            )


def build_run_ingestion(
    embedding_model: SentenceTransformer, engine: AsyncEngine
) -> Callable:
    """Builds the background job that ingests every chunking strategy.

    Args:
        embedding_model: Model used to embed the chunks.
        engine: Engine the per-strategy tables are created and written with.

    Returns:
        An async callable with no arguments, ready for a background task.
    """

    async def run_strategies_ingest() -> None:
        """Ingests the documents once per strategy/parameter combination.

        Offline, one-time job: each combination is ingested into its own
        deterministic table (see 'build_strategy_table_name') using its text
        splitter as the chunking strategy. The table is created if missing.
        """
        async for value in evaluate_chunking_strategies():
            table_name = build_strategy_table_name(
                strategy_name=value.strategy_name,
                chunk_size=value.chunk_size,
                chunk_overlap=value.chunk_overlap,
            )
            model = build_chunk_model(table_name)
            async with engine.begin() as connection:
                await connection.run_sync(model.__table__.create, checkfirst=True)  # ty: ignore[unresolved-attribute]

            async with AsyncSession(engine, expire_on_commit=False) as session:
                pipeline = StreamingIngestPipeline(
                    embedding_model=embedding_model,
                    streaming_read_markdown_use_case=(
                        StreamingReadMarkdownFilesUseCase(base_dir=DATA_DIR)
                    ),
                    repository=PGVectorDocumentRepository(session=session, model=model),
                    splitter=value.strategy,
                )
                summary = await pipeline.execute()
            logger.info("Strategy ingested", table=table_name, chunks=summary.chunks)

    return run_strategies_ingest
