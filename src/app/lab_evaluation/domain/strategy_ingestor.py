from collections.abc import AsyncGenerator, Callable

import structlog
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import get_config
from app.core.database import build_pgvector_store
from app.lab_evaluation.domain.strategies import (
    build_strategy_table_name,
    parameterless_strategies,
    parameters,
    strategies,
)
from app.lab_evaluation.presentation.schemas import StrategyEvaluation
from app.rag.scripts.ingest import run_ingestion

logger = structlog.get_logger(__name__)


async def evaluate_chunking_strategies() -> AsyncGenerator[StrategyEvaluation, None]:
    """
    Builds every strategy/parameter combination to be ingested.

    Yields one 'StrategyEvaluation' per combination, each holding an already
    instantiated node parser. Parameterless strategies are yielded only once.

    :return: AsyncGenerator yielding one StrategyEvaluation per combination.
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


def build_run_ingestion(embedding_model: HuggingFaceEmbedding) -> Callable:
    async def run_strategies_ingest() -> None:
        """
        Ingests the documents once per strategy/parameter combination.

        Offline, one-time job: each combination is ingested into its own
        deterministic table (see 'build_strategy_table_name') using its node
        parser as the chunking transformation.

        :return: None
        """

        config = get_config()

        async for value in evaluate_chunking_strategies():
            table_name = build_strategy_table_name(
                strategy_name=value.strategy_name,
                chunk_size=value.chunk_size,
                chunk_overlap=value.chunk_overlap,
            )
            instance: PGVectorStore = await build_pgvector_store(
                config=config, table_name=table_name
            )
            await run_ingestion(
                vector_store=instance,
                embedding_model=embedding_model,
                transformations=[value.strategy],
            )

    return run_strategies_ingest


# if __name__ == "__main__":
#     asyncio.run(run_strategies_ingest())
