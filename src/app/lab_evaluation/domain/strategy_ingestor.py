import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core.node_parser import (
    LangchainNodeParser,
    SentenceSplitter,
    SimpleNodeParser,
)
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import get_config
from app.core.database import build_pgvector_store
from app.core.models import build_embedding_model
from app.lab_evaluation.presentation.schemas import StrategyEvaluation
from app.rag.scripts.ingest import run_ingestion

logger = structlog.get_logger(__name__)


strategies: dict[str, Any] = {
    "simple": SimpleNodeParser,
    "sentence": SentenceSplitter,
    "recursive": {
        "func": lambda: LangchainNodeParser(RecursiveCharacterTextSplitter()),
        "is_done": False,
    },
}

parameters = {
    "low": {"chunk_size": 512, "chunk_overlap": 100},
    "medium": {"chunk_size": 1024, "chunk_overlap": 200},
    "high": {"chunk_size": 2048, "chunk_overlap": 300},
}


def build_strategy_table_name(
    strategy_name: str, chunk_size: int | None, chunk_overlap: int | None
) -> str:
    """
    Builds the deterministic pgvector table name for a chunking strategy.

    Both the ingestion side (this module) and the evaluation side
    (app.lab_evaluation.domain.services) must call this same function so a
    strategy picked at request time always resolves to the table that was
    actually ingested for it.

    :param strategy_name: Key from the 'strategies' mapping (e.g. 'sentence').
    :param chunk_size: Chunk size used by the strategy.
    :param chunk_overlap: Chunk overlap used by the strategy.
    :return: The pgvector table name for this strategy/parameter combination.
    """
    if not chunk_size and not chunk_overlap:
        return f"strategy_{strategy_name}"

    return f"strategy_{strategy_name}_size_{chunk_size}_overlap_{chunk_overlap}"


async def evaluate_chunking_strategies() -> AsyncGenerator[StrategyEvaluation, None]:
    """
    Builds every strategy/parameter combination to be ingested.

    This iterates the cartesian product of 'strategies' and 'parameters' and
    yields one 'StrategyEvaluation' per combination, each holding an already
    instantiated node parser ready to be used as an ingestion transformation.

    :return: AsyncGenerator yielding one StrategyEvaluation per combination.
    """

    for strategy_name, strategy in strategies.items():
        for parameter_name, parameter_values in parameters.items():
            logger.info(
                "Evaluating chunking strategy",
                strategy=strategy_name,
                parameters=parameter_name,
                values=parameter_values,
            )

            if strategy_name == "recursive":
                if strategy.get("is_done"):
                    continue
                yield StrategyEvaluation(
                    strategy_name=strategy_name,
                    chunk_size=None,
                    chunk_overlap=None,
                    strategy=strategy.get("func")(),
                )
            else:
                yield StrategyEvaluation(
                    strategy_name=strategy_name,
                    chunk_size=parameter_values.get("chunk_size", 0),
                    chunk_overlap=parameter_values.get("chunk_overlap", 0),
                    strategy=strategy(**parameter_values),
                )


async def run_strategies_ingest() -> None:
    """
    Ingests the documents once per strategy/parameter combination.

    For each 'StrategyEvaluation' this builds a 'PGVectorStore' pointed at
    its own deterministic table (via 'build_strategy_table_name') and runs
    the ingestion pipeline against it, this is the offline, one-time job
    that physically creates the embeddings the evaluation endpoint later
    reads from.

    :return: None
    """

    config = get_config()
    embedding_model = build_embedding_model(config=config, logger=logger)

    async for value in evaluate_chunking_strategies():
        table_name = build_strategy_table_name(
            strategy_name=value.strategy_name,
            chunk_size=value.chunk_size,
            chunk_overlap=value.chunk_overlap,
        )
        instance: PGVectorStore = await build_pgvector_store(
            config=config, table_name=table_name
        )
        await run_ingestion(vector_store=instance, embedding_model=embedding_model)


if __name__ == "__main__":
    asyncio.run(run_strategies_ingest())
