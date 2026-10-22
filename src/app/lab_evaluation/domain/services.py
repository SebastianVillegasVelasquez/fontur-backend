from collections.abc import AsyncGenerator, Sequence
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import iterate_in_threadpool

from app.core.config import _ProjectConfig
from app.core.database import build_pgvector_store
from app.core.exceptions import UnknownChunkingStrategyError
from app.lab_evaluation.domain.models import EvaluationCatalog
from app.lab_evaluation.domain.strategy_ingestor import (
    build_strategy_table_name,
    strategies,
)
from app.lab_evaluation.presentation.schemas import (
    EvaluationPromptRequest,
    LabEvaluationCatalog,
)
from app.rag.domain.retrieval import rerank_nodes, retrieve
from app.rag.domain.synthesis import build_synthesizer


def _ensure_known_strategy(strategy_name: str) -> None:
    """Validates that 'strategy_name' exists in the 'strategies' mapping.

    This mapping is also the source of truth used by the offline ingestion
    job ('strategy_ingestor.get_chunking_strategies'), so a name that is not
    registered there could never have been ingested either.

    Args:
        strategy_name: Key to look up in 'strategies'.

    Raises:
        UnknownChunkingStrategyError: If 'strategy_name' is not registered.
    """
    if strategy_name not in strategies:
        raise UnknownChunkingStrategyError(
            f"Unknown chunking strategy '{strategy_name}'. "
            f"Available strategies: {sorted(strategies.keys())}."
        )


async def build_dynamic_vector_store(
    config: _ProjectConfig,
    strategy_name: str,
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> PGVectorStore:
    """Builds the 'PGVectorStore' for a specific strategy/parameter combination.

    This does not create or ingest anything, it only resolves the same
    deterministic table name the ingestion job used
    ('build_strategy_table_name') and points a 'PGVectorStore' at it. If the
    combination was never ingested, the table simply won't exist yet and
    reading from it will fail downstream, not here.

    Args:
        config: Project configuration with the database settings.
        strategy_name: Key from the 'strategies' mapping (e.g. 'sentence').
        chunk_size: Chunk size used by the strategy.
        chunk_overlap: Chunk overlap used by the strategy.

    Returns:
        PGVectorStore pointed at the strategy's table.

    Raises:
        UnknownChunkingStrategyError: If 'strategy_name' is not registered.
    """
    _ensure_known_strategy(strategy_name)

    table_name = build_strategy_table_name(
        strategy_name=strategy_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return await build_pgvector_store(config=config, table_name=table_name)


async def build_dynamic_index(
    config: _ProjectConfig,
    embedding_model: Any,
    strategy_name: str,
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> VectorStoreIndex:
    """Builds a 'VectorStoreIndex' for a specific strategy/parameter combination.

    Unlike 'app.core.database.connect_to_index' (built once at startup and
    cached in 'app.state'), this is built fresh on every call, because the
    target table depends on parameters that only arrive with the request.
    It only reads the embeddings already ingested for that combination, it
    never writes to the table.

    Args:
        config: Project configuration with the database settings.
        embedding_model: Embedding model loaded once at startup.
        strategy_name: Key from the 'strategies' mapping (e.g. 'sentence').
        chunk_size: Chunk size used by the strategy.
        chunk_overlap: Chunk overlap used by the strategy.

    Returns:
        VectorStoreIndex backed by the strategy's existing table.

    Raises:
        UnknownChunkingStrategyError: If 'strategy_name' is not registered.
    """
    vector_store: PGVectorStore = await build_dynamic_vector_store(
        config=config,
        strategy_name=strategy_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model,
        use_async=True,
    )


async def evaluate_prompt_with_strategy(
    request: "EvaluationPromptRequest",
    reranker: SentenceTransformerRerank,
    llm: Any,
    embedding_model: Any,
    config: _ProjectConfig,
) -> AsyncGenerator[str, None]:
    """Streams the RAG response for 'request.query' using the requested chunking strategy.

    Uses the requested chunking strategy's own pgvector table instead of the
    app's default index. Mirrors the default RAG pipeline (retrieval +
    synthesis + streaming); the only difference is where the 'VectorStoreIndex'
    comes from.

    Args:
        request: EvaluationPromptRequest with the query and the chunking
            strategy/parameters to test.
        reranker: SentenceTransformerRerank, loaded once at startup.
        llm: The LLM built once at startup.
        embedding_model: Embedding model loaded once at startup.
        config: Project configuration.

    Yields:
        Response chunks as they are synthesized.

    Raises:
        UnknownChunkingStrategyError: If 'request.strategy_name' is not registered.
    """
    index: VectorStoreIndex = await build_dynamic_index(
        config=config,
        embedding_model=embedding_model,
        strategy_name=request.strategy_name,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )

    nodes = await retrieve(vector_index=index, query=request.query)
    nodes = rerank_nodes(
        nodes=nodes,
        query=request.query,
        reranker=reranker,
        similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
    )
    synthesizer = build_synthesizer(llm=llm)
    response = synthesizer.synthesize(query=request.query, nodes=nodes)

    async for chunk in iterate_in_threadpool(response.response_gen):
        yield chunk


async def get_catalog_from_db(session: AsyncSession) -> list[LabEvaluationCatalog]:
    """Return the catalog lab to test the RAG.

    Args:
        session: AsyncSession for database operations.

    Returns:
        List of evaluation catalog entries from the database.
    """
    from sqlalchemy import select

    query = select(EvaluationCatalog)
    catalog: Sequence[EvaluationCatalog] = (
        (await session.execute(query)).scalars().all()
    )
    return _map_to_lab_catalog(data=list(catalog))


def _map_to_lab_catalog(
    data: list[EvaluationCatalog],
) -> list[LabEvaluationCatalog]:
    """Maps ORM models to the API schema.

    Args:
        data: List of EvaluationCatalog ORM models.

    Returns:
        List of LabEvaluationCatalog schema models.
    """
    return [LabEvaluationCatalog.model_validate(row) for row in data]
