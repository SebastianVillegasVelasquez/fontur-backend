from collections.abc import Callable
from dataclasses import dataclass

from langchain_text_splitters import TextSplitter
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.lab_evaluation.domain.strategies import (
    build_strategy_table_name,
    parameterless_strategies,
    parameters,
    strategies,
)
from app.rag.domain.ingestion import CHUNK_OVERLAP, CHUNK_SIZE, build_text_splitter
from app.rag.domain.models import DocumentChunkORM, build_chunk_model


@dataclass(frozen=True, slots=True)
class ChunkingConfiguration:
    """A way of cutting the documents, with its own table of chunks.

    'chunk_size' and 'chunk_overlap' are characters, None when the strategy uses
    the defaults of its library.
    """

    id: str
    strategy: str
    chunk_size: int | None
    chunk_overlap: int | None
    is_production: bool
    build_splitter: Callable[[], TextSplitter]
    model: type[DocumentChunkORM]


def _laboratory() -> list[ChunkingConfiguration]:
    found = []
    for strategy, factory in strategies.items():
        options = (
            [{"chunk_size": None, "chunk_overlap": None}]
            if strategy in parameterless_strategies
            else list(parameters.values())
        )
        for option in options:
            arguments = {k: v for k, v in option.items() if v is not None}
            found.append(
                ChunkingConfiguration(
                    id="-".join([strategy, *(str(v) for v in arguments.values())]),
                    strategy=strategy,
                    is_production=False,
                    build_splitter=lambda f=factory, a=arguments: f(**a),
                    model=build_chunk_model(  # ty: ignore[invalid-argument-type]
                        build_strategy_table_name(strategy, **option)
                    ),
                    **option,
                )
            )
    return found


PRODUCTION = ChunkingConfiguration(
    id=f"recursive-{CHUNK_SIZE}-{CHUNK_OVERLAP}",
    strategy="recursive",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    is_production=True,
    build_splitter=build_text_splitter,
    model=DocumentChunkORM,
)

CONFIGURATIONS: dict[str, ChunkingConfiguration] = {
    configuration.id: configuration for configuration in (PRODUCTION, *_laboratory())
}


async def count_chunks(session: AsyncSession) -> dict[str, int]:
    """Counts the chunks per configuration, 0 when its table does not exist yet."""
    tables = set(
        await session.scalars(
            text("select tablename from pg_tables where schemaname = current_schema()")
        )
    )
    counts = {}
    for configuration in CONFIGURATIONS.values():
        counts[configuration.id] = 0
        if configuration.model.__tablename__ in tables:
            query = select(func.count()).select_from(configuration.model)
            counts[configuration.id] = (await session.execute(query)).scalar_one()
    return counts
