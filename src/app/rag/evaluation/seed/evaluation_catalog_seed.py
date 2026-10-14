from typing import Any

import structlog
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.rag.evaluation.domain.models import EvaluationCatalog

logger = structlog.get_logger(__name__)

# Chunking strategies offered in the catalog. 'strategy' is the registry key used
# by the ingestion code; 'parametrized' tells whether the strategy takes
# chunk_size/chunk_overlap (False means a single row with NULL chunk values).
STRATEGIES: list[dict[str, Any]] = [
    {
        "strategy": "simple",
        "description": "Cortes de tamaño fijo",
        "parametrized": True,
    },
    {
        "strategy": "sentence",
        "description": "Agrupa por cercanía y oraciones",
        "parametrized": True,
    },
    {
        "strategy": "recursive",
        "description": "Respeta parrafos y oraciones",
        "parametrized": False,
    },
]

# Chunk parameter sets (low / medium / high) applied to every parametrized strategy.
PARAMETERS: list[dict[str, int]] = [
    {"chunk_size": 512, "chunk_overlap": 100},
    {"chunk_size": 1024, "chunk_overlap": 200},
    {"chunk_size": 2048, "chunk_overlap": 300},
]

# Placeholder for strategies that do not use chunk parameters.
NO_PARAMETERS: dict[str, None] = {"chunk_size": None, "chunk_overlap": None}


def build_catalog_rows() -> list[dict[str, Any]]:
    """
    Builds the rows to seed from the cartesian product of STRATEGIES and PARAMETERS.

    Strategies flagged as not parametrized (e.g. 'recursive') produce a single
    row with NULL chunk values instead of one row per parameter set.

    :return: List of dicts, one per row of the evaluation_catalog table.
    """
    rows: list[dict[str, Any]] = []

    for strategy in STRATEGIES:
        options = PARAMETERS if strategy["parametrized"] else [NO_PARAMETERS]

        for option in options:
            rows.append(
                {
                    "strategy": strategy["strategy"],
                    "description": strategy["description"],
                    **option,
                }
            )

    return rows


async def seed_evaluation_catalog(engine: AsyncEngine) -> None:
    """
    Inserts the evaluation catalog rows, skipping the ones that already exist.

    Idempotent: the unique constraint plus ON CONFLICT DO NOTHING lets the
    database resolve duplicates, so it is safe to run on every startup and
    from several workers/containers at once.

    :param engine: Async engine used to open the session.
    :return: None
    """
    rows = build_catalog_rows()

    # Targets the named unique constraint; it is declared with NULLS NOT DISTINCT
    # so rows with NULL chunk values (e.g. 'recursive') are also detected as duplicates.
    query = insert(EvaluationCatalog).on_conflict_do_nothing(
        constraint="uq_eval_catalog_strategy_params"
    )

    async with AsyncSession(bind=engine, expire_on_commit=False) as session:
        # Passing a list of dicts runs an executemany and applies the ORM
        # column defaults (uuid7 id, created_at) to every row.
        await session.execute(query, rows)
        await session.commit()

    logger.info("evaluation_catalog_seeded", rows_attempted=len(rows))
