"""Command line entry point that ingests the data directory.

Run it with:

    python -m app.rag.scripts.run_ingestion
"""

import asyncio
import logging
import sys

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from tqdm import tqdm

from app.core.config import get_config
from app.core.database import build_async_engine
from app.core.exceptions import IngestionAlreadyRunningError
from app.core.models import build_embedding_model
from app.core.utils import DATA_DIR
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import IngestionSummary
from app.rag.use_cases.streaming_ingest_pipeline import (
    StreamingIngestPipeline,
    build_file_readers,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ALREADY_RUNNING = 2

_BAR_FORMAT = "{l_bar}{bar}| {n_fmt}/{total_fmt} files [{elapsed}<{remaining}]"


async def run_with_progress(pipeline: StreamingIngestPipeline) -> IngestionSummary:
    """Runs an ingestion while showing a percentage bar on the console.

    The bar advances once per file handled, including the ones that are
    skipped, so it always reaches 100%.

    Args:
        pipeline: Pipeline to run.

    Returns:
        Counts of the documents and chunks written.
    """
    total = await asyncio.to_thread(pipeline.count_files)
    with tqdm(
        total=total, unit="file", desc="Ingesting", bar_format=_BAR_FORMAT
    ) as bar:
        return await pipeline.execute(on_file_done=lambda: bar.update(1))


async def main() -> int:
    """Builds the dependencies, runs the ingestion and returns the exit code."""
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    config = get_config()
    engine = build_async_engine(config=config)

    try:
        print("Loading the embedding model...")
        embedding_model = await asyncio.to_thread(
            build_embedding_model, config, structlog.get_logger()
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            pipeline = StreamingIngestPipeline(
                embedding_model=embedding_model,
                read_use_cases=build_file_readers(DATA_DIR),
                repository=PGVectorDocumentRepository(session=session),
            )
            try:
                summary = await run_with_progress(pipeline)
            except IngestionAlreadyRunningError:
                print("Another ingestion is already running.", file=sys.stderr)
                return EXIT_ALREADY_RUNNING
            except Exception as error:
                await session.rollback()
                print(f"Ingestion failed: {error}", file=sys.stderr)
                return EXIT_FAILED
    finally:
        await engine.dispose()

    print(f"Done: {summary.documents} documents, {summary.chunks} chunks.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
