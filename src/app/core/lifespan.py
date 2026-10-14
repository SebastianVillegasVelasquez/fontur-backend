import time
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI

from app.core.config import ProjectConfig
from app.core.database import build_async_engine
from app.core.logging import configure_logging
from app.rag.domain.services import connect_to_index
from app.rag.evaluation.seed.evaluation_catalog_seed import seed_evaluation_catalog


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()

    logger: Any = structlog.get_logger()

    logger.info("Turning on the system!")

    try:
        logger.info("Loading the embedding model...")
        start = time.perf_counter()
        app.state.embedding_model = ProjectConfig.embedding_model
        duration = time.perf_counter() - start
        logger.info(
            "embedding_model_loaded",
            model=ProjectConfig.EMBEDDING_MODEL,
            duration_seconds=round(duration, 2),
        )

    except ValueError as e:
        logger.error("embedding_model_load_failed", error=str(e))

    try:
        logger.info("Loading the reranker model...")
        start = time.perf_counter()
        app.state.reranker = ProjectConfig.reranker_model
        duration = time.perf_counter() - start
        logger.info(
            "reranker_model_loaded",
            model=ProjectConfig.RERANKER_MODEL,
            duration_seconds=round(duration, 2),
        )
    except Exception as e:
        logger.error("reranker_model_load_failed", error=str(e))

    try:
        app.state.vector_index = await connect_to_index(app.state.embedding_model)
    except Exception as e:
        logger.error("vector_index_load_failed", error=str(e))

    try:
        app.state.async_engine = build_async_engine()

    except ConnectionError as e:
        logger.error("Postgresql connection failed", error=str(e))

    await seed_evaluation_catalog(engine=app.state.async_engine)

    logger.info("System turned on successfully!")

    yield
    logger.info("Turning off the system...")

    logger.info("Deleting the HuggingFace model...")
    del app.state.embedding_model
    del app.state.reranker
    logger.info("Model deleted successfully!")
    logger.info("Closing the database connection...")
    await app.state.async_engine.dispose()
    logger.info("System turned off successfully!")
