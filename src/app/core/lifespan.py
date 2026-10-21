import time
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI

from app.core.config import get_config
from app.core.database import build_async_engine, connect_to_index
from app.core.logging import configure_logging
from app.core.models import (
    build_embedding_model,
    build_llm_model,
    build_reranker_model,
)
from app.lab_evaluation.seed.evaluation_catalog_seed import seed_evaluation_catalog


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.config = get_config()
    configure_logging()

    logger: Any = structlog.get_logger()

    logger.info("Turning on the system!")

    logger.info("Loading the embedding model...")

    start = time.perf_counter()

    app.state.embedding_model = build_embedding_model(
        config=app.state.config, logger=logger
    )

    duration = time.perf_counter() - start

    logger.info(
        "embedding_model_loaded",
        model=app.state.config.EMBEDDING_MODEL,
        duration_seconds=round(duration, 2),
    )

    logger.info("Loading the reranker model...")
    start = time.perf_counter()
    app.state.reranker = build_reranker_model(config=app.state.config)
    duration = time.perf_counter() - start
    logger.info(
        "reranker_model_loaded",
        model=app.state.config.RERANKER_MODEL,
        duration_seconds=round(duration, 2),
    )

    logger.info("Building the llm model...")
    app.state.llm = build_llm_model(config=app.state.config)

    try:
        app.state.vector_index = await connect_to_index(
            config=app.state.config,
            embedding_model=app.state.embedding_model,
            use_async=True,
        )
    except Exception as e:
        logger.error("vector_index_load_failed", error=str(e))

    try:
        app.state.async_engine = build_async_engine(config=app.state.config)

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
