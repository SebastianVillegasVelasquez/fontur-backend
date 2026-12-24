import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI

from app.core.config import get_config
from app.core.database import build_async_engine
from app.core.logging import configure_logging
from app.core.models import (
    build_embedding_model,
    build_llm_model,
    build_reranker_model,
)
from app.core.utils import DATA_DIR
from app.lab_evaluation.seed.evaluation_catalog_seed import seed_evaluation_catalog
from app.rag.evaluation.adapters.ragas_answer_judge import (
    E5RagasEmbedding,
    RagasAnswerJudge,
    build_judge_llm,
)
from app.rag_ops.evaluations.queue import EvaluationQueue
from app.rag_ops.ingestion.queue import IngestionQueue
from app.rag_ops.ingestion.source import DocumentSource
from app.rag_ops.query_recorder import QueryRecorder
from app.rag_ops.runner import JobRunner
from app.rag_ops.uploads.store import DraftStore


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.config = get_config()

    configure_logging()

    logger: Any = structlog.get_logger()

    logger.info("Turning on the system!")

    if not app.state.config.OPS_API_KEY:
        # The API answers as if the key were wrong, so this is the only notice.
        logger.warning("ops_api_key_not_configured", effect="operator routes closed")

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

    app.state.async_engine = build_async_engine(config=app.state.config)

    await seed_evaluation_catalog(engine=app.state.async_engine)
    app.state.query_recorder = QueryRecorder(engine=app.state.async_engine)
    app.state.document_source = DocumentSource(DATA_DIR)
    app.state.draft_store = DraftStore(Path(tempfile.gettempdir()) / "fontur-uploads")
    job_runner = JobRunner(
        engine=app.state.async_engine,
        queues=[
            IngestionQueue(
                engine=app.state.async_engine,
                source=app.state.document_source,
                embedding_model=app.state.embedding_model,
                embedding_model_name=app.state.config.EMBEDDING_MODEL,
            ),
            EvaluationQueue(
                engine=app.state.async_engine,
                embedding_model=app.state.embedding_model,
                reranker=app.state.reranker,
                # Patient with the rate limits: nobody is waiting for the answer.
                llm=app.state.llm.with_options(max_retries=10),
                judge=RagasAnswerJudge(
                    llm=build_judge_llm(
                        app.state.config.LLM_KEY, app.state.config.LLM_MODEL
                    ),
                    embeddings=E5RagasEmbedding(app.state.embedding_model),
                ),
            ),
        ],
    )
    job_runner.start()

    logger.info("System turned on successfully!")

    yield

    logger.info("Turning off the system...")
    await job_runner.stop()

    logger.info("Deleting the HuggingFace model...")
    del app.state.embedding_model
    del app.state.reranker
    logger.info("Model deleted successfully!")
    await app.state.query_recorder.flush()
    logger.info("Closing the database connection...")
    await app.state.async_engine.dispose()
    logger.info("System turned off successfully!")
