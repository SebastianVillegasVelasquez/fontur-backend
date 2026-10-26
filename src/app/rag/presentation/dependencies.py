from typing import Annotated

from fastapi import Depends, Request

from app.core.dependencies import get_pgvector_repository
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.use_cases.answer_query import AnswerQueryUseCase
from app.rag.use_cases.streaming_ingest_pipeline import StreamingIngestPipeline
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)


def get_answer_query(
    request: Request,
    pgvector_repo: Annotated[
        PGVectorDocumentRepository, Depends(get_pgvector_repository)
    ],
) -> AnswerQueryUseCase:
    """Builds the answer-query use case from the startup objects and the request repository."""
    state = request.app.state
    return AnswerQueryUseCase(
        pgvector_repo=pgvector_repo,
        embedding_model=state.embedding_model,
        reranker=state.reranker,
        llm=state.llm,
        llm_model=state.config.LLM_MODEL,
        top_n=state.config.RERANKER_TOP_N,
        similarity_cutoff=state.config.RERANK_SIMILARITY_CUTOFF,
    )


def get_ingest_pipeline(
    request: Request,
    repository: Annotated[PGVectorDocumentRepository, Depends(get_pgvector_repository)],
) -> StreamingIngestPipeline:
    """Builds the ingestion pipeline with the model loaded at startup."""
    from app.core.utils import DATA_DIR

    state = request.app.state
    return StreamingIngestPipeline(
        embedding_model=state.embedding_model,
        streaming_read_markdown_use_case=StreamingReadMarkdownFilesUseCase(
            base_dir=DATA_DIR
        ),
        repository=repository,
    )
