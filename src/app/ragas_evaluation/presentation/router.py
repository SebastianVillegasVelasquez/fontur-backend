from typing import Annotated

from fastapi import Depends
from fastapi.routing import APIRouter
from groq import AsyncGroq
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.core.dependencies import (
    get_async_session,
    get_embedding_model,
    get_llm,
    get_pgvector_repository,
    get_project_config,
    get_reranker,
)
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.ragas_evaluation.domain.services import run_evaluation

router = APIRouter(prefix="/ragas", tags=["eval"])


@router.get("")
async def start_evaluation(
    repository: Annotated[PGVectorDocumentRepository, Depends(get_pgvector_repository)],
    embedding_model: Annotated[SentenceTransformer, Depends(get_embedding_model)],
    session: Annotated[AsyncSession, Depends(get_async_session)],
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
    reranker: Annotated[CrossEncoder, Depends(get_reranker)],
    rag_llm: Annotated[AsyncGroq, Depends(get_llm)],
):
    return await run_evaluation(
        repository=repository,
        embedding_model=embedding_model,
        session=session,
        config=config,
        reranker=reranker,
        rag_llm=rag_llm,
    )


@router.get("/health")
def evaluate_query():
    return {"status": "ok"}
