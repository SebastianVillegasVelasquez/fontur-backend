from typing import Annotated

from fastapi import Depends
from fastapi.routing import APIRouter
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.groq import Groq
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.core.dependencies import (
    get_async_session,
    get_llm,
    get_project_config,
    get_reranker,
    get_vector_index,
)
from app.ragas_evaluation.domain.services import run_evaluation

router = APIRouter(prefix="/eval", tags=["eval"])


@router.get("")
async def start_evaluation(
    index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
    session: Annotated[AsyncSession, Depends(get_async_session)],
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
    reranker: Annotated[SentenceTransformerRerank, Depends(get_reranker)],
    rag_llm: Annotated[Groq, Depends(get_llm)],
):
    return await run_evaluation(
        index=index,
        session=session,
        config=config,
        reranker=reranker,
        rag_llm=rag_llm,
    )


@router.get("/health")
def evaluate_query():
    return {"status": "ok"}
