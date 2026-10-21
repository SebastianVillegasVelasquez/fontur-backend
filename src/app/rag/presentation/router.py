from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.groq import Groq

from app.core.config import _ProjectConfig
from app.core.dependencies import (
    get_llm,
    get_project_config,
    get_reranker,
    get_vector_index,
)
from app.rag.domain.services import response_user_query_use_case
from app.rag.presentation.schemas import PromptRequest

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def perform_rag(
    request: PromptRequest,
    vector_index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
    reranker: Annotated[SentenceTransformerRerank, Depends(get_reranker)],
    llm: Annotated[Groq, Depends(get_llm)],
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
):
    return StreamingResponse(
        response_user_query_use_case(
            request=request,
            index=vector_index,
            reranker=reranker,
            llm=llm,
            similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
        ),
        media_type="text/plain",
    )


# TODO: Move this endpoint to lab-evaluation
# @router.post(
#     "/chunk/eval", status_code=200, summary="Test different chunking strategies"
# )
# async def test_chunk_strategies(
#     request: EvaluationPromptRequest,
#     reranker: Annotated[SentenceTransformerRerank, Depends(get_reranker)],
# ):
#     return StreamingResponse(
#         evaluate_prompt_with_strategy(request=request, reranker=reranker),
#         media_type="text/plain",
#     )
