from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank

from app.core.dependencies import get_reranker, get_vector_index
from app.rag.domain.services import response_user_query
from app.rag.evaluation.domain.services import evaluate_prompt_with_strategy
from app.rag.evaluation.schemas import EvaluationPromptRequest
from app.rag.presentation.schemas import PromptRequest

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def perform_rag(
    request: PromptRequest,
    vector_index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
    reranker: Annotated[SentenceTransformerRerank, Depends(get_reranker)],
):
    return StreamingResponse(
        response_user_query(request=request, index=vector_index, reranker=reranker),
        media_type="text/plain",
    )


@router.post(
    "/chunk/eval", status_code=200, summary="Test different chunking strategies"
)
async def test_chunk_strategies(
    request: EvaluationPromptRequest,
    reranker: Annotated[SentenceTransformerRerank, Depends(get_reranker)],
):
    return StreamingResponse(
        evaluate_prompt_with_strategy(request=request, reranker=reranker),
        media_type="text/plain",
    )
