from typing import Annotated

from fastapi import APIRouter, Depends
from llama_index.core import VectorStoreIndex

from app.core.dependencies import get_vector_index
from app.rag.schemas import PromptRequest, PromptResponse
from app.rag.service import retrieve_documents

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", response_model=PromptResponse, status_code=200, summary="Perform RAG")
async def perform_rag(
    request: PromptRequest,
    index_vector: Annotated[VectorStoreIndex, Depends(get_vector_index)],
):
    return await retrieve_documents(request=request, vector_index=index_vector)
