from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from llama_index.core import VectorStoreIndex

from app.core.dependencies import get_vector_index
from app.rag.schemas import PromptRequest
from app.rag.services import response_user_query

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def perform_rag(
    request: PromptRequest,
    vector_index: Annotated[VectorStoreIndex, Depends(get_vector_index)],
):
    return StreamingResponse(
        response_user_query(request=request, index=vector_index),
        media_type="text/plain",
    )
