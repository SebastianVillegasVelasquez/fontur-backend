from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.rag.presentation.dependencies import get_answer_query_use_case
from app.rag.presentation.schemas import PromptRequest
from app.rag.use_cases.answer_query import AnswerQueryUseCase

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def perform_rag(
    request: PromptRequest,
    use_case: Annotated[AnswerQueryUseCase, Depends(get_answer_query_use_case)],
):
    chunks = await use_case.execute(query=request.query)
    return StreamingResponse(content=chunks, media_type="text/plain")
