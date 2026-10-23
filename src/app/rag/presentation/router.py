from typing import Annotated

from fastapi import APIRouter, Body, Depends
from fastapi.responses import StreamingResponse

from app.core.shared import AnswerQueryInput
from app.rag.presentation.dependencies import get_answer_query
from app.rag.use_cases.answer_query import AnswerQueryUseCase

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def perform_rag(
    use_case: Annotated[AnswerQueryUseCase, Depends(get_answer_query)],
    query: str = Body(),
):
    chunks = await use_case.execute(AnswerQueryInput(query=query))
    return StreamingResponse(content=chunks, media_type="text/plain")
