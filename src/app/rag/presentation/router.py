from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.core.exceptions import IngestionAlreadyRunningError
from app.core.shared import AnswerQueryInput
from app.rag.domain.models import IngestionSummary
from app.rag.presentation.dependencies import (
    get_answer_query,
    get_ingest_pipeline,
)
from app.rag.use_cases.answer_query import AnswerQueryUseCase
from app.rag.use_cases.streaming_ingest_pipeline import StreamingIngestPipeline

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("", status_code=200, summary="Perform RAG")
async def answer_query(
    use_case: Annotated[AnswerQueryUseCase, Depends(get_answer_query)],
    query: str = Body(),
):
    chunks = await use_case.execute(AnswerQueryInput(query=query))
    return StreamingResponse(content=chunks, media_type="text/plain")


@router.post(path="/ingest", status_code=200, summary="Ingest documents")
async def ingest_documents(
    use_case: Annotated[
        StreamingIngestPipeline,
        Depends(get_ingest_pipeline),
    ],
) -> IngestionSummary:
    """Ingests the markdown documents, or fails with 409 if a run is in progress."""
    try:
        return await use_case.execute()
    except IngestionAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
