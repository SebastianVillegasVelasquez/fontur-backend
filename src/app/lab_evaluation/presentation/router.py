from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.responses import PlainTextResponse, StreamingResponse
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.dependencies import (
    get_async_engine,
    get_async_session,
    get_embedding_model,
)
from app.core.schemas import ErrorResponse, StatusResponse
from app.lab_evaluation.domain.services import get_catalog_from_db
from app.lab_evaluation.domain.strategy_ingestor import (
    build_run_ingestion,
)
from app.lab_evaluation.presentation.dependencies import (
    get_lab_answer_query,
    get_strategy_feedback_use_case,
)
from app.lab_evaluation.presentation.schemas import (
    EvaluationPromptRequest,
    LabEvaluationCatalog,
    StrategyFeedBackRequest,
)
from app.lab_evaluation.use_cases.lab_answer_query import (
    LabAnswerQuery,
    LabAnswerQueryInput,
)
from app.lab_evaluation.use_cases.strategy_feedback import StrategyFeedBackUseCase
from app.rag_ops.security import OPERATOR_RESPONSES, require_operator

router = APIRouter(prefix="/lab", tags=["lab"])


@router.get("/catalog", status_code=200)
async def get_catalog(
    session: Annotated[AsyncSession, Depends(get_async_session)],
) -> list[LabEvaluationCatalog]:
    return await get_catalog_from_db(session=session)


@router.post(
    "/evaluation",
    status_code=200,
    summary="Test different chunking strategies",
    response_class=PlainTextResponse,
    response_description="The answer, streamed as it is generated.",
    responses={400: {"model": ErrorResponse, "description": "Unknown strategy."}},
)
async def test_chunk_strategies(
    request: EvaluationPromptRequest,
    use_case: Annotated[LabAnswerQuery, Depends(get_lab_answer_query)],
):
    chunks = use_case.execute(
        LabAnswerQueryInput(
            query=request.query,
            strategy_name=request.strategy_name,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            top_k=request.top_k,
        )
    )
    return StreamingResponse(content=chunks, media_type="text/plain")


@router.post(
    path="/ingest/strategies",
    status_code=202,
    summary="Ingest the available strategies",
    dependencies=[Depends(require_operator)],
    responses=OPERATOR_RESPONSES,
)
async def ingest_strategies(
    background: BackgroundTasks,
    embedding_model: Annotated[SentenceTransformer, Depends(get_embedding_model)],
    engine: Annotated[AsyncEngine, Depends(get_async_engine)],
) -> StatusResponse:
    background.add_task(
        build_run_ingestion(embedding_model=embedding_model, engine=engine)
    )
    return {"status": "started"}


@router.post(
    path="/feedback", status_code=201, summary="Relation feedback using strategy option"
)
async def save_feedback(
    data: StrategyFeedBackRequest,
    use_case: Annotated[
        StrategyFeedBackUseCase, Depends(get_strategy_feedback_use_case)
    ],
) -> str:

    response = await use_case.execute(data=data)

    return response
