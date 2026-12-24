from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.core.dependencies import get_async_session, get_project_config
from app.rag_ops.evaluations import service
from app.rag_ops.evaluations.schemas import (
    CreateEvaluationRequest,
    DatasetResponse,
    EvaluationCase,
    EvaluationResponse,
)
from app.rag_ops.problems import problem_responses

Session = Annotated[AsyncSession, Depends(get_async_session)]

router = APIRouter(prefix="/evaluations")

NOT_FOUND = problem_responses(_404="The evaluation does not exist.")


@router.get("/dataset", summary="Golden set of the next evaluations")
def get_dataset() -> DatasetResponse:
    return service.describe_dataset()


@router.get("", summary="Evaluations, most recent first")
async def list_evaluations(
    session: Session, limit: Annotated[int, Query(ge=1, le=500)] = 100
) -> list[EvaluationResponse]:
    return (await service.list_runs(session))[:limit]


@router.post(
    "",
    status_code=202,
    summary="Evaluate one or more configurations",
    description="Spends LLM quota: see 'llm_calls_per_question' in the dataset.",
    responses=problem_responses(_409="A configuration is already being evaluated."),
)
async def create_evaluations(
    session: Session,
    body: CreateEvaluationRequest,
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
) -> list[EvaluationResponse]:
    return await service.create_runs(session, body, config)


@router.get("/{run_id}", summary="Result of an evaluation", responses=NOT_FOUND)
async def get_evaluation(session: Session, run_id: int) -> EvaluationResponse:
    return await service.describe_run(session, run_id)


@router.get(
    "/{run_id}/cases",
    summary="Answers of an evaluation, the worst first",
    responses=NOT_FOUND,
)
async def list_evaluation_cases(session: Session, run_id: int) -> list[EvaluationCase]:
    return await service.list_cases(session, run_id)


@router.post(
    "/{run_id}/cancel",
    status_code=202,
    summary="Cancel an evaluation",
    responses=NOT_FOUND | problem_responses(_409="It has already finished."),
)
async def cancel_evaluation(session: Session, run_id: int) -> EvaluationResponse:
    return await service.cancel_run(session, run_id)


@router.post(
    "/{run_id}/retry",
    status_code=202,
    summary="Complete the questions without every metric",
    responses=NOT_FOUND | problem_responses(_409="There is nothing to complete."),
)
async def retry_evaluation(session: Session, run_id: int) -> EvaluationResponse:
    return await service.retry_run(session, run_id)
