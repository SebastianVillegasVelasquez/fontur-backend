from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends

from app.core.schemas import StatusResponse
from app.rag.evaluation.dependencies.evaluation_dependencies import (
    generate_golden_dependency,
)
from app.rag.evaluation.use_cases.golden_set_generator import GenerateGoldenSetUseCase
from app.rag_ops.security import OPERATOR_RESPONSES, require_operator

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get("/health")
def health() -> StatusResponse:
    return {"status": "ok"}


@router.post(
    "/",
    summary="Generate the golden set from the draft questions.",
    status_code=202,
    dependencies=[Depends(require_operator)],
    responses=OPERATOR_RESPONSES,
)
def evaluate_rag_against_golden_set(
    use_case: Annotated[GenerateGoldenSetUseCase, Depends(generate_golden_dependency)],
    background: BackgroundTasks,
) -> StatusResponse:
    background.add_task(use_case.execute)
    return {"status": "accepted"}
