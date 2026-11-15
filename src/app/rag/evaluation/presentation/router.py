from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends

from app.rag.evaluation.dependencies.evaluation_dependencies import (
    generate_golden_dependency,
)
from app.rag.evaluation.use_cases.golden_set_generator import GenerateGoldenSetUseCase

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/", summary="Evaluate the system against a golden set.", status_code=202)
def evaluate_rag_against_golden_set(
    use_case: Annotated[GenerateGoldenSetUseCase, Depends(generate_golden_dependency)],
    background: BackgroundTasks,
):
    background.add_task(use_case.execute)
    return {"status": "Completed"}
