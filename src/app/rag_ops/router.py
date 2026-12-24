from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session
from app.core.schemas import StatusResponse
from app.rag_ops.configurations import CONFIGURATIONS, count_chunks
from app.rag_ops.evaluations.router import router as evaluations_router
from app.rag_ops.index_health.router import router as index_health_router
from app.rag_ops.ingestion.router import router as ingestion_router
from app.rag_ops.problems import Problem, problem_responses
from app.rag_ops.schemas import (
    ConfigurationResponse,
    ConfigurationSummary,
    OpsSummary,
    TimeWindow,
)
from app.rag_ops.security import require_operator
from app.rag_ops.summary import build_summary
from app.rag_ops.uploads.router import router as uploads_router

Session = Annotated[AsyncSession, Depends(get_async_session)]

router = APIRouter(
    prefix="/ops",
    tags=["ops"],
    dependencies=[Depends(require_operator)],
    responses={
        **problem_responses(
            _401="Missing or wrong operator key.",
            _422="Invalid parameters.",
            _503="The server has no operator key.",
        ),
        "default": {"model": Problem, "description": "Error."},
    },
)


router.include_router(ingestion_router)
router.include_router(index_health_router)
router.include_router(uploads_router)
router.include_router(evaluations_router)


@router.get("/session", summary="Check the operator key")
async def check_session() -> StatusResponse:
    return StatusResponse(status="ok")


@router.get("/summary", summary="Usage and index indicators")
async def get_summary(session: Session, window: TimeWindow = "7d") -> OpsSummary:
    return await build_summary(session, window)


@router.get("/configurations", summary="Chunking configurations")
async def list_configurations(session: Session) -> list[ConfigurationSummary]:
    chunks = await count_chunks(session)
    return [
        ConfigurationSummary(
            **ConfigurationResponse.model_validate(configuration).model_dump(),
            chunk_count=chunks[configuration.id],
        )
        for configuration in CONFIGURATIONS.values()
    ]
