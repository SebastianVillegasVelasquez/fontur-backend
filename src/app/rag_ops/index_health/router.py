from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session
from app.rag_ops.configurations import PRODUCTION
from app.rag_ops.index_health.service import IndexHealth, get_index_health
from app.rag_ops.ingestion.schemas import IngestionJobResponse
from app.rag_ops.ingestion.service import create_job, describe
from app.rag_ops.models import IngestionJob
from app.rag_ops.problems import problem_responses

Session = Annotated[AsyncSession, Depends(get_async_session)]

router = APIRouter(prefix="/index-health")


@router.get("", summary="Result of the last reconciliation")
async def read_index_health(session: Session) -> IndexHealth:
    return await get_index_health(session)


@router.post(
    "/reconciliations",
    status_code=202,
    summary="Compare the index with the data directory",
    responses=problem_responses(_409="A reconciliation has not finished."),
)
async def start_reconciliation(session: Session) -> IngestionJobResponse:
    job = await create_job(
        session,
        IngestionJob(kind="reconciliation", configuration_ids=[PRODUCTION.id]),
    )
    await session.commit()
    return (await describe(session, [job]))[0]
