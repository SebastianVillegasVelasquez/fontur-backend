import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session
from app.rag_ops.ingestion import service
from app.rag_ops.ingestion.schemas import (
    CreateIngestionRequest,
    DocumentStatus,
    IngestionDocumentPage,
    IngestionDocumentResponse,
    IngestionJobPage,
    IngestionJobResponse,
    SourceResponse,
)
from app.rag_ops.ingestion.source import DocumentSource
from app.rag_ops.models import IngestionJob, IngestionJobDocument
from app.rag_ops.problems import problem_responses

Session = Annotated[AsyncSession, Depends(get_async_session)]


def get_document_source(request: Request) -> DocumentSource:
    return request.app.state.document_source


Source = Annotated[DocumentSource, Depends(get_document_source)]

router = APIRouter()

NOT_FOUND = problem_responses(_404="The job does not exist.")


@router.get("/source", summary="Files waiting in the data directory")
async def get_source(source: Source) -> SourceResponse:
    supported, unsupported = await asyncio.to_thread(source.list_documents)
    return SourceResponse(supported_count=len(supported), unsupported=unsupported)


@router.get("/ingestion-jobs", summary="Jobs, most recent first")
async def list_jobs(
    session: Session,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[
        int | None, Query(description="'next_cursor' of the previous page.")
    ] = None,
) -> IngestionJobPage:
    query = select(IngestionJob).order_by(IngestionJob.number.desc()).limit(limit + 1)
    if cursor is not None:
        query = query.where(IngestionJob.number < cursor)
    jobs = list(await session.scalars(query))
    page = jobs[:limit]
    return IngestionJobPage(
        items=await service.describe(session, page),
        next_cursor=page[-1].number if len(jobs) > limit else None,
    )


@router.post(
    "/ingestion-jobs",
    status_code=202,
    summary="Ingest the data directory",
    responses=problem_responses(_409="A bulk ingestion has not finished."),
)
async def create_ingestion(
    session: Session, body: CreateIngestionRequest
) -> IngestionJobResponse:
    job = await service.create_job(
        session,
        IngestionJob(
            kind="bulk",
            configuration_ids=service.ensure_known_configurations(
                body.configuration_ids
            ),
            delete_missing=body.delete_missing,
        ),
    )
    await session.commit()
    return (await service.describe(session, [job]))[0]


@router.get(
    "/ingestion-jobs/{job_id}", summary="Progress of a job", responses=NOT_FOUND
)
async def get_ingestion_job(session: Session, job_id: int) -> IngestionJobResponse:
    job = await service.get_job(session, job_id)
    return (await service.describe(session, [job]))[0]


@router.get(
    "/ingestion-jobs/{job_id}/documents",
    summary="Documents of a job",
    responses=NOT_FOUND,
)
async def list_job_documents(
    session: Session,
    job_id: int,
    status: DocumentStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> IngestionDocumentPage:
    job = await service.get_job(session, job_id)
    document = IngestionJobDocument
    conditions = [document.job_id == job.id]
    if status:
        conditions.append(document.status == status)
    total = await session.scalar(
        select(func.count()).select_from(document).where(*conditions)
    )
    rows = await session.scalars(
        select(document)
        .where(*conditions)
        .order_by(document.document_id, document.configuration_id)
        .limit(limit)
        .offset(offset)
    )
    return IngestionDocumentPage(
        items=[IngestionDocumentResponse.model_validate(row) for row in rows],
        total=total or 0,
    )


@router.post(
    "/ingestion-jobs/{job_id}/cancel",
    status_code=202,
    summary="Cancel a job",
    description="What was already indexed stays in the index.",
    responses=NOT_FOUND | problem_responses(_409="The job has already finished."),
)
async def cancel_ingestion_job(session: Session, job_id: int) -> IngestionJobResponse:
    job = await service.cancel_job(session, job_id)
    return (await service.describe(session, [job]))[0]


@router.post(
    "/ingestion-jobs/{job_id}/retry",
    status_code=202,
    summary="Retry what a job did not complete",
    responses=NOT_FOUND | problem_responses(_409="The job did not end with errors."),
)
async def retry_ingestion_job(session: Session, job_id: int) -> IngestionJobResponse:
    job = await service.retry_job(session, job_id)
    return (await service.describe(session, [job]))[0]
