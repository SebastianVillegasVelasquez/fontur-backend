import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session, get_embedding_model
from app.core.schemas import StatusResponse
from app.rag_ops.configurations import (
    CONFIGURATIONS,
    PRODUCTION,
    ChunkingConfiguration,
)
from app.rag_ops.ingestion.indexer import split_document
from app.rag_ops.ingestion.router import Source
from app.rag_ops.ingestion.schemas import IngestionJobResponse
from app.rag_ops.ingestion.service import (
    create_job,
    describe,
    ensure_known_configurations,
)
from app.rag_ops.ingestion.source import DocumentError
from app.rag_ops.models import IngestionJob, IngestionJobDocument
from app.rag_ops.problems import problem_responses
from app.rag_ops.uploads import service
from app.rag_ops.uploads.schemas import (
    ChunkPreview,
    CommitRequest,
    ProbeRequest,
    ProbeResult,
    UploadDraft,
)
from app.rag_ops.uploads.store import Draft, DraftStore, is_safe_filename

MAX_BYTES = 20 * 1024 * 1024

Session = Annotated[AsyncSession, Depends(get_async_session)]
EmbeddingModel = Annotated[SentenceTransformer, Depends(get_embedding_model)]


def get_draft_store(request: Request) -> DraftStore:
    return request.app.state.draft_store


Store = Annotated[DraftStore, Depends(get_draft_store)]


async def get_draft(store: Store, upload_id: uuid.UUID) -> Draft:
    draft = await asyncio.to_thread(store.get, upload_id)
    if draft is None:
        raise HTTPException(404, "The draft does not exist or has expired")
    return draft


ExistingDraft = Annotated[Draft, Depends(get_draft)]


def get_configuration(configuration_id: str) -> ChunkingConfiguration:
    ensure_known_configurations([configuration_id])
    return CONFIGURATIONS[configuration_id]


router = APIRouter(prefix="/uploads")

NOT_FOUND = problem_responses(_404="The draft does not exist or has expired.")


@router.post(
    "",
    status_code=201,
    summary="Read a document without indexing it",
    responses=problem_responses(
        _413="The file is larger than 20 MB.",
        _415="Only .md, .docx and .pdf files are supported.",
        _422="Invalid name, or a file without readable text.",
    ),
)
async def create_upload(
    session: Session, store: Store, source: Source, file: UploadFile
) -> UploadDraft:
    filename = file.filename or ""
    if not is_safe_filename(filename):
        raise HTTPException(422, "invalid_filename: use a plain file name")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB")
    try:
        draft = await asyncio.to_thread(store.create, filename, content)
    except DocumentError as error:
        status = 415 if error.code == "unsupported_format" else 422
        raise HTTPException(status, f"{error.code}: {error}") from error

    document = draft.document
    chunks = await asyncio.to_thread(split_document, document, PRODUCTION)
    return UploadDraft(
        id=draft.id,
        filename=filename,
        document_id=draft.document_id,
        size_bytes=len(content),
        character_count=len(document.content),
        page_count=await asyncio.to_thread(service.count_pages, draft.path),
        replaces_existing=(source.base_dir / draft.document_id).is_file(),
        similar_documents=await service.find_similar(session, chunks),
        expires_at=draft.expires_at,
    )


@router.get(
    "/{upload_id}/chunks", summary="Chunks of a configuration", responses=NOT_FOUND
)
async def preview_chunks(
    draft: ExistingDraft,
    configuration: Annotated[ChunkingConfiguration, Depends(get_configuration)],
    embedding_model: EmbeddingModel,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ChunkPreview:
    return await asyncio.to_thread(
        service.preview_chunks, draft, configuration, embedding_model, offset, limit
    )


@router.post(
    "/{upload_id}/probe",
    summary="Search only in the chunks of the draft",
    responses=NOT_FOUND,
)
async def probe_upload(
    draft: ExistingDraft, embedding_model: EmbeddingModel, body: ProbeRequest
) -> list[ProbeResult]:
    return await asyncio.to_thread(
        service.probe,
        draft,
        get_configuration(body.configuration_id),
        embedding_model,
        body.query,
        body.top_k,
    )


@router.post(
    "/{upload_id}/commit",
    status_code=202,
    summary="Save the document and index it",
    responses=NOT_FOUND
    | problem_responses(_409="There is a file with the same name; confirm 'replace'."),
)
async def commit_upload(
    session: Session,
    store: Store,
    source: Source,
    draft: ExistingDraft,
    body: CommitRequest,
) -> IngestionJobResponse:
    configuration_ids = ensure_known_configurations(body.configuration_ids)
    destination = source.base_dir / draft.document_id
    if destination.exists() and not body.replace:
        raise HTTPException(409, f"{draft.document_id} already exists")

    job = await create_job(
        session, IngestionJob(kind="single", configuration_ids=configuration_ids)
    )
    session.add_all(
        IngestionJobDocument(
            job_id=job.id,
            document_id=draft.document_id,
            configuration_id=configuration_id,
        )
        for configuration_id in configuration_ids
    )
    await session.flush()
    try:
        await asyncio.to_thread(service.publish_file, draft, destination)
    except OSError as error:
        raise HTTPException(500, "The data directory is not writable") from error
    # The runner cannot see the job until the file is in its place.
    await session.commit()
    await asyncio.to_thread(store.discard, draft)
    return (await describe(session, [job]))[0]


@router.delete("/{upload_id}", summary="Discard a draft", responses=NOT_FOUND)
async def discard_upload(store: Store, draft: ExistingDraft) -> StatusResponse:
    await asyncio.to_thread(store.discard, draft)
    return StatusResponse(status="discarded")
