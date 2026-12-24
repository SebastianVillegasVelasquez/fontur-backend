import asyncio
import uuid
from itertools import groupby

import structlog
from sentence_transformers import SentenceTransformer
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.rag.domain.models import RawDocument
from app.rag_ops.configurations import CONFIGURATIONS, ChunkingConfiguration
from app.rag_ops.index_health.reconciliation import reconcile
from app.rag_ops.ingestion.indexer import index_document
from app.rag_ops.ingestion.source import DocumentError, DocumentSource
from app.rag_ops.job_queue import SqlJobQueue
from app.rag_ops.models import IngestionJob, IngestionJobDocument
from app.rag_ops.runner import JobError

logger = structlog.get_logger()


class IngestionQueue(SqlJobQueue):
    """The jobs that read the documents of the server and update the index."""

    def __init__(
        self,
        engine: AsyncEngine,
        source: DocumentSource,
        embedding_model: SentenceTransformer,
        embedding_model_name: str,
    ) -> None:
        super().__init__(engine, IngestionJob)
        self._source = source
        self._embedding_model = embedding_model
        self._embedding_model_name = embedding_model_name

    async def mark_cancelled(self, job_id: uuid.UUID) -> None:
        async with self._session() as session:
            await session.execute(
                update(IngestionJobDocument)
                .where(
                    IngestionJobDocument.job_id == job_id,
                    IngestionJobDocument.status == "pending",
                )
                .values(status="skipped")
            )
            await session.commit()
        await super().mark_cancelled(job_id)

    async def run(self, job_id: uuid.UUID) -> None:
        await self._mark_running(job_id)
        async with self._session() as session:
            job = await session.get_one(IngestionJob, job_id)
        if job.kind == "reconciliation":
            async with self._session() as session:
                session.add(
                    await reconcile(session, self._source, self._embedding_model_name)
                )
                await session.commit()
            await self._mark_finished(job_id, "completed")
        else:
            await self._ingest(job)

    async def _ingest(self, job: IngestionJob) -> None:
        configurations = [CONFIGURATIONS[id_] for id_ in job.configuration_ids]
        for configuration in configurations:
            async with self._engine.begin() as connection:
                await connection.run_sync(
                    configuration.model.__table__.create,  # ty: ignore[unresolved-attribute]
                    checkfirst=True,
                )
        if job.kind == "bulk":
            await self._plan(job, configurations)

        async with self._session() as session:
            pending = list(
                await session.scalars(
                    select(IngestionJobDocument)
                    .where(
                        IngestionJobDocument.job_id == job.id,
                        IngestionJobDocument.status == "pending",
                    )
                    .order_by(IngestionJobDocument.document_id)
                )
            )
        # A document is read once, whatever the number of configurations.
        for _, items in groupby(pending, key=lambda item: item.document_id):
            await self._process(list(items))

        async with self._session() as session:
            failed = await session.scalar(
                select(func.count())
                .select_from(IngestionJobDocument)
                .where(
                    IngestionJobDocument.job_id == job.id,
                    IngestionJobDocument.status == "failed",
                )
            )
        await self._mark_finished(
            job.id, "completed_with_errors" if failed else "completed"
        )

    async def _plan(
        self, job: IngestionJob, configurations: list[ChunkingConfiguration]
    ) -> None:
        """Writes down what has to be done. A retried job keeps its first plan."""
        async with self._session() as session:
            planned = await session.scalar(
                select(IngestionJobDocument.id)
                .where(IngestionJobDocument.job_id == job.id)
                .limit(1)
            )
            if planned:
                return

            supported, unsupported = await asyncio.to_thread(
                self._source.list_documents
            )
            # Without this check, a directory that was not mounted would look like
            # one whose documents were all removed.
            if not supported:
                raise JobError("empty_source", "The data directory has no documents")

            for configuration in configurations:
                model = configuration.model
                indexed = set(
                    await session.scalars(select(model.document_id).distinct())
                )
                missing = sorted(indexed - set(supported))
                session.add_all(
                    IngestionJobDocument(
                        job_id=job.id,
                        configuration_id=configuration.id,
                        document_id=document_id,
                        **values,
                    )
                    for documents, values in (
                        (supported, {}),
                        (
                            unsupported,
                            {"status": "skipped", "error_code": "unsupported_format"},
                        ),
                        (
                            missing,
                            {
                                "status": "pending"
                                if job.delete_missing
                                else "skipped",
                                "change_type": "deleted",
                            },
                        ),
                    )
                    for document_id in documents
                )
            await session.commit()

    async def _process(self, items: list[IngestionJobDocument]) -> None:
        document: RawDocument | None = None
        for item in items:
            result: dict = {"error_code": None, "error_message": None}
            try:
                async with self._session() as session:
                    if item.change_type == "deleted":
                        model = CONFIGURATIONS[item.configuration_id].model
                        await session.execute(
                            delete(model).where(model.document_id == item.document_id)
                        )
                        result |= {"status": "deleted", "chunk_count": 0}
                    else:
                        document = document or await asyncio.to_thread(
                            self._source.read, item.document_id
                        )
                        change, chunk_count = await index_document(
                            session,
                            CONFIGURATIONS[item.configuration_id],
                            document,
                            self._embedding_model,
                            self._embedding_model_name,
                        )
                        result |= {
                            "status": "unchanged"
                            if change == "unchanged"
                            else "indexed",
                            "change_type": change,
                            "chunk_count": chunk_count,
                        }
                    await self._save(session, item, result)
            except Exception as error:
                known = isinstance(error, DocumentError)
                if not known:
                    logger.exception("document_failed", document=item.document_id)
                message = str(error) if known else f"{type(error).__name__}: {error}"
                async with self._session() as session:
                    await self._save(
                        session,
                        item,
                        {
                            "status": "failed",
                            "error_code": error.code if known else "internal",
                            "error_message": message[:2000],
                        },
                    )

    @staticmethod
    async def _save(
        session: AsyncSession, item: IngestionJobDocument, values: dict
    ) -> None:
        """Stores the result in the same transaction as the chunks."""
        await session.execute(
            update(IngestionJobDocument)
            .where(IngestionJobDocument.id == item.id)
            .values(attempts=IngestionJobDocument.attempts + 1, **values)
        )
        await session.commit()
