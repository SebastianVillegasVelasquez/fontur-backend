import uuid
from collections.abc import Collection
from datetime import UTC, datetime
from typing import cast

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from uuid6 import uuid7

from app.core.shared import BaseORMModel
from app.rag.domain.models import DocumentChunk, DocumentChunkORM
from app.rag.domain.ports import AbstractDocumentRepository

INGESTION_LOCK_KEY = 7_340_001


class PGVectorDocumentRepository[T: BaseORMModel](AbstractDocumentRepository[T]):
    """Stores and searches document chunks in Postgres with pgvector.

    Attributes:
        session: Session all the statements run in.
        model: ORM model of the chunk table, 'DocumentChunkORM' by default.
    """

    __slots__ = ("model", "session")

    def __init__(
        self, session: AsyncSession, model: type[BaseORMModel] = DocumentChunkORM
    ):
        self.session = session
        self.model = model

    async def try_acquire_ingestion_lock(self) -> bool:
        """Takes a transaction-scoped Postgres advisory lock without waiting.

        Returns:
            True if the lock was acquired, False if another run holds it.
        """
        result = await self.session.execute(
            select(func.pg_try_advisory_xact_lock(INGESTION_LOCK_KEY))
        )
        return bool(result.scalar_one())

    async def upsert_batch(
        self, chunks: list[DocumentChunk], ingestion_id: uuid.UUID
    ) -> None:
        """Inserts chunks, updating those with the same document position.

        The unique key is ('document_id', 'start_index'), both read from the
        chunk metadata. Changes are flushed but not committed.

        Args:
            chunks: Embedded chunks to write.
            ingestion_id: Identifier of the current ingestion run.

        Raises:
            KeyError: If a chunk lacks 'document_id' or 'start_index'.
        """
        if not chunks:
            return

        now = datetime.now(UTC)
        # Multi-row inserts share Python-side defaults across rows, so the
        # per-row values (primary key, timestamp) must be provided explicitly.
        rows = [
            {
                "id": uuid7(),
                "created_at": now,
                "document_id": chunk.metadata["document_id"],
                "start_index": chunk.metadata["start_index"],
                "ingestion_id": ingestion_id,
                "content": chunk.content,
                "metadata_": chunk.metadata,
                "embeddings": chunk.embeddings,
            }
            for chunk in chunks
        ]

        statement = insert(self.model).values(rows)
        statement = statement.on_conflict_do_update(
            index_elements=["document_id", "start_index"],
            set_={
                "ingestion_id": statement.excluded.ingestion_id,
                "content": statement.excluded.content,
                "metadata": statement.excluded["metadata"],
                "embeddings": statement.excluded.embeddings,
                "updated_at": now,
            },
        )
        await self.session.execute(statement)
        await self.session.flush()

    async def delete_stale_chunks(
        self, document_ids: Collection[str], ingestion_id: uuid.UUID
    ) -> int:
        """Deletes chunks of the given documents tagged by another run.

        Args:
            document_ids: Documents processed by the current run.
            ingestion_id: Identifier of the current ingestion run.

        Returns:
            Number of deleted chunks.
        """
        result = await self.session.execute(
            delete(self.model).where(
                self.model.document_id.in_(document_ids),
                self.model.ingestion_id != ingestion_id,
            )
        )
        return cast(CursorResult, result).rowcount

    async def commit(self) -> None:
        """Commits the current transaction, releasing the ingestion lock."""
        await self.session.commit()

    async def search_similar(
        self, query_embedding: list[float], limit: int = 5
    ) -> list[DocumentChunk]:
        """Finds the chunks closest to a query vector by cosine distance.

        Args:
            query_embedding: Embedded query.
            limit: Maximum number of chunks to return.

        Returns:
            Chunks ordered from most to least similar.
        """
        query = (
            select(self.model)
            .order_by(self.model.embeddings.cosine_distance(query_embedding))
            .limit(limit)
        )

        rows: list[DocumentChunkORM] = list((await self.session.scalars(query)).all())

        return [
            DocumentChunk(
                id=row.id,
                content=row.content,
                metadata=row.metadata_,
                embeddings=row.embeddings.tolist()  # ty: ignore[call-non-callable]
                if hasattr(row.embeddings, "tolist")
                else list(row.embeddings),
            )
            for row in rows
        ]
