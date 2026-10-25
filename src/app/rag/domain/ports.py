import abc
import uuid
from collections.abc import Collection

from app.core.shared import BaseORMModel
from app.rag.domain.models import DocumentChunk


class BaseRepository[T: BaseORMModel](abc.ABC):
    """
    An abstract class for a repository that defines methods that a repository should implement.
    """

    __slots__ = ()

    @abc.abstractmethod
    async def create(self, obj) -> T: ...

    @abc.abstractmethod
    async def get(self, id: uuid.UUID) -> T | None: ...

    @abc.abstractmethod
    async def update(self, obj) -> T: ...

    @abc.abstractmethod
    async def delete(self, id: uuid.UUID) -> None: ...


class AbstractDocumentRepository[T: BaseORMModel](abc.ABC):
    """Contract for storing and searching embedded document chunks."""

    __slots__ = ()

    @abc.abstractmethod
    async def try_acquire_ingestion_lock(self) -> bool:
        """Tries to become the only running ingestion, without waiting.

        The lock is scoped to the current transaction and released
        automatically on commit or rollback.

        Returns:
            True if the lock was acquired, False if another run holds it.
        """

    @abc.abstractmethod
    async def upsert_batch(
        self, chunks: list[DocumentChunk], ingestion_id: uuid.UUID
    ) -> None:
        """Inserts chunks, or updates those that already exist.

        A chunk already exists when another one has the same 'document_id'
        and 'start_index' in its metadata.

        Args:
            chunks: Embedded chunks to write.
            ingestion_id: Identifier of the current ingestion run.
        """

    @abc.abstractmethod
    async def delete_stale_chunks(
        self, document_ids: Collection[str], ingestion_id: uuid.UUID
    ) -> int:
        """Deletes chunks of the given documents not written by this run.

        Removes the leftovers of documents that became shorter.

        Args:
            document_ids: Documents processed by the current run.
            ingestion_id: Identifier of the current ingestion run.

        Returns:
            Number of deleted chunks.
        """

    @abc.abstractmethod
    async def commit(self) -> None:
        """Makes all the pending changes permanent."""

    @abc.abstractmethod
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
