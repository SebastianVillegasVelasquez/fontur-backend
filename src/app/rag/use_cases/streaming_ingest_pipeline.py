import asyncio
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import structlog
from langchain_text_splitters import TextSplitter
from sentence_transformers import SentenceTransformer
from uuid6 import uuid7

from app.core.exceptions import IngestionAlreadyRunningError
from app.rag.domain.ingestion import stream_embedded_batches
from app.rag.domain.models import DocumentChunk, IngestionSummary, RawDocument
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.use_cases.streaming_read_docx_files import StreamingReadDocxFilesUseCase
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)
from app.rag.use_cases.streaming_read_pdf_files import StreamingReadPdfFilesUseCase

logger = structlog.get_logger()


def build_file_readers(base_dir: Path | str) -> list[StreamingReadFilesUseCase]:
    """Builds one reader per supported file format over the same directory.

    Args:
        base_dir: Directory searched recursively by every reader.

    Returns:
        The markdown, Word and PDF readers.
    """
    return [
        StreamingReadMarkdownFilesUseCase(base_dir=base_dir),
        StreamingReadDocxFilesUseCase(base_dir=base_dir),
        StreamingReadPdfFilesUseCase(base_dir=base_dir),
    ]


def _next_batch(batches: Iterator[list[DocumentChunk]]) -> list[DocumentChunk] | None:
    """Advances the batch generator one step.

    Typed wrapper around 'next' so the result keeps its type through
    'asyncio.to_thread'.

    Args:
        batches: Generator of embedded batches.

    Returns:
        The next batch, or None once the generator is exhausted.
    """
    return next(batches, None)


class StreamingIngestPipeline:
    """Reads, chunks, embeds and persists documents batch by batch.

    The CPU-bound stages (reading, splitting and embedding) run in a worker
    thread so the event loop stays responsive, while persistence stays
    asynchronous. The whole run is a single transaction guarded by a lock,
    and writes are upserts, so running it again never duplicates data.

    Attributes:
        embedding_model: Model used to embed the chunks.
        read_use_cases: Readers that supply the raw documents, one per format.
        repository: Destination of the embedded chunks.
        splitter: Chunking strategy, or None for the production default.
    """

    _BATCH_SIZE = 32

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        read_use_cases: Sequence[StreamingReadFilesUseCase],
        repository: AbstractDocumentRepository,
        splitter: TextSplitter | None = None,
    ):
        self.embedding_model = embedding_model
        self.read_use_cases = read_use_cases
        self.repository = repository
        self.splitter = splitter

    def count_files(self) -> int:
        """Counts the files all the readers will try to ingest."""
        return sum(use_case.count_files() for use_case in self.read_use_cases)

    def _read_documents(
        self, on_file_done: Callable[[], None] | None = None
    ) -> Iterator[RawDocument]:
        """Lazily reads the documents of every format, one reader after another."""
        for use_case in self.read_use_cases:
            yield from use_case.execute(on_file_done=on_file_done)

    async def execute(
        self, on_file_done: Callable[[], None] | None = None
    ) -> IngestionSummary:
        """Runs the full ingestion.

        Args:
            on_file_done: Called, from the worker thread, once per file handled
                (ingested or skipped). Pair it with 'count_files' for progress.

        Returns:
            Counts of the documents and chunks written.

        Raises:
            IngestionAlreadyRunningError: If another ingestion holds the lock.
        """
        if not await self.repository.try_acquire_ingestion_lock():
            raise IngestionAlreadyRunningError("An ingestion is already running")

        ingestion_id: uuid.UUID = uuid7()
        batches = stream_embedded_batches(
            raw_docs=self._read_documents(on_file_done),
            batch_size=self._BATCH_SIZE,
            embedding_model=self.embedding_model,
            splitter=self.splitter,
        )

        document_ids: set[str] = set()
        chunk_count = 0

        # Each next() runs the generator body (read, split, embed) in a thread;
        # None marks the end of the stream and avoids StopIteration in a coroutine.
        while (batch := await asyncio.to_thread(_next_batch, batches)) is not None:
            await self.repository.upsert_batch(batch, ingestion_id=ingestion_id)
            document_ids.update(chunk.metadata["document_id"] for chunk in batch)
            chunk_count += len(batch)
            logger.info("batch_persisted", chunks=len(batch), total=chunk_count)

        removed = await self.repository.delete_stale_chunks(
            document_ids, ingestion_id=ingestion_id
        )
        await self.repository.commit()

        logger.info(
            "ingestion_finished",
            documents=len(document_ids),
            chunks=chunk_count,
            stale_chunks_removed=removed,
        )
        return IngestionSummary(documents=len(document_ids), chunks=chunk_count)
