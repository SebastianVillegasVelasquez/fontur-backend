import asyncio
import uuid
from collections.abc import Collection, Iterator
from pathlib import Path

import pytest
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import DirectoryNotExists, IngestionAlreadyRunningError
from app.rag.domain.models import DocumentChunk, RawDocument
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.use_cases.streaming_ingest_pipeline import (
    StreamingIngestPipeline,
    build_file_readers,
)
from app.rag.use_cases.streaming_read_docx_files import StreamingReadDocxFilesUseCase
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)
from app.rag.use_cases.streaming_read_pdf_files import StreamingReadPdfFilesUseCase
from tests.unit.pdf_factory import PageSpec, build_pdf


class _Vectors(list):
    def tolist(self) -> list:
        return list(self)


class _FakeModel:
    """Embedding model double: one 2-dim vector per text."""

    def encode(self, inputs, normalize_embeddings, batch_size):  # noqa: ARG002
        return _Vectors([[float(len(text)), 1.0] for text in inputs])


class _FakeRepository(AbstractDocumentRepository):
    def __init__(self, lock: bool = True) -> None:
        self.lock = lock
        self.batches: list[list[DocumentChunk]] = []
        self.deleted_for: Collection[str] | None = None
        self.committed = False
        self.ingestion_ids: list[uuid.UUID] = []

    async def try_acquire_ingestion_lock(self) -> bool:
        return self.lock

    async def upsert_batch(
        self, chunks: list[DocumentChunk], ingestion_id: uuid.UUID
    ) -> None:
        self.batches.append(chunks)
        self.ingestion_ids.append(ingestion_id)

    async def delete_stale_chunks(
        self, document_ids: Collection[str], ingestion_id: uuid.UUID
    ) -> int:
        self.deleted_for = set(document_ids)
        self.ingestion_ids.append(ingestion_id)
        return 0

    async def commit(self) -> None:
        self.committed = True

    async def search_similar(self, query_embedding, limit=5):  # noqa: ARG002
        return []


class _StaticReader(StreamingReadFilesUseCase):
    """Yields preset documents without touching the file system."""

    extension = ".none"
    source_type = "static"

    def __init__(self, documents: list[RawDocument]) -> None:
        self.documents = documents

    def execute(self, on_file_done=None) -> Iterator[RawDocument]:
        for document in self.documents:
            yield document
            if on_file_done:
                on_file_done()

    def _extract_text(self, file_path: Path) -> str | None:  # noqa: ARG002
        return None


def _doc(document_id: str, content: str) -> RawDocument:
    return RawDocument(
        file_path=document_id,
        content=content,
        metadata={"document_id": document_id},
    )


def _pipeline(
    readers: list[StreamingReadFilesUseCase],
    repository: _FakeRepository,
    chunk_size: int = 1000,
) -> StreamingIngestPipeline:
    return StreamingIngestPipeline(
        embedding_model=_FakeModel(),  # ty: ignore[invalid-argument-type]
        read_use_cases=readers,
        repository=repository,
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=0, add_start_index=True
        ),
    )


# --- build_file_readers ---


def test_build_file_readers_returns_one_reader_per_format(tmp_path: Path):
    readers = build_file_readers(tmp_path)

    assert [type(reader) for reader in readers] == [
        StreamingReadMarkdownFilesUseCase,
        StreamingReadDocxFilesUseCase,
        StreamingReadPdfFilesUseCase,
    ]
    assert all(reader.base_dir == tmp_path for reader in readers)


def test_build_file_readers_accepts_string_path(tmp_path: Path):
    assert len(build_file_readers(str(tmp_path))) == 3


def test_build_file_readers_rejects_missing_directory(tmp_path: Path):
    with pytest.raises(DirectoryNotExists):
        build_file_readers(tmp_path / "missing")


# --- pipeline: happy path ---


def test_ingests_every_format_from_a_directory(tmp_path: Path):
    (tmp_path / "a.md").write_text("markdown body", encoding="utf-8")
    document = Document()
    document.add_paragraph("word body")
    document.save(tmp_path / "b.docx")
    (tmp_path / "c.pdf").write_bytes(build_pdf([PageSpec(before=["pdf body"])]))
    repository = _FakeRepository()

    summary = asyncio.run(_pipeline(build_file_readers(tmp_path), repository).execute())

    assert summary.documents == 3
    assert summary.chunks == 3
    assert repository.deleted_for == {"a.md", "b.docx", "c.pdf"}
    assert repository.committed is True
    sources = {
        chunk.metadata["source_type"] for batch in repository.batches for chunk in batch
    }
    assert sources == {"markdown", "docx", "pdf"}


def test_chunks_are_embedded_and_keep_document_metadata():
    repository = _FakeRepository()
    pipeline = _pipeline([_StaticReader([_doc("a.md", "hello")])], repository)

    asyncio.run(pipeline.execute())

    (chunk,) = repository.batches[0]
    assert chunk.embeddings is not None
    assert chunk.metadata["document_id"] == "a.md"
    assert chunk.metadata["start_index"] == 0


def test_upserts_and_stale_cleanup_share_one_ingestion_id():
    repository = _FakeRepository()
    pipeline = _pipeline([_StaticReader([_doc("a", "text")])], repository)

    asyncio.run(pipeline.execute())

    assert len(repository.ingestion_ids) == 2
    assert len(set(repository.ingestion_ids)) == 1


def test_readers_are_consumed_in_the_given_order():
    repository = _FakeRepository()
    readers = [
        _StaticReader([_doc("first", "one")]),
        _StaticReader([_doc("second", "two")]),
    ]

    asyncio.run(_pipeline(readers, repository).execute())

    ids = [c.metadata["document_id"] for batch in repository.batches for c in batch]
    assert ids == ["first", "second"]


def test_chunks_are_persisted_in_batches_of_32():
    repository = _FakeRepository()
    text = "\n\n".join(f"paragraph {n}" for n in range(70))
    pipeline = _pipeline([_StaticReader([_doc("big", text)])], repository, 20)

    summary = asyncio.run(pipeline.execute())

    sizes = [len(batch) for batch in repository.batches]
    assert sizes[:-1] == [32] * (len(sizes) - 1)
    assert 0 < sizes[-1] <= 32
    assert summary.chunks == sum(sizes)


# --- pipeline: bad cases ---


def test_raises_when_another_ingestion_holds_the_lock():
    repository = _FakeRepository(lock=False)
    pipeline = _pipeline([_StaticReader([_doc("a", "text")])], repository)

    with pytest.raises(IngestionAlreadyRunningError):
        asyncio.run(pipeline.execute())

    assert repository.batches == []
    assert repository.committed is False


def test_corrupt_files_do_not_abort_the_ingestion(tmp_path: Path):
    (tmp_path / "bad.docx").write_bytes(b"not a zip")
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00")
    (tmp_path / "good.md").write_text("valid text", encoding="utf-8")
    repository = _FakeRepository()

    summary = asyncio.run(_pipeline(build_file_readers(tmp_path), repository).execute())

    assert summary.documents == 1
    assert repository.deleted_for == {"good.md"}


# --- pipeline: edge cases ---


def test_directory_without_supported_files_still_commits(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    repository = _FakeRepository()

    summary = asyncio.run(_pipeline(build_file_readers(tmp_path), repository).execute())

    assert (summary.documents, summary.chunks) == (0, 0)
    assert repository.batches == []
    assert repository.deleted_for == set()
    assert repository.committed is True


def test_without_readers_nothing_is_written():
    repository = _FakeRepository()

    summary = asyncio.run(_pipeline([], repository).execute())

    assert (summary.documents, summary.chunks) == (0, 0)
    assert repository.committed is True


def test_same_document_id_from_two_formats_counts_once_per_id():
    repository = _FakeRepository()
    readers = [
        _StaticReader([_doc("same", "from one")]),
        _StaticReader([_doc("same", "from two")]),
    ]

    summary = asyncio.run(_pipeline(readers, repository).execute())

    assert summary.documents == 1
    assert summary.chunks == 2


# --- progress reporting ---


def test_count_files_sums_every_reader(tmp_path: Path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("x", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(build_pdf([PageSpec(before=["x"])]))
    pipeline = _pipeline(build_file_readers(tmp_path), _FakeRepository())

    assert pipeline.count_files() == 3


def test_on_file_done_fires_once_per_file_including_skipped(tmp_path: Path):
    (tmp_path / "good.md").write_text("valid", encoding="utf-8")
    (tmp_path / "bad.docx").write_bytes(b"not a zip")
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    pipeline = _pipeline(build_file_readers(tmp_path), _FakeRepository())
    done: list[int] = []

    asyncio.run(pipeline.execute(on_file_done=lambda: done.append(1)))

    assert len(done) == pipeline.count_files() == 3
