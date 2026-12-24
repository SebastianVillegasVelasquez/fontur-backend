import asyncio
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sentence_transformers import SentenceTransformer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from uuid6 import uuid7

from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.embedding import embed_passages
from app.rag.domain.ingestion import stream_chunks_from_docs
from app.rag.domain.models import DocumentChunk, RawDocument
from app.rag_ops.configurations import ChunkingConfiguration

BATCH_SIZE = 32
MODEL_KEY = "embedding_model"

ChangeType = Literal["new", "modified", "unchanged"]


@dataclass(frozen=True, slots=True)
class StoredChunk:
    start_index: int
    content: str
    embedding_model: str | None


def split_document(
    document: RawDocument, configuration: ChunkingConfiguration
) -> list[DocumentChunk]:
    return list(
        stream_chunks_from_docs(iter([document]), configuration.build_splitter())
    )


def compare_chunks(
    chunks: Sequence[DocumentChunk], stored: Sequence[StoredChunk], model_name: str
) -> ChangeType:
    """Tells whether a document differs from what the index holds.

    Chunks stored before the model was recorded are assumed to be current.
    """
    if not stored:
        return "new"
    same_text = {c.metadata["start_index"]: c.content for c in chunks} == {
        c.start_index: c.content for c in stored
    }
    same_model = {c.embedding_model for c in stored} <= {None, model_name}
    return "unchanged" if same_text and same_model else "modified"


async def load_stored_chunks(
    session: AsyncSession, configuration: ChunkingConfiguration, document_id: str
) -> list[StoredChunk]:
    model = configuration.model
    rows = await session.execute(
        select(
            model.start_index, model.content, model.metadata_[MODEL_KEY].as_string()
        ).where(model.document_id == document_id)
    )
    return [StoredChunk(*row) for row in rows]


async def index_document(
    session: AsyncSession,
    configuration: ChunkingConfiguration,
    document: RawDocument,
    embedding_model: SentenceTransformer,
    model_name: str,
) -> tuple[ChangeType, int]:
    """Brings the chunks of one document up to date, without committing.

    Only a new or modified document is embedded. The embedding happens before the
    first write, so the rows are locked as little as possible.

    Returns:
        What changed and how many chunks the document has.
    """
    document_id = document.metadata["document_id"]
    chunks = await asyncio.to_thread(split_document, document, configuration)
    stored = await load_stored_chunks(session, configuration, document_id)
    # Ends the read transaction, the embedding may take minutes.
    await session.rollback()

    change = compare_chunks(chunks, stored, model_name)
    if change == "unchanged":
        return change, len(chunks)

    embedded: list[DocumentChunk] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = await asyncio.to_thread(
            embed_passages, embedding_model, [c.content for c in batch], BATCH_SIZE
        )
        embedded += [
            dataclasses.replace(
                chunk,
                embeddings=vector,
                metadata={**chunk.metadata, MODEL_KEY: model_name},
            )
            for chunk, vector in zip(batch, vectors, strict=True)
        ]

    repository = PGVectorDocumentRepository(session, configuration.model)
    ingestion_id = uuid7()
    for start in range(0, len(embedded), BATCH_SIZE):
        await repository.upsert_batch(
            embedded[start : start + BATCH_SIZE], ingestion_id
        )
    await repository.delete_stale_chunks([document_id], ingestion_id)
    return change, len(chunks)
