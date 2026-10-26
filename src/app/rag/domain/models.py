import uuid
from dataclasses import dataclass
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, UUID, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A piece of a document, optionally with its embedding.

    Attributes:
        content: Chunk text, without any embedding-model prefix.
        metadata: Inherited document metadata. Must contain 'document_id' and
            'start_index' before the chunk is persisted.
        id: Database identifier, None until the chunk is persisted.
        embeddings: Vector for 'content', None until it is embedded.
    """

    content: str
    metadata: dict[str, Any]
    id: uuid.UUID | None = None
    embeddings: list[float] | None = None


@dataclass(frozen=True, slots=True)
class RawDocument:
    """A document as read from the source, before chunking.

    Attributes:
        file_path: Location of the source file.
        content: Full cleaned text of the document.
        metadata: Descriptive data propagated to every chunk.
    """

    file_path: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IngestionSummary:
    """Result of an ingestion run.

    Attributes:
        documents: Number of distinct documents ingested.
        chunks: Number of chunks written.
    """

    documents: int
    chunks: int


class DocumentChunkORM(BaseORMModel):
    """Persisted chunk, uniquely identified by its position in a document.

    The natural key ('document_id', 'start_index') makes ingestion idempotent:
    re-ingesting a document updates its chunks instead of duplicating them.
    'ingestion_id' tags the run that last wrote the row, so chunks left over
    from a previous version of a document can be detected and removed.
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "start_index", name="uq_document_chunks_document_position"
        ),
    )

    document_id: Mapped[str] = mapped_column(String(512), nullable=False)
    start_index: Mapped[int] = mapped_column(Integer, nullable=False)
    ingestion_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, nullable=False)
    embeddings: Mapped[list[float]] = mapped_column(Vector(384))


_chunk_models: dict[str, type[BaseORMModel]] = {}


def build_chunk_model(table_name: str) -> type[BaseORMModel]:
    """Builds, once per table name, an ORM model with the chunk schema.

    Used by the chunking lab, which keeps each strategy in its own table. The
    model is registered on the shared metadata, so the table can be created
    with 'model.__table__.create'.

    Args:
        table_name: Name of the table the model maps to.

    Returns:
        The cached model for 'table_name'.
    """
    if table_name not in _chunk_models:
        _chunk_models[table_name] = type(
            f"DocumentChunk_{table_name}",
            (BaseORMModel,),
            {
                "__tablename__": table_name,
                "__table_args__": (
                    UniqueConstraint(
                        "document_id", "start_index", name=f"uq_{table_name}_position"
                    ),
                ),
                "document_id": mapped_column(String(512), nullable=False),
                "start_index": mapped_column(Integer, nullable=False),
                "ingestion_id": mapped_column(UUID(as_uuid=True), nullable=False),
                "content": mapped_column(Text, nullable=False),
                "metadata_": mapped_column("metadata", JSON, nullable=False),
                "embeddings": mapped_column(Vector(384)),
            },
        )
    return _chunk_models[table_name]
