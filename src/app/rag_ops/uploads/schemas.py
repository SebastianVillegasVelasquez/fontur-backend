import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class SimilarDocument(BaseModel):
    document_id: str
    similarity: float = Field(
        description="Share of the chunks that are already in this document."
    )


class UploadDraft(BaseModel):
    """A file already read, but not indexed."""

    id: uuid.UUID
    filename: str
    document_id: str
    size_bytes: int
    character_count: int
    page_count: int | None = Field(description="Only for PDF files.")
    replaces_existing: bool
    similar_documents: list[SimilarDocument]
    expires_at: datetime


class ChunkItem(BaseModel):
    index: int
    text: str
    token_count: int
    overlap_chars: int = Field(
        description="Characters at the start repeated from the previous chunk."
    )
    is_truncated: bool = Field(
        description="The embedding model ignores the end of the chunk."
    )


class ChunkStats(BaseModel):
    chunk_count: int
    average_tokens: int
    min_tokens: int
    max_tokens: int
    truncated_count: int


class ChunkPreview(BaseModel):
    stats: ChunkStats
    items: list[ChunkItem]


class ProbeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration_id: str
    query: Annotated[str, Field(min_length=1, max_length=1000, pattern=r"\S")]
    top_k: Annotated[int, Field(ge=1, le=10)] = 3


class ProbeResult(BaseModel):
    index: int
    score: float = Field(description="Cosine similarity, before reranking.")
    text: str


class CommitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration_ids: list[str] = Field(min_length=1)
    replace: bool = Field(
        default=False, description="Confirms overwriting a file with the same name."
    )
