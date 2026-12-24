from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JobKind = Literal["bulk", "single", "reconciliation"]
JobStatus = Literal[
    "queued", "running", "completed", "completed_with_errors", "failed", "cancelled"
]
DocumentStatus = Literal[
    "pending", "indexed", "unchanged", "deleted", "skipped", "failed"
]


class SourceResponse(BaseModel):
    """Files found in the data directory of the server."""

    supported_count: int
    unsupported: list[str]


class CreateIngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration_ids: list[str] = Field(min_length=1)
    delete_missing: bool = Field(
        default=False,
        description="Remove from the index the documents that left the directory.",
    )


class DocumentCounts(BaseModel):
    """Documents of the job. Each one counts once per configuration."""

    total: int = 0
    pending: int = 0
    failed: int = 0
    skipped: int = 0
    new: int = 0
    modified: int = 0
    unchanged: int = 0
    deleted: int = Field(
        default=0, description="Missing from the directory, removed or not."
    )


class IngestionJobResponse(BaseModel):
    id: int
    kind: JobKind
    status: JobStatus
    configuration_ids: list[str]
    delete_missing: bool
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error_code: str | None = Field(examples=["empty_source", "interrupted", "internal"])
    error_message: str | None
    document_id: str | None = Field(description="Only in jobs of a single document.")
    counts: DocumentCounts


class IngestionJobPage(BaseModel):
    items: list[IngestionJobResponse]
    next_cursor: int | None


class IngestionDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    configuration_id: str
    status: DocumentStatus
    change_type: Literal["new", "modified", "unchanged", "deleted"] | None
    chunk_count: int | None
    attempts: int
    error_code: str | None = Field(
        examples=["unreadable", "without_text", "unsupported_format", "missing_file"]
    )
    error_message: str | None


class IngestionDocumentPage(BaseModel):
    items: list[IngestionDocumentResponse]
    total: int
