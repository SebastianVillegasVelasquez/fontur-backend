import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


class QueryEvent(BaseORMModel):
    """One chat query, without the text of the question or of the answer."""

    __tablename__ = "query_events"
    __table_args__ = (Index("ix_query_events_created_at", "created_at"),)

    status: Mapped[str] = mapped_column(String(16), nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)


class IngestionJob(BaseORMModel):
    """Work on the index requested by an operator, run by the 'JobRunner'."""

    __tablename__ = "ingestion_jobs"

    number: Mapped[int] = mapped_column(Integer, Identity(), unique=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    configuration_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    delete_missing: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cancel_requested: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)


class IngestionJobDocument(BaseORMModel):
    """What a job did with one document in one configuration."""

    __tablename__ = "ingestion_job_documents"
    __table_args__ = (
        UniqueConstraint(
            "job_id",
            "document_id",
            "configuration_id",
            name="uq_ingestion_job_document",
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_jobs.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[str] = mapped_column(String(512), nullable=False)
    configuration_id: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    change_type: Mapped[str | None] = mapped_column(String(16))
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_code: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)


class IndexHealthSnapshot(BaseORMModel):
    """Result of one reconciliation between the index and the directory."""

    __tablename__ = "index_health_snapshots"

    total_chunks: Mapped[int] = mapped_column(Integer, nullable=False)
    orphan_chunks: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_chunks: Mapped[int] = mapped_column(Integer, nullable=False)
    stale_documents: Mapped[int] = mapped_column(Integer, nullable=False)
    unindexed_documents: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_model_mismatch: Mapped[int] = mapped_column(Integer, nullable=False)
