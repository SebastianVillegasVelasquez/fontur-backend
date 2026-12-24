from sqlalchemy import Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


class QueryEvent(BaseORMModel):
    """One chat query, without the text of the question or of the answer."""

    __tablename__ = "query_events"
    __table_args__ = (Index("ix_query_events_created_at", "created_at"),)

    status: Mapped[str] = mapped_column(String(16), nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
