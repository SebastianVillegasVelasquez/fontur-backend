from datetime import datetime

from sqlalchemy import Boolean, DateTime, Identity, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column


class JobMixin:
    """Columns of the work that a runner executes in the background."""

    number: Mapped[int] = mapped_column(Integer, Identity(), unique=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    cancel_requested: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)
