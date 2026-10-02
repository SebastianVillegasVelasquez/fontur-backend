import datetime
import uuid

from sqlalchemy import UUID, DateTime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from uuid6 import uuid7


class BaseORMModel(DeclarativeBase):
    """
    Creates a base class for all models.

    This class uses uuid7 instead of uuid4 and int as the primary key,
    due to performance, and there is no need to fully randomize the ids.
    """

    __abstract__ = True

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid7
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        default=lambda: datetime.datetime.now(datetime.UTC)
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, onupdate=lambda: datetime.datetime.now(datetime.UTC), nullable=True
    )
