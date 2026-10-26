import abc
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import UUID, DateTime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from uuid6 import uuid7


class BaseORMModel(DeclarativeBase):
    """
    Creates a base class for all models.

    This class uses uuid7 instead of uuid4 or int as the primary key
    due to performance, and there is no need to fully randomize the ids.
    """

    __abstract__ = True

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid7
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), onupdate=lambda: datetime.now(UTC), nullable=True
    )


@dataclass(frozen=True, slots=True)
class AnswerQueryInput:
    """Per-request data every answer-query use case needs.

    Attributes:
        query: User query.
        top_k: Number of first-stage candidates fetched before reranking.
    """

    query: str
    top_k: int = 5


class BaseAnswerQuery[InputT: AnswerQueryInput](abc.ABC):
    """Contract for use cases that stream an answer for a user query.

    Each implementation declares its own input type, so per-request data is
    typed instead of travelling through **kwargs.
    """

    @abc.abstractmethod
    def execute(self, data: InputT) -> AsyncIterator[str]: ...
