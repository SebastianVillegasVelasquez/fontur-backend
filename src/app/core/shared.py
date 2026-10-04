import abc
import uuid
from datetime import UTC, datetime

from sqlalchemy import UUID, DateTime
from sqlalchemy.ext.asyncio import AsyncSession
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


class BaseRepository[T: BaseORMModel](abc.ABC):
    """
    A protocol for a repository that defines the methods that a repository should implement.
    """

    __slots__ = ()

    @abc.abstractmethod
    async def create(self, obj) -> T: ...

    @abc.abstractmethod
    async def get(self, id: uuid.UUID) -> T | None: ...

    @abc.abstractmethod
    async def update(self, obj) -> T: ...

    @abc.abstractmethod
    async def delete(self, id: uuid.UUID) -> None: ...


class SQLAlchemyRepository[T: BaseORMModel](BaseRepository[T]):
    """
    A repository that uses SQLAlchemy to interact with the database.
    """

    __slots__ = ("model", "session")

    def __init__(self, session: AsyncSession, model: type[T]) -> None:
        self.session: AsyncSession = session
        self.model: type[T] = model

    async def get(self, id: uuid.UUID) -> T | None:
        entity = await self.session.get(self.model, id)
        if entity is None:
            raise ValueError(f"Entity with id {id} not found")
        return entity

    async def create(self, obj: T) -> T:
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def update(self, obj: T) -> T:
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def delete(self, id: uuid.UUID) -> None:
        entity = await self.get(id)
        if entity is None:
            raise ValueError(f"Entity with id {id} not found")
        await self.session.delete(entity)
        await self.session.commit()


async def build_repository[T: BaseORMModel](
    session: AsyncSession, model: type[T]
) -> SQLAlchemyRepository[T]:
    """
    Builds a repository for the given model.

    This method will create a SQLAlchemyRepository for the specified model
    using the provided async session.

    :param session: AsyncSession for database operations.
    :param model: The ORM model class for which to create the repository.
    :return: An instance of SQLAlchemyRepository for the specified model.
    """
    return SQLAlchemyRepository(session=session, model=model)
