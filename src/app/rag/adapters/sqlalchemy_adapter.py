import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.shared import BaseORMModel
from app.rag.domain.ports import BaseRepository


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
