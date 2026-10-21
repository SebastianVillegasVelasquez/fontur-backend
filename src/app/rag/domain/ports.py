import abc
import uuid

from app.core.shared import BaseORMModel


class BaseRepository[T: BaseORMModel](abc.ABC):
    """
    An abstract class for a repository that defines methods that a repository should implement.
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
