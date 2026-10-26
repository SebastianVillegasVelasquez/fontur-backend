from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import _ProjectConfig


def build_async_engine(config: _ProjectConfig) -> AsyncEngine:
    """
    creates the async engine for pool database connections manager.

    pool_pre_ping parameter is used to verify a connection is still valid before using it from the pool.
    This helps to avoid using stale or closed connections, which can lead to errors during database operations.
    :return: AsyncSession
    """
    from sqlalchemy.ext.asyncio import create_async_engine

    database_url: URL = config.build_async_database_url

    return create_async_engine(database_url, pool_pre_ping=True)
