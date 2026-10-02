from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


def build_async_engine() -> AsyncEngine:
    from sqlalchemy.ext.asyncio import create_async_engine

    from app.core.config import ProjectConfig

    return create_async_engine(ProjectConfig.build_async_database_url)


def build_async_session(engine: AsyncEngine):
    return AsyncSession(engine=engine, expire_on_commit=False)


def build_async_db_core():
    engine: AsyncEngine = build_async_engine()
    session: AsyncSession = build_async_session(engine)
    return session
