from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request
from groq import AsyncGroq
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.config import _ProjectConfig
from app.core.shared import BaseORMModel
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.adapters.sqlalchemy_adapter import SQLAlchemyRepository


def get_project_config(request: Request) -> _ProjectConfig:
    """Returns the project configuration from the application state.

    Args:
        request: Current FastAPI request.

    Returns:
        The configuration loaded at startup.
    """
    return request.app.state.config


def get_llm(request: Request) -> AsyncGroq:
    """Returns the LLM client built once at startup.

    Args:
        request: Current FastAPI request.

    Returns:
        The shared Groq client.
    """
    return request.app.state.llm


def get_reranker(request: Request) -> CrossEncoder:
    """Returns the reranker loaded once at startup.

    Loading the cross-encoder has a real cost, so it is loaded once in the
    lifespan and reused across requests instead of being rebuilt per call.

    Args:
        request: Current FastAPI request.

    Returns:
        The shared cross-encoder.
    """
    return request.app.state.reranker


def get_async_engine(request: Request) -> AsyncEngine:
    """Returns the database engine built once at startup.

    Args:
        request: Current FastAPI request.

    Returns:
        The shared async engine.
    """
    return request.app.state.async_engine


def get_embedding_model(request: Request) -> SentenceTransformer:
    """Returns the embedding model loaded once at startup.

    Args:
        request: Current FastAPI request.

    Returns:
        The shared embedding model.
    """
    return request.app.state.embedding_model


async def get_async_session(request: Request) -> AsyncGenerator[AsyncSession]:
    """Provides a database session for the duration of a request.

    The session is rolled back if the request fails. Nothing is committed
    automatically; callers decide when to commit.

    Args:
        request: Current FastAPI request.

    Yields:
        An asynchronous session bound to the application engine.
    """
    import structlog

    logger = structlog.get_logger()

    async_engine = request.app.state.async_engine

    async with AsyncSession(bind=async_engine, expire_on_commit=False) as session:
        try:
            yield session
        except Exception as e:
            logger.error("Error in database session", error=str(e))
            await session.rollback()
            raise


def build_repository[T: BaseORMModel](
    session: AsyncSession, model: type[T]
) -> SQLAlchemyRepository[T]:
    """Builds a generic repository for an ORM model.

    Args:
        session: Database session used by the repository.
        model: ORM model class the repository manages.

    Returns:
        A repository bound to the given session and model.
    """
    return SQLAlchemyRepository(session=session, model=model)


def get_pgvector_repository(
    session: Annotated[AsyncSession, Depends(get_async_session)],
) -> PGVectorDocumentRepository:
    """Builds the chunk repository on top of the request session.

    Args:
        session: Database session of the current request.

    Returns:
        A pgvector-backed document repository.
    """
    return PGVectorDocumentRepository(session=session)
