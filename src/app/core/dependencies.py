from collections.abc import AsyncGenerator

from fastapi import Request
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.groq import Groq
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.core.shared import BaseORMModel
from app.rag.adapters.sqlalchemy_adapter import SQLAlchemyRepository


def get_project_config(request: Request) -> _ProjectConfig:
    """
    Returns the project configuration from the application state.

    :param request: A FastAPI request object.
    :return: _ProjectConfig
    """
    return request.app.state.config


def get_llm(request: Request) -> Groq:
    """
    Returns the LLM built once at startup from the application state.

    :param request: A FastAPI request object.
    :return: Groq
    """
    return request.app.state.llm


def get_vector_index(request: Request) -> VectorStoreIndex:
    """
    Returns a vector store index from the application state.

    This function acts like a dependency injection for the vector store index.

    :param request: A FastAPI request object.
    :return: VectorStoreIndex
    """
    return request.app.state.vector_index


def get_reranker(request: Request) -> SentenceTransformerRerank:
    """
    Returns the reranker loaded once at startup from the application state.

    Same reasoning as 'get_vector_index': loading the cross-encoder model
    has a real cost, so it's loaded once in the lifespan and reused across
    requests instead of being rebuilt per call.

    :param request: A FastAPI request object.
    :return: SentenceTransformerRerank
    """
    return request.app.state.reranker


async def get_async_session(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """
    Returns an asynchronous database session from the application state.

    This function acts like a dependency injection for the async database session.

    :param request: A FastAPI request object.
    :return: AsyncSession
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
