from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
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


async def connect_to_index(
    embedding_model: HuggingFaceEmbedding,
    use_async: bool = True,
    table_name: str | None = None,
) -> VectorStoreIndex:
    """
    Connect to the vector store and return a VectorStoreIndex instance.

    This will create a connection to the vector store and return a VectorStoreIndex instance,
    this instance will be used into the StorageContext.

    :return: VectorStoreIndex
    """

    vector_store: PGVectorStore = await build_pgvector_store(table_name=table_name)

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model,
        use_async=use_async,
    )


async def build_pgvector_store(
    config: _ProjectConfig | None = None, table_name: str | None = None
) -> PGVectorStore:
    """
    Builds a PGVectorStore instance.

    This method will create a PGVectorStore instance using the environment variables,
    check the config.py file and .env file for the environment variables,
    if they are not set, or they need to be changed.

    :return: PGVectorStore.
    """
    if config is None:
        from app.core.config import get_config

        config = get_config()
    return PGVectorStore.from_params(
        database=config.PGVECTOR_DATABASE,
        schema_name=config.PGVECTOR_SCHEMA,
        host=config.PGVECTOR_HOST,
        port=str(config.PGVECTOR_PORT),
        user=config.PGVECTOR_USER,
        table_name=config.PGVECTOR_TABLE_NAME if table_name is None else table_name,
        password=config.PGVECTOR_PASSWORD,
        debug=bool(config.DEBUG_MODE),
        embed_dim=384,
        hybrid_search=True,
    )
