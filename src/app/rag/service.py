from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore
from app.core.config import ProjectConfig

def connect_to_index() -> VectorStoreIndex:
    """
    Connect to the vector store and return a VectorStoreIndex instance.

    This will create a connection to the vector store and return a VectorStoreIndex instance,
    this instance will be used into the StorageContext.

    :return: VectorStoreIndex
    """

    vector_store = build_vector_store()

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=ProjectConfig.EMBEDDING_MODEL
    )

def build_vector_store()->PGVectorStore:
    """
    Builds a PGVectorStore instance.

    This method will create a PGVectorStore instance using the environment variables,
    check the config.py file and .env file for the environment variables
    if they are not set or need to be changed.


    :return: PGVectorStore.
    """
    return PGVectorStore.from_params(
        database=ProjectConfig.PG_DATABASE,
        schema_name=ProjectConfig.PG_SCHEMA,
        host=ProjectConfig.PG_HOST,
        port=ProjectConfig.PG_PORT,
        user=ProjectConfig.PG_USER,
        password=ProjectConfig.PG_PASSWORD,
        debug = True if ProjectConfig.DEBUG_MODE else False,
        embed_dim=384
    )