from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import ProjectConfig
from app.rag.schemas import PromptRequest, PromptResponse


async def connect_to_index(embedding_model: HuggingFaceEmbedding) -> VectorStoreIndex:
    """
    Connect to the vector store and return a VectorStoreIndex instance.

    This will create a connection to the vector store and return a VectorStoreIndex instance,
    this instance will be used into the StorageContext.

    :return: VectorStoreIndex
    """

    vector_store = await build_vector_store()

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store, embed_model=embedding_model
    )


async def build_vector_store() -> PGVectorStore:
    """
    Builds a PGVectorStore instance.

    This method will create a PGVectorStore instance using the environment variables,
    check the config.py file and .env file for the environment variables
    if they are not set or need to be changed.

    :return: PGVectorStore.
    """
    return PGVectorStore.from_params(
        database=ProjectConfig.PGVECTOR_DATABASE,
        schema_name=ProjectConfig.PGVECTOR_SCHEMA,
        host=ProjectConfig.PGVECTOR_HOST,
        port=ProjectConfig.PGVECTOR_PORT,
        user=ProjectConfig.PGVECTOR_USER,
        password=ProjectConfig.PGVECTOR_PASSWORD,
        debug=bool(ProjectConfig.DEBUG_MODE),
        embed_dim=384,
    )


async def retrieve_documents(
    request: PromptRequest, vector_index: VectorStoreIndex
) -> PromptResponse:
    """


    :param request:
    :param vector_index:
    :return: PromptResponse
    """

    from app.rag.retrieval import retrieve

    response = await retrieve(vector_index=vector_index, query=request.query)
    return PromptResponse(response=response)
