from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore
from structlog import get_logger

from app.core.exceptions import NoRelevantContextError

logger = get_logger()


async def build_retriever(
    vector_index: VectorStoreIndex, top_k: int = 5
) -> BaseRetriever:
    """
    Builds retriever instance from the index.

    Uses connect_to_index() method to connect to the index
    and then creates a retriever instance from it.

    :param vector_index: The vector index to use.
    :param top_k: Top k results to return.
    :return: BaseRetriever
    """

    retriever = vector_index.as_retriever(similarity_top_k=top_k)
    return retriever


async def retrieve(vector_index: VectorStoreIndex, query: str) -> list[NodeWithScore]:
    """

    :param query:
    :param vector_index:
    :return:
    """
    retriever = await build_retriever(vector_index=vector_index, top_k=5)
    docs = await retriever.aretrieve(query)
    if not docs:
        logger.error(
            "No relevant context found", query=query, error="NoRelevantContextError"
        )
        raise NoRelevantContextError(
            f"No relevant context were found for the query: {query}"
        )
    return docs
