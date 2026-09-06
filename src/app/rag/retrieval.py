from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever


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


async def retrieve(vector_index: VectorStoreIndex, query: str) -> str:
    """

    :param query:
    :param vector_index:
    :return:
    """
    retriever = await build_retriever(vector_index=vector_index, top_k=5)
    docs = retriever.retrieve(query)
    return docs[0].node.get_content()
