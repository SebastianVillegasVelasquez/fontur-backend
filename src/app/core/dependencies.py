from fastapi import Request
from llama_index.core import VectorStoreIndex


def get_vector_index(request: Request) -> VectorStoreIndex:
    """
    Returns a vector store index from the application state.

    This function acts like a dependency injection for the vector store index.

    :param request: A FastAPI request object.
    :return: VectorStoreIndex
    """
    return request.app.state.vector_index
