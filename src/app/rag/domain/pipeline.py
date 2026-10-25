from collections.abc import AsyncIterator

from groq import AsyncGroq
from llama_index.core import VectorStoreIndex
from sentence_transformers import CrossEncoder

from app.rag.domain.retrieval import rerank_nodes, retrieve
from app.rag.domain.synthesis import stream_synthesis


async def stream_answer(
    index: VectorStoreIndex,
    query: str,
    reranker: CrossEncoder,
    llm: AsyncGroq,
    llm_model: str,
    top_n: int = 3,
    similarity_cutoff: float | None = None,
) -> AsyncIterator[str]:
    """Retrieves, reranks and starts synthesizing the answer for a query.

    Retrieval and reranking finish before this returns, so their errors
    surface before the HTTP response starts. Only the answer chunks are lazy.

    Args:
        index: Vector index to retrieve candidates from.
        query: User query.
        reranker: Cross-encoder loaded once at startup.
        llm: Groq client built once at startup.
        llm_model: Groq model name used for the completion.
        top_n: Number of nodes kept after reranking.
        similarity_cutoff: Optional minimum score applied before reranking.

    Returns:
        An async iterator of answer text chunks.

    Raises:
        NoRelevantContextError: If retrieval or reranking leaves no nodes.
    """
    nodes = await retrieve(vector_index=index, query=query)
    nodes = rerank_nodes(
        nodes=nodes,
        query=query,
        reranker=reranker,
        top_n=top_n,
        similarity_cutoff=similarity_cutoff,
    )
    return await stream_synthesis(llm=llm, model=llm_model, query=query, nodes=nodes)
