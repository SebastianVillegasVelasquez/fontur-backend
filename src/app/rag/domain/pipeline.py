from collections.abc import AsyncIterator
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.groq import Groq
from starlette.concurrency import iterate_in_threadpool

from app.rag.domain.retrieval import rerank_nodes, retrieve
from app.rag.domain.synthesis import build_synthesizer


async def stream_answer(
    index: VectorStoreIndex,
    query: str,
    reranker: SentenceTransformerRerank,
    llm: Groq,
    similarity_cutoff: float | None = None,
) -> AsyncIterator[str]:
    """Retrieves, reranks and starts synthesizing the answer for a query.

    Retrieval and reranking finish before this returns, so their errors
    surface before the HTTP response starts. Only the answer chunks are lazy.

    Raises:
        NoRelevantContextError: If retrieval or reranking leaves no nodes.
    """
    nodes = await retrieve(vector_index=index, query=query)
    nodes = rerank_nodes(
        nodes=nodes,
        query=query,
        reranker=reranker,
        similarity_cutoff=similarity_cutoff,
    )
    response: Any = build_synthesizer(llm=llm).synthesize(query=query, nodes=nodes)
    return iterate_in_threadpool(response.response_gen)
