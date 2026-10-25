from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from sentence_transformers import CrossEncoder
from structlog import get_logger

from app.core.exceptions import NoRelevantContextError

logger = get_logger()


async def build_retriever(
    vector_index: VectorStoreIndex,
    top_k: int = 5,
    query_mode: VectorStoreQueryMode = VectorStoreQueryMode.DEFAULT,
    filters: MetadataFilters | None = None,
) -> BaseRetriever:
    """Builds a retriever from the vector index.

    'query_mode' and 'filters' are both pushed down into the same retrieval
    query (one round trip to Postgres). This is the first, cheap stage of the
    pipeline: lexical search (TEXT_SEARCH) and/or metadata filtering happen
    together, before any embedding or reranker model gets involved. The
    defaults (DEFAULT mode, no filters) keep plain semantic search.

    Args:
        vector_index: Vector index to retrieve from.
        top_k: Number of candidates to return.
        query_mode: DEFAULT is semantic, TEXT_SEARCH is lexical and HYBRID
            fuses both.
        filters: Optional metadata filters that narrow the candidates in the
            same query.

    Returns:
        The configured retriever.
    """
    return vector_index.as_retriever(
        similarity_top_k=top_k,
        vector_store_query_mode=query_mode,
        filters=filters,
    )


async def retrieve(
    vector_index: VectorStoreIndex,
    query: str,
    query_mode: VectorStoreQueryMode = VectorStoreQueryMode.DEFAULT,
    filters: MetadataFilters | None = None,
) -> list[NodeWithScore]:
    """Retrieves the first-stage candidate nodes for a query.

    Args:
        vector_index: Vector index to retrieve from.
        query: User query.
        query_mode: Forwarded to 'build_retriever'.
        filters: Forwarded to 'build_retriever'.

    Returns:
        The candidate nodes with their first-stage scores.

    Raises:
        NoRelevantContextError: If no candidates were found at all.
    """
    retriever = await build_retriever(
        vector_index=vector_index, top_k=5, query_mode=query_mode, filters=filters
    )
    candidates: list[NodeWithScore] = await retriever.aretrieve(query)
    if not candidates:
        logger.error(
            "No relevant context found", query=query, error="NoRelevantContextError"
        )
        raise NoRelevantContextError(
            f"No relevant context were found for the query: {query}"
        )
    return candidates


def rerank_nodes(
    nodes: list[NodeWithScore],
    query: str,
    reranker: CrossEncoder,
    top_n: int = 3,
    similarity_cutoff: float | None = None,
) -> list[NodeWithScore]:
    """Narrows the first-stage candidates down with a local semantic pass.

    This is the second stage of the cascade: it never queries Postgres or an
    LLM, it only re-scores the text of the nodes already fetched by
    'retrieve'. If 'similarity_cutoff' is set, nodes below that score are
    dropped first; then the cross-encoder reorders the rest and keeps the
    best 'top_n'.

    Args:
        nodes: Candidate nodes returned by 'retrieve'.
        query: User query, needed to score relevance against each node.
        reranker: Cross-encoder loaded once at startup.
        top_n: Number of nodes to keep after reranking.
        similarity_cutoff: Optional minimum score applied before reranking.

    Returns:
        The best 'top_n' nodes, ordered from most to least relevant.

    Raises:
        NoRelevantContextError: If narrowing removes every candidate.
    """
    if similarity_cutoff is not None:
        nodes = [
            node
            for node in nodes
            if node.score is not None and node.score >= similarity_cutoff
        ]

    if nodes:
        scores = reranker.predict([(query, node.get_content()) for node in nodes])
        ranked = sorted(
            zip(nodes, scores, strict=True), key=lambda pair: pair[1], reverse=True
        )
        nodes = [
            NodeWithScore(node=node.node, score=float(score))
            for node, score in ranked[:top_n]
        ]

    if not nodes:
        logger.error(
            "No relevant context left after reranking",
            query=query,
            error="NoRelevantContextError",
        )
        raise NoRelevantContextError(
            f"Reranking discarded every candidate for query: {query}"
        )

    return nodes
