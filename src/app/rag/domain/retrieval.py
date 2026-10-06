from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.postprocessor import (
    SentenceTransformerRerank,
    SimilarityPostprocessor,
)
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.vector_stores import MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from structlog import get_logger

from app.core.config import ProjectConfig
from app.core.exceptions import NoRelevantContextError

logger = get_logger()


async def build_retriever(
    vector_index: VectorStoreIndex,
    top_k: int = 5,
    query_mode: VectorStoreQueryMode = VectorStoreQueryMode.DEFAULT,
    filters: MetadataFilters | None = None,
) -> BaseRetriever:
    """
    Builds retriever instance from the index.

    Uses connect_to_index() method to connect to the index
    and then creates a retriever instance from it.

    'query_mode' and 'filters' are both pushed down into the same
    retrieval query (one round trip to Postgres), this is the first,
    cheap stage of the pipeline: lexical (VectorStoreQueryMode.TEXT_SEARCH)
    and/or metadata filtering happen together, before any embedding or
    reranker model gets involved. The default ('DEFAULT' mode, no filters)
    keeps today's plain semantic search behavior unchanged.

    :param vector_index: The vector index to use.
    :param top_k: Top k results to return.
    :param query_mode: VectorStoreQueryMode (DEFAULT=semantic, TEXT_SEARCH=lexical, HYBRID=both fused).
    :param filters: Optional MetadataFilters to narrow the candidates in the same query.
    :return: BaseRetriever
    """

    retriever = vector_index.as_retriever(
        similarity_top_k=top_k,
        vector_store_query_mode=query_mode,
        filters=filters,
    )
    return retriever


async def retrieve(
    vector_index: VectorStoreIndex,
    query: str,
    query_mode: VectorStoreQueryMode = VectorStoreQueryMode.DEFAULT,
    filters: MetadataFilters | None = None,
) -> list[NodeWithScore]:
    """
    Retrieves the first-stage candidate nodes for a query.

    :param query: User query.
    :param vector_index: The vector index to use.
    :param query_mode: VectorStoreQueryMode forwarded to 'build_retriever'.
    :param filters: Optional MetadataFilters forwarded to 'build_retriever'.
    :return: list[NodeWithScore]
    :raises NoRelevantContextError: If no candidates were found at all.
    """
    retriever = await build_retriever(
        vector_index=vector_index, top_k=5, query_mode=query_mode, filters=filters
    )
    docs: list[NodeWithScore] = await retriever.aretrieve(query)
    if not docs:
        logger.error(
            "No relevant context found", query=query, error="NoRelevantContextError"
        )
        raise NoRelevantContextError(
            f"No relevant context were found for the query: {query}"
        )
    return docs


def rerank_nodes(
    nodes: list[NodeWithScore],
    query: str,
    reranker: SentenceTransformerRerank,
) -> list[NodeWithScore]:
    """
    Narrows the first-stage candidates down with a local semantic pass.

    This is the second stage of the cascade: it never queries Postgres or
    an LLM, it only re-scores the text of the nodes already fetched by
    'retrieve'. If 'ProjectConfig.RERANK_SIMILARITY_CUTOFF' is set, nodes
    below that score are dropped first; then the cross-encoder reranker
    reorders and keeps its top 'RERANKER_TOP_N'.

    :param nodes: Candidate nodes returned by 'retrieve'.
    :param query: User query, needed to score relevance against each node.
    :param reranker: SentenceTransformerRerank loaded once at startup.
    :return: list[NodeWithScore], narrowed down.
    :raises NoRelevantContextError: If narrowing removes every candidate.
    """

    query_bundle = QueryBundle(query_str=query)

    if ProjectConfig.RERANK_SIMILARITY_CUTOFF is not None:
        cutoff = SimilarityPostprocessor(
            similarity_cutoff=ProjectConfig.RERANK_SIMILARITY_CUTOFF
        )
        nodes = cutoff.postprocess_nodes(nodes, query_bundle=query_bundle)

    nodes = reranker.postprocess_nodes(nodes, query_bundle=query_bundle)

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
