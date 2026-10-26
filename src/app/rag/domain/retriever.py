from sentence_transformers import CrossEncoder
from structlog import get_logger

from app.core.exceptions import NoRelevantContextError
from app.rag.domain.models import DocumentChunk
from app.rag.domain.ports import AbstractDocumentRepository

logger = get_logger()


async def search_top_k_embeddings(
    query_embeddings: list[float],
    top_k: int,
    repository: AbstractDocumentRepository,
) -> list[DocumentChunk]:
    """Fetches the first-stage candidates closest to the query vector.

    Args:
        query_embeddings: Embedded user query.
        top_k: Number of candidates to fetch.
        repository: Store holding the embedded chunks.

    Returns:
        Candidate chunks ordered from most to least similar.
    """
    return await repository.search_similar(
        query_embedding=query_embeddings, limit=top_k
    )


def rerank_chunks(
    chunks: list[DocumentChunk],
    query: str,
    reranker: CrossEncoder,
    top_n: int = 3,
    similarity_cutoff: float | None = None,
) -> list[DocumentChunk]:
    """Narrows the first-stage candidates down with a cross-encoder.

    This is the second stage of the cascade: it never queries Postgres or an
    LLM, it only re-scores the text of the chunks already fetched. The model
    call is CPU-bound and blocking, so async callers should run it in a worker
    thread.

    Args:
        chunks: Candidate chunks returned by 'search_top_k_embeddings'.
        query: User query, needed to score relevance against each chunk.
        reranker: Cross-encoder loaded once at startup.
        top_n: Number of chunks to keep.
        similarity_cutoff: Optional minimum cross-encoder score; chunks scoring
            below it are dropped before keeping the best 'top_n'.

    Returns:
        The best 'top_n' chunks, ordered from most to least relevant.

    Raises:
        NoRelevantContextError: If there are no candidates or the cutoff
            removes all of them.
    """
    if chunks:
        scores = reranker.predict([(query, chunk.content) for chunk in chunks])
        ranked = sorted(
            zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True
        )
        if similarity_cutoff is not None:
            ranked = [pair for pair in ranked if pair[1] >= similarity_cutoff]
        chunks = [chunk for chunk, _ in ranked[:top_n]]

    if not chunks:
        logger.error(
            "No relevant context left after reranking",
            query=query,
            error="NoRelevantContextError",
        )
        raise NoRelevantContextError(
            f"Reranking discarded every candidate for query: {query}"
        )

    return chunks
