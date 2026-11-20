import asyncio
from collections.abc import AsyncIterator

from groq import AsyncGroq
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.exceptions import NoRelevantContextError
from app.core.shared import AnswerQueryInput, BaseAnswerQuery
from app.rag.domain.embedding import embed_query
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.domain.prompts import build_messages
from app.rag.domain.retriever import rerank_chunks, search_top_k_embeddings


class AnswerQueryUseCase(BaseAnswerQuery[AnswerQueryInput]):
    """Answers a query against the chunks stored in pgvector.

    The models and the Groq client are long-lived and read-only, so they can
    be shared between requests. The repository wraps a request-scoped
    session, so the use case itself is built once per request.
    """

    def __init__(
        self,
        reranker: CrossEncoder,
        llm: AsyncGroq,
        llm_model: str,
        embedding_model: SentenceTransformer,
        pgvector_repo: AbstractDocumentRepository,
        top_n: int = 3,
        similarity_cutoff: float | None = None,
    ) -> None:
        self.reranker = reranker
        self.llm_client = llm
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.pgvector_repo = pgvector_repo
        self.top_n = top_n
        self.similarity_cutoff = similarity_cutoff

    async def execute(self, data: AnswerQueryInput) -> AsyncIterator[str]:
        """Streams the answer for the query.

        Retrieval and reranking run when the first chunk is requested, so
        their errors surface while the response is already being streamed.
        If reranking leaves no relevant chunks, the model is still called with
        an empty context so the tutor can refer the student instead of failing.

        Args:
            data: Per-request input holding the query and the candidate count.

        Yields:
            Answer text chunks as the model produces them.
        """
        query_embedding = await asyncio.to_thread(
            embed_query, embedding_model=self.embedding_model, query=data.query
        )

        candidates = await search_top_k_embeddings(
            query_embeddings=query_embedding,
            top_k=data.top_k,
            repository=self.pgvector_repo,
        )
        try:
            chunks = await asyncio.to_thread(
                rerank_chunks,
                chunks=candidates,
                query=data.query,
                reranker=self.reranker,
                top_n=self.top_n,
                similarity_cutoff=self.similarity_cutoff,
            )
        except NoRelevantContextError:
            chunks = []

        stream = await self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=build_messages(
                query=data.query, context=[chunk.content for chunk in chunks]
            ),
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and (delta := chunk.choices[0].delta.content):
                yield delta
