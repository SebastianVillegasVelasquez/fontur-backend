from collections.abc import AsyncIterator
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore
from llama_index.llms.groq import Groq
from starlette.concurrency import iterate_in_threadpool

from app.rag.domain.retrieval import rerank_nodes, retrieve
from app.rag.domain.synthesis import build_synthesizer


class AnswerQueryUseCase:
    """Answers a user query with the retrieve, rerank and synthesize pipeline.

    The attributes are the long-lived dependencies built at startup. They are
    read-only after construction, so a single instance is safe to share
    between concurrent requests. Per-request data goes through `execute`.

    Attributes:
        index: Vector index used for the first retrieval stage.
        reranker: Local cross-encoder that narrows the retrieved candidates.
        llm: LLM used to synthesize the answer.
        similarity_cutoff: Minimum score applied before reranking, if any.
    """

    __slots__ = ("index", "llm", "reranker", "similarity_cutoff")

    def __init__(
        self,
        index: VectorStoreIndex,
        reranker: SentenceTransformerRerank,
        llm: Groq,
        similarity_cutoff: float | None = None,
    ):
        """Initializes the use case with its dependencies.

        Args:
            index: Vector index used for the first retrieval stage.
            reranker: Local cross-encoder that narrows the candidates.
            llm: LLM used to synthesize the answer.
            similarity_cutoff: Minimum score applied before reranking.
        """
        self.index = index
        self.reranker = reranker
        self.llm = llm
        self.similarity_cutoff = similarity_cutoff

    async def execute(self, query: str) -> AsyncIterator[str]:
        """Retrieves, reranks and starts synthesizing the answer for a query.

        Retrieval and reranking run before this method returns, so their
        errors surface before the HTTP response starts. Only the chunks of the
        answer are produced lazily by the returned iterator.

        Args:
            query: The user question.

        Returns:
            An async iterator yielding the answer text chunk by chunk.

        Raises:
            NoRelevantContextError: If retrieval or reranking leaves no nodes.
        """
        nodes: list[NodeWithScore] = await retrieve(
            vector_index=self.index, query=query
        )
        nodes = rerank_nodes(
            nodes=nodes,
            query=query,
            reranker=self.reranker,
            similarity_cutoff=self.similarity_cutoff,
        )

        synthesizer = build_synthesizer(llm=self.llm)
        response: Any = synthesizer.synthesize(query=query, nodes=nodes)

        return iterate_in_threadpool(response.response_gen)
