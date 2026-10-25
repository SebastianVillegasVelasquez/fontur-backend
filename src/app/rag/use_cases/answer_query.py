from collections.abc import AsyncIterator

from groq import AsyncGroq
from llama_index.core import VectorStoreIndex
from sentence_transformers import CrossEncoder

from app.core.shared import AnswerQueryInput, BaseAnswerQuery
from app.rag.domain.pipeline import stream_answer


class AnswerQueryUseCase(BaseAnswerQuery[AnswerQueryInput]):
    """Answers a query against the default index built at startup.

    Dependencies are long-lived and read-only, so one instance is safe to
    share between concurrent requests.
    """

    def __init__(
        self,
        index: VectorStoreIndex,
        reranker: CrossEncoder,
        llm: AsyncGroq,
        llm_model: str,
        top_n: int = 3,
        similarity_cutoff: float | None = None,
    ) -> None:
        self.index = index
        self.reranker = reranker
        self.llm = llm
        self.llm_model = llm_model
        self.top_n = top_n
        self.similarity_cutoff = similarity_cutoff

    async def execute(self, data: AnswerQueryInput) -> AsyncIterator[str]:
        """Streams the answer for the query.

        Args:
            data: Per-request input holding the user query.

        Returns:
            An async iterator of answer text chunks.

        Raises:
            NoRelevantContextError: If retrieval or reranking leaves no nodes.
        """
        return await stream_answer(
            index=self.index,
            query=data.query,
            reranker=self.reranker,
            llm=self.llm,
            llm_model=self.llm_model,
            top_n=self.top_n,
            similarity_cutoff=self.similarity_cutoff,
        )
