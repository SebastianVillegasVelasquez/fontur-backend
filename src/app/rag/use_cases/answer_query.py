from collections.abc import AsyncIterator

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.groq import Groq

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
        reranker: SentenceTransformerRerank,
        llm: Groq,
        similarity_cutoff: float | None = None,
    ) -> None:
        self.index = index
        self.reranker = reranker
        self.llm = llm
        self.similarity_cutoff = similarity_cutoff

    async def execute(self, data: AnswerQueryInput) -> AsyncIterator[str]:
        return await stream_answer(
            index=self.index,
            query=data.query,
            reranker=self.reranker,
            llm=self.llm,
            similarity_cutoff=self.similarity_cutoff,
        )
