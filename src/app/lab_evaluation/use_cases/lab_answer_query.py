from collections.abc import AsyncIterator
from dataclasses import dataclass

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from app.core.database import connect_to_index
from app.core.shared import AnswerQueryInput, BaseAnswerQuery
from app.lab_evaluation.domain.strategies import (
    build_strategy_table_name,
    ensure_known_strategy,
)
from app.rag.domain.pipeline import stream_answer


@dataclass(frozen=True, slots=True)
class LabAnswerQueryInput(AnswerQueryInput):
    strategy_name: str
    chunk_size: int | None
    chunk_overlap: int | None


class LabAnswerQuery(BaseAnswerQuery[LabAnswerQueryInput]):
    """Answers a query against the pgvector table of a chunking strategy."""

    def __init__(
        self,
        embedding_model: HuggingFaceEmbedding,
        reranker: SentenceTransformerRerank,
        llm: Groq,
        similarity_cutoff: float | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.llm = llm
        self.similarity_cutoff = similarity_cutoff

    async def execute(self, data: LabAnswerQueryInput) -> AsyncIterator[str]:
        """Streams the RAG answer using the requested strategy's own table.

        Raises:
            UnknownChunkingStrategyError: If the strategy is not registered.
            NoRelevantContextError: If retrieval or reranking leaves no nodes.
        """
        ensure_known_strategy(data.strategy_name)

        table_name = build_strategy_table_name(
            strategy_name=data.strategy_name,
            chunk_size=data.chunk_size,
            chunk_overlap=data.chunk_overlap,
        )
        index = await connect_to_index(
            embedding_model=self.embedding_model, table_name=table_name
        )

        return await stream_answer(
            index=index,
            query=data.query,
            reranker=self.reranker,
            llm=self.llm,
            similarity_cutoff=self.similarity_cutoff,
        )
