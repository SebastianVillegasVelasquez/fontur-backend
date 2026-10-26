from collections.abc import AsyncIterator
from dataclasses import dataclass

from groq import AsyncGroq
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.shared import AnswerQueryInput, BaseAnswerQuery
from app.lab_evaluation.domain.strategies import (
    build_strategy_table_name,
    ensure_known_strategy,
)
from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.domain.models import build_chunk_model
from app.rag.use_cases.answer_query import AnswerQueryUseCase


@dataclass(frozen=True, slots=True, kw_only=True)
class LabAnswerQueryInput(AnswerQueryInput):
    """Query input that also selects the chunking strategy table to search.

    Attributes:
        strategy_name: Registered chunking strategy name.
        chunk_size: Chunk size used by the strategy, if it has one.
        chunk_overlap: Chunk overlap used by the strategy, if it has one.
    """

    strategy_name: str
    chunk_size: int | None
    chunk_overlap: int | None


class LabAnswerQuery(BaseAnswerQuery[LabAnswerQueryInput]):
    """Answers a query against the pgvector table of a chunking strategy."""

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        reranker: CrossEncoder,
        llm: AsyncGroq,
        llm_model: str,
        session: AsyncSession,
        top_n: int = 3,
        similarity_cutoff: float | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.llm = llm
        self.llm_model = llm_model
        self.session = session
        self.top_n = top_n
        self.similarity_cutoff = similarity_cutoff

    def execute(self, data: LabAnswerQueryInput) -> AsyncIterator[str]:
        """Streams the RAG answer using the requested strategy's own table.

        The strategy is validated here, not while streaming, so an unknown
        strategy fails before the response starts.

        Args:
            data: Query plus the strategy parameters that select the table.

        Returns:
            An async iterator of answer text chunks.

        Raises:
            UnknownChunkingStrategyError: If the strategy is not registered.
        """
        ensure_known_strategy(data.strategy_name)

        table_name = build_strategy_table_name(
            strategy_name=data.strategy_name,
            chunk_size=data.chunk_size,
            chunk_overlap=data.chunk_overlap,
        )
        use_case = AnswerQueryUseCase(
            reranker=self.reranker,
            llm=self.llm,
            llm_model=self.llm_model,
            embedding_model=self.embedding_model,
            pgvector_repo=PGVectorDocumentRepository(
                session=self.session, model=build_chunk_model(table_name)
            ),
            top_n=self.top_n,
            similarity_cutoff=self.similarity_cutoff,
        )
        return use_case.execute(AnswerQueryInput(query=data.query, top_k=data.top_k))
