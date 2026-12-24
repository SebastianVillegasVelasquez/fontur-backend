import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.exceptions import NoRelevantContextError
from app.rag.domain.embedding import embed_query
from app.rag.domain.models import DocumentChunk
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.domain.retriever import rerank_chunks, search_top_k_embeddings
from app.rag.evaluation.domain.relevance_judge import is_relevant
from app.rag.evaluation.domain.retrieval_metrics import hit_at_k, reciprocal_rank
from app.rag.evaluation.models import Span
from app.rag.evaluation.models.golden_entry import GoldenEntry


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """Rank of the first relevant chunk in each stage, None if there is none."""

    id: str
    question: str
    retrieval_rank: int | None
    rerank_rank: int | None


@dataclass(frozen=True, slots=True)
class StageMetrics:
    """Metrics of one stage averaged over all the questions."""

    hit_at_1: float
    hit_at_k: float
    mrr: float
    k: int


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    retrieval: StageMetrics
    rerank: StageMetrics
    questions: tuple[QuestionResult, ...]


class EvaluateRetrievalUseCase:
    """Measures the vector search and the reranker against the golden set.

    It runs the same two stages as 'AnswerQueryUseCase', without calling the LLM.
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        reranker: CrossEncoder,
        repository: AbstractDocumentRepository,
        top_k: int = 5,
        top_n: int = 3,
        similarity_cutoff: float | None = None,
        min_coverage: float = 0.5,
    ) -> None:
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.repository = repository
        self.top_k = top_k
        self.top_n = top_n
        self.similarity_cutoff = similarity_cutoff
        self.min_coverage = min_coverage

    async def execute(self, entries: Sequence[GoldenEntry]) -> RetrievalReport:
        """Evaluates every golden entry.

        Args:
            entries: Golden set entries.

        Returns:
            Averaged metrics per stage and the ranks of each question.

        Raises:
            ValueError: If there are no entries.
        """
        if not entries:
            raise ValueError("The golden set is empty")

        retrieval_flags: list[list[bool]] = []
        rerank_flags: list[list[bool]] = []
        results: list[QuestionResult] = []

        for entry in entries:
            candidates, reranked = await self._retrieve(entry.question)
            before = [self._is_hit(chunk, entry) for chunk in candidates]
            after = [self._is_hit(chunk, entry) for chunk in reranked]
            retrieval_flags.append(before)
            rerank_flags.append(after)
            results.append(
                QuestionResult(
                    id=entry.id,
                    question=entry.question,
                    retrieval_rank=self._first_rank(before),
                    rerank_rank=self._first_rank(after),
                )
            )

        return RetrievalReport(
            retrieval=self._average(retrieval_flags, self.top_k),
            rerank=self._average(rerank_flags, self.top_n),
            questions=tuple(results),
        )

    async def _retrieve(
        self, question: str
    ) -> tuple[list[DocumentChunk], list[DocumentChunk]]:
        embedding = await asyncio.to_thread(
            embed_query, embedding_model=self.embedding_model, query=question
        )
        candidates = await search_top_k_embeddings(
            query_embeddings=embedding,
            top_k=self.top_k,
            repository=self.repository,
        )
        try:
            reranked = await asyncio.to_thread(
                rerank_chunks,
                chunks=candidates,
                query=question,
                reranker=self.reranker,
                top_n=self.top_n,
                similarity_cutoff=self.similarity_cutoff,
            )
        except NoRelevantContextError:
            reranked = []
        return candidates, reranked

    def _is_hit(self, chunk: DocumentChunk, entry: GoldenEntry) -> bool:
        start = chunk.metadata["start_index"]
        span = Span(
            document_id=chunk.metadata["document_id"],
            start_index=start,
            end_index=start + len(chunk.content),
        )
        return any(
            is_relevant(
                span,
                Span(
                    document_id=evidence.document_id,
                    start_index=evidence.start_index,
                    end_index=evidence.end_index,
                ),
                self.min_coverage,
            )
            for evidence in entry.evidence
        )

    @staticmethod
    def _first_rank(flags: list[bool]) -> int | None:
        return flags.index(True) + 1 if True in flags else None

    @staticmethod
    def _average(rankings: list[list[bool]], k: int) -> StageMetrics:
        total = len(rankings)
        return StageMetrics(
            hit_at_1=sum(hit_at_k(r, 1) for r in rankings) / total,
            hit_at_k=sum(hit_at_k(r, k) for r in rankings) / total,
            mrr=sum(reciprocal_rank(r) for r in rankings) / total,
            k=k,
        )
