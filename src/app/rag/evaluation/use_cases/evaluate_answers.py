import asyncio
import uuid
from collections.abc import Callable, Sequence

from groq import AsyncGroq
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.core.exceptions import NoRelevantContextError
from app.rag.domain.embedding import embed_query
from app.rag.domain.models import DocumentChunk
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.domain.prompts import build_messages
from app.rag.domain.retriever import rerank_chunks, search_top_k_embeddings
from app.rag.evaluation.models.golden_entry import GoldenEntry
from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun
from app.rag.evaluation.ports.ports import AnswerJudge, EvaluationRepository

METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)
_CONFIGURATION = (
    "llm_model",
    "embedding_model",
    "reranker_model",
    "top_k",
    "top_n",
    "similarity_cutoff",
)


class EvaluateAnswersUseCase:
    """Answers each golden question like the tutor does, scores it and saves it."""

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        reranker: CrossEncoder,
        chunks: AbstractDocumentRepository,
        llm: AsyncGroq,
        judge: AnswerJudge,
        results: EvaluationRepository,
    ) -> None:
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.chunks = chunks
        self.llm = llm
        self.judge = judge
        self.results = results

    async def execute(
        self,
        entries: Sequence[GoldenEntry],
        run: RagEvaluationRun,
        resume_run_id: uuid.UUID | None = None,
        on_result: Callable[[RagEvaluationResult], None] | None = None,
        limit: int | None = None,
    ) -> uuid.UUID:
        """Evaluates the golden set, persisting one question at a time.

        Args:
            entries: Golden entries, all with a reference answer.
            run: Configuration to measure; stored unless a run is resumed.
            resume_run_id: Run to complete. Questions that already have every
                metric are skipped.
            on_result: Called after each result is saved.
            limit: Evaluate only the first 'limit' entries, to save LLM quota.
                All of them by default.

        Returns:
            Id of the run.

        Raises:
            ValueError: If 'limit' is lower than 1, an entry lacks a reference,
                or the run to resume does not exist or was made with another
                configuration.
        """
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        entries = entries[:limit]
        missing = [entry.id for entry in entries if not entry.reference]
        if missing:
            raise ValueError(f"Questions without reference answer: {missing}")

        done: set[str] = set()
        if resume_run_id is None:
            run_id = (await self.results.create_run(run)).id
        else:
            await self._check_resumable(resume_run_id, run)
            run_id = resume_run_id
            done = {
                result.question_id
                for result in await self.results.list_results(run_id)
                if all(getattr(result, name) is not None for name in METRICS)
            }

        for entry in entries:
            if entry.id in done:
                continue
            result = await self._evaluate(entry, run, run_id)
            await self.results.save_result(result)
            if on_result:
                on_result(result)
        return run_id

    async def _check_resumable(self, run_id: uuid.UUID, run: RagEvaluationRun) -> None:
        stored = await self.results.get_run(run_id)
        if stored is None:
            raise ValueError(f"Run {run_id} does not exist")
        for name in _CONFIGURATION:
            if getattr(stored, name) != getattr(run, name):
                raise ValueError(f"Run {run_id} used a different {name}")

    async def _evaluate(
        self, entry: GoldenEntry, run: RagEvaluationRun, run_id: uuid.UUID
    ) -> RagEvaluationResult:
        chunks = await self._retrieve(entry.question, run)
        contexts = [chunk.content for chunk in chunks]
        completion = await self.llm.chat.completions.create(
            model=run.llm_model,
            messages=build_messages(query=entry.question, context=contexts),
        )
        answer = completion.choices[0].message.content or ""
        scores = await self.judge.score(
            question=entry.question,
            answer=answer,
            contexts=contexts,
            reference=entry.reference or "",
        )
        return RagEvaluationResult(
            run_id=run_id,
            question_id=entry.id,
            question=entry.question,
            reference=entry.reference,
            answer=answer,
            contexts=contexts,
            context_sources=[chunk.metadata["document_id"] for chunk in chunks],
            faithfulness=scores.faithfulness,
            answer_relevancy=scores.answer_relevancy,
            context_precision=scores.context_precision,
            context_recall=scores.context_recall,
            error=scores.error,
        )

    async def _retrieve(
        self, question: str, run: RagEvaluationRun
    ) -> list[DocumentChunk]:
        embedding = await asyncio.to_thread(
            embed_query, embedding_model=self.embedding_model, query=question
        )
        candidates = await search_top_k_embeddings(
            query_embeddings=embedding, top_k=run.top_k, repository=self.chunks
        )
        try:
            return await asyncio.to_thread(
                rerank_chunks,
                chunks=candidates,
                query=question,
                reranker=self.reranker,
                top_n=run.top_n,
                similarity_cutoff=run.similarity_cutoff,
            )
        except NoRelevantContextError:
            return []
