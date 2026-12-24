import uuid

from groq import AsyncGroq, RateLimitError
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncEngine

from app.rag.adapters.pgvector_adapter import PGVectorDocumentRepository
from app.rag.evaluation.adapters.jsonl_golden_set import (
    golden_set_version,
    load_golden_set,
)
from app.rag.evaluation.adapters.sqlalchemy_evaluation_repository import (
    SQLAlchemyEvaluationRepository,
)
from app.rag.evaluation.models.orm import RagEvaluationRun
from app.rag.evaluation.ports.ports import AnswerJudge
from app.rag.evaluation.use_cases.evaluate_answers import (
    METRICS,
    EvaluateAnswersUseCase,
)
from app.rag_ops.configurations import CONFIGURATIONS
from app.rag_ops.job_queue import SqlJobQueue
from app.rag_ops.runner import JobError


class EvaluationQueue(SqlJobQueue):
    """The runs that answer the golden set and score the answers.

    Each question is stored as soon as it is scored, so a run that is retried
    only spends quota on the questions that lack a metric.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        embedding_model: SentenceTransformer,
        reranker: CrossEncoder,
        llm: AsyncGroq,
        judge: AnswerJudge,
    ) -> None:
        super().__init__(engine, RagEvaluationRun)
        self._embedding_model = embedding_model
        self._reranker = reranker
        self._llm = llm
        self._judge = judge

    async def run(self, job_id: uuid.UUID) -> None:
        await self._mark_running(job_id)
        async with self._session() as session:
            run = await session.get_one(RagEvaluationRun, job_id)
            if run.dataset_version != golden_set_version():
                raise JobError("dataset_changed", "The golden set is not the same")
            repository = SQLAlchemyEvaluationRepository(session)
            use_case = EvaluateAnswersUseCase(
                embedding_model=self._embedding_model,
                reranker=self._reranker,
                chunks=PGVectorDocumentRepository(
                    session, CONFIGURATIONS[run.configuration_id].model
                ),
                llm=self._llm,
                judge=self._judge,
                results=repository,
            )
            try:
                await use_case.execute(
                    load_golden_set(), run, job_id, limit=run.question_count
                )
            except RateLimitError as error:
                raise JobError("llm_quota", str(error)) from error
            incomplete = any(
                getattr(result, name) is None
                for result in await repository.list_results(job_id)
                for name in METRICS
            )
        await self._mark_finished(
            job_id, "completed_with_errors" if incomplete else "completed"
        )
