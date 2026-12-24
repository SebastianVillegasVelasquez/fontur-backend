import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.evaluation.models.orm import RagEvaluationResult, RagEvaluationRun

_UPDATABLE = (
    "question",
    "reference",
    "answer",
    "contexts",
    "context_sources",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "error",
)


class SQLAlchemyEvaluationRepository:
    """Persists evaluation runs, committing each write so progress survives."""

    __slots__ = ("session",)

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_run(self, run: RagEvaluationRun) -> RagEvaluationRun:
        self.session.add(run)
        await self.session.commit()
        return run

    async def get_run(self, run_id: uuid.UUID) -> RagEvaluationRun | None:
        return await self.session.get(RagEvaluationRun, run_id)

    async def list_results(self, run_id: uuid.UUID) -> list[RagEvaluationResult]:
        query = (
            select(RagEvaluationResult)
            .where(RagEvaluationResult.run_id == run_id)
            .order_by(RagEvaluationResult.question_id)
        )
        return list((await self.session.scalars(query)).all())

    async def save_result(self, result: RagEvaluationResult) -> None:
        """Inserts a result, or replaces the one of the same run and question."""
        query = select(RagEvaluationResult).where(
            RagEvaluationResult.run_id == result.run_id,
            RagEvaluationResult.question_id == result.question_id,
        )
        stored = (await self.session.scalars(query)).first()
        if stored is None:
            self.session.add(result)
        else:
            for name in _UPDATABLE:
                setattr(stored, name, getattr(result, name))
        await self.session.commit()
