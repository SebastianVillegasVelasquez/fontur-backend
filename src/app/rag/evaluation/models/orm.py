import uuid

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


class RagEvaluationRun(BaseORMModel):
    """One evaluation of the golden set, with the configuration it measured."""

    __tablename__ = "rag_evaluation_runs"

    llm_model: Mapped[str] = mapped_column(String(100), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    reranker_model: Mapped[str] = mapped_column(String(100), nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    top_n: Mapped[int] = mapped_column(Integer, nullable=False)
    similarity_cutoff: Mapped[float | None] = mapped_column(Float, nullable=True)


class RagEvaluationResult(BaseORMModel):
    """Answer and metrics of one golden question within a run.

    A metric is None when it could not be computed; 'error' says why.
    """

    __tablename__ = "rag_evaluation_results"
    __table_args__ = (
        UniqueConstraint("run_id", "question_id", name="uq_rag_eval_result_question"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("rag_evaluation_runs.id", ondelete="CASCADE"), nullable=False
    )
    question_id: Mapped[str] = mapped_column(String(16), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    reference: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    contexts: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
