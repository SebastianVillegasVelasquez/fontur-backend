from sqlalchemy import Float, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


class EvaluationRun(BaseORMModel):
    __tablename__ = "evaluation_runs"

    query: Mapped[str] = mapped_column(String, nullable=True)
    reference: Mapped[str] = mapped_column(String, nullable=True)
    answer: Mapped[str] = mapped_column(String, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
