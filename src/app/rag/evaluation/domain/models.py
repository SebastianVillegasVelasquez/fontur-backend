from sqlalchemy import Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.shared import BaseORMModel


class EvaluationCatalog(BaseORMModel):
    """
    Table definition to store the catalog options to RAG.
    """

    __tablename__ = "evaluation_catalog"
    __table_args__ = (
        UniqueConstraint(
            "strategy",
            "chunk_size",
            "chunk_overlap",
            name="uq_eval_catalog_strategy_params",
            postgresql_nulls_not_distinct=True,
        ),
    )

    strategy: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[str] = mapped_column(String(100), nullable=False)
    chunk_size: Mapped[int] = mapped_column(Integer(), nullable=True)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=True)
