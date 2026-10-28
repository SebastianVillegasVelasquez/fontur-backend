import uuid

from sqlalchemy import Boolean, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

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
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=True)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=True)

    chunking_feedback: Mapped[list["StrategyFeedBack"]] = relationship(
        back_populates="catalog",
        cascade="all, delete-orphan",
    )


class StrategyFeedBack(BaseORMModel):
    __tablename__ = "chunking_strategy_feedback"
    is_useful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    feedback_text: Mapped[str] = mapped_column(String(150), nullable=True)
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_catalog.id"), nullable=False, index=True
    )
    catalog: Mapped["EvaluationCatalog"] = relationship(
        back_populates="chunking_feedback", lazy="selectin"
    )
