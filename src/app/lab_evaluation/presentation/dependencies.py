from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_async_session
from app.lab_evaluation.domain.models import StrategyFeedBack
from app.lab_evaluation.use_cases.lab_answer_query import LabAnswerQuery
from app.lab_evaluation.use_cases.strategy_feedback import StrategyFeedBackUseCase
from app.rag.adapters.sqlalchemy_adapter import SQLAlchemyRepository


def get_lab_answer_query(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_async_session)],
) -> LabAnswerQuery:
    """Builds the lab use case from the startup objects and the request session."""
    state = request.app.state
    return LabAnswerQuery(
        embedding_model=state.embedding_model,
        reranker=state.reranker,
        llm=state.llm,
        llm_model=state.config.LLM_MODEL,
        session=session,
        top_n=state.config.RERANKER_TOP_N,
        similarity_cutoff=state.config.RERANK_SIMILARITY_CUTOFF,
    )


def get_strategy_feedback_use_case(
    session: Annotated[AsyncSession, Depends(get_async_session)],
) -> StrategyFeedBackUseCase:
    repository = SQLAlchemyRepository(session=session, model=StrategyFeedBack)

    return StrategyFeedBackUseCase(repository=repository)
