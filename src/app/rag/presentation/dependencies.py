from fastapi import Request

from app.rag.use_cases.answer_query import AnswerQueryUseCase


def get_answer_query(request: Request) -> AnswerQueryUseCase:
    """Builds the default answer-query use case from the objects stored at startup."""
    state = request.app.state
    return AnswerQueryUseCase(
        index=state.vector_index,
        reranker=state.reranker,
        llm=state.llm,
        similarity_cutoff=state.config.RERANK_SIMILARITY_CUTOFF,
    )
