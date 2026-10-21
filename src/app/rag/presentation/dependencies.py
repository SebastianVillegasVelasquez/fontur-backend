from fastapi import Request

from app.rag.use_cases.answer_query import AnswerQueryUseCase


def get_answer_query_use_case(request: Request) -> AnswerQueryUseCase:
    """Builds the answer-query use case from the objects stored at startup.

    The use case only holds references, so creating one per request is cheap
    and the heavy models stay unique in the application state.

    Args:
        request: The incoming FastAPI request.

    Returns:
        A use case wired with the index, reranker, LLM and similarity cutoff.
    """
    state = request.app.state
    return AnswerQueryUseCase(
        index=state.vector_index,
        reranker=state.reranker,
        llm=state.llm,
        similarity_cutoff=state.config.RERANK_SIMILARITY_CUTOFF,
    )
