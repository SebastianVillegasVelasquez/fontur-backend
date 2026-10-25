from fastapi import Request

from app.lab_evaluation.use_cases.lab_answer_query import LabAnswerQuery


def get_lab_answer_query(request: Request) -> LabAnswerQuery:
    """Builds the lab use case from the objects stored at startup."""
    state = request.app.state
    return LabAnswerQuery(
        embedding_model=state.embedding_model,
        reranker=state.reranker,
        llm=state.llm,
        llm_model=state.config.LLM_MODEL,
        top_n=state.config.RERANKER_TOP_N,
        similarity_cutoff=state.config.RERANK_SIMILARITY_CUTOFF,
    )
