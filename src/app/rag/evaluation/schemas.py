from typing import Annotated, Any

from pydantic import Field

from app.core.config import BaseModelConfig


class StrategyEvaluation(BaseModelConfig):
    strategy_name: Annotated[
        str,
        Field(
            min_length=1,
        ),
    ]
    chunk_size: int | None
    chunk_overlap: int | None
    strategy: Any


class EvaluationPromptRequest(BaseModelConfig):
    """
    Request body for '/rag/chunk/eval'.

    Unlike 'PromptRequest' (which always queries the single index built once
    at startup), this carries the chunking strategy/parameters the caller
    wants to test, so the index can be built dynamically against the
    matching pgvector table for this request only.
    """

    query: Annotated[
        str,
        Field(
            min_length=1,
        ),
    ]
    strategy_name: Annotated[
        str,
        Field(
            min_length=1,
            description="Key from the 'strategies' mapping, e.g. 'sentence'.",
        ),
    ]
    chunk_size: int | None
    chunk_overlap: int | None
    top_k: int = 5
