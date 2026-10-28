import enum
import uuid
from typing import Annotated, Any, Literal

from pydantic import Field

from app.core.config import BaseModelConfig


class StrategyEvaluation(BaseModelConfig):
    strategy_name: Annotated[str, Field(min_length=1)]
    chunk_size: int | None
    chunk_overlap: int | None
    strategy: Any


class EvaluationPromptRequest(BaseModelConfig):
    """
    Request body for the chunking strategy evaluation endpoint.

    Unlike 'PromptRequest' (which always queries the single index built once
    at startup), this carries the chunking strategy/parameters the caller
    wants to test, so the index can be built dynamically against the
    matching pgvector table for this request only.
    """

    query: Annotated[str, Field(min_length=1)]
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


class Strategy(enum.StrEnum):
    """
    Chunking strategies exposed by the evaluation catalog.

    Values match the 'strategy' column of the 'evaluation_catalog' table.
    """

    SIMPLE = "simple"
    SENTENCE = "sentence"
    RECURSIVE = "recursive"


class LabEvaluationCatalog(BaseModelConfig):
    """
    Catalog entry returned to the client.

    Built from an 'EvaluationCatalog' ORM row (the base config enables
    'from_attributes'), so it exposes only the fields the frontend needs and
    keeps internal details, such as the pgvector table name, out of the API.
    """

    id: uuid.UUID
    strategy: Strategy
    description: str
    chunk_size: Literal[512, 512, 512] | None
    chunk_overlap: Literal[30, 50, 70] | None


class StrategyFeedBackRequest(BaseModelConfig):
    """
    Strategy option feedback.
    """

    strategy_id: uuid.UUID
    is_useful: bool
    feedback_text: (
        Annotated[
            str,
            Field(
                min_length=1,
                max_length=150,
                description="Plain text response feedback.",
                frozen=True,
            ),
        ]
        | None
    ) = None
