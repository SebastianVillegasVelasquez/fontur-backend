import enum
import uuid
from typing import Literal

from app.core.config import BaseModelConfig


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
    chunk_size: Literal[512, 1024, 2048] | None
    chunk_overlap: Literal[100, 200, 300] | None
