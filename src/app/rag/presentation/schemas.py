from typing import Annotated

from pydantic import Field

from app.core.config import BaseModelConfig


class PromptRequest(BaseModelConfig):
    query: Annotated[
        str,
        Field(
            min_length=1,
        ),
    ]
    top_k: int = 5


class PromptResponse(BaseModelConfig):
    response: str
