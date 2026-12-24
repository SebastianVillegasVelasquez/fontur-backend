"""Response bodies shared by several routers, used to document the API."""

from pydantic import BaseModel


class StatusResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    """Body of the errors raised by the RAG components."""

    error: str
    message: str


class DetailResponse(BaseModel):
    """Body of the errors raised as HTTP exceptions."""

    detail: str
