from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.rag_ops.evaluations.gate import Gate, MetricKey
from app.rag_ops.ingestion.schemas import JobStatus


class DatasetResponse(BaseModel):
    """The golden set the next evaluations will use."""

    version: str
    question_count: int
    llm_calls_per_question: int = Field(description="Approximate.")


class CreateEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration_ids: list[str] = Field(min_length=1)
    question_limit: Annotated[int, Field(ge=1)] | None = Field(
        default=None, description="Only the first questions, to save LLM quota."
    )


class MetricResult(BaseModel):
    key: MetricKey
    value: float | None = Field(description="Average of the questions with a score.")
    previous_value: float | None = Field(
        description="Last run with the same configuration, dataset and questions."
    )
    threshold: float
    passed: bool | None


class EvaluationResponse(BaseModel):
    id: int
    status: JobStatus
    cancel_requested: bool
    configuration_id: str
    is_production: bool
    dataset_version: str | None
    question_count: int
    answered_count: int
    incomplete_count: int = Field(description="Answered, but lacking some metric.")
    below_threshold_count: int = Field(
        description="Questions with some metric below its threshold."
    )
    judge_model: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error_code: str | None = Field(
        examples=["llm_quota", "dataset_changed", "interrupted", "internal"]
    )
    error_message: str | None
    metrics: list[MetricResult]
    gate: Gate | None = Field(description="Null until the run ends with every metric.")


class ContextResponse(BaseModel):
    source: str | None
    text: str


class CaseMetric(BaseModel):
    key: MetricKey
    value: float | None
    passed: bool | None


class EvaluationCase(BaseModel):
    question_id: str
    question: str
    reference: str
    answer: str
    contexts: list[ContextResponse]
    metrics: list[CaseMetric]
    error: str | None
