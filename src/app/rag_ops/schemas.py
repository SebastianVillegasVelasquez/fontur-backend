from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

TimeWindow = Literal["24h", "7d", "30d", "90d"]
Rate = Annotated[float, Field(ge=0, le=1)]


class ConfigurationResponse(BaseModel):
    """Sizes are characters, null when the strategy uses its defaults."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(examples=["recursive-256-20"])
    strategy: str
    chunk_size: int | None
    chunk_overlap: int | None
    is_production: bool


class ConfigurationSummary(ConfigurationResponse):
    chunk_count: int


class DocumentTotals(BaseModel):
    total: int
    added_in_window: int


class QueryTotals(BaseModel):
    total: int
    failed: int
    cancelled: int


class FeedbackTotals(BaseModel):
    """Votes given in the chunking laboratory. The chat does not collect votes."""

    positive_rate: Rate | None
    vote_count: int


class DailyUsage(BaseModel):
    day: date
    queries: int
    latency_p95_ms: int | None


HealthStatus = Literal["ok", "warning", "critical"]


class OpsSummary(BaseModel):
    window: TimeWindow
    generated_at: datetime
    production: ConfigurationSummary
    index_health: HealthStatus | None = Field(
        description="Null until the first reconciliation."
    )
    indexed_configuration_count: int
    source_documents: DocumentTotals
    queries: QueryTotals
    latency_p95_ms: int | None = Field(description="Answered queries only.")
    zero_result_rate: Rate | None = Field(
        description="Queries that reached the model without any chunk."
    )
    feedback: FeedbackTotals
    daily: list[DailyUsage] = Field(description="One item per day, in Bogota time.")
