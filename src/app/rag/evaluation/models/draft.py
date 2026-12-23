from pydantic import BaseModel, Field


class DraftEvidence(BaseModel):
    # Relative POSIX path of any format the ingestion reads.
    document_id: str = Field(
        pattern=r"^[^/\\\s][^/\\]*(?:/[^/\\]+)*\.(?i:md|docx|pdf)$"
    )
    text: str = Field(min_length=2, pattern=r"^\S(?:[\s\S]*\S)?$")


class DraftQuestion(BaseModel):
    id: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(pattern=r"\S")
    # Expected answer, needed by the metrics that compare against ground truth.
    reference: str | None = Field(default=None, pattern=r"\S")
    evidence: tuple[DraftEvidence, ...]
