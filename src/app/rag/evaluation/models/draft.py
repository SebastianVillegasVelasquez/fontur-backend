from pydantic import BaseModel, Field


class DraftEvidence(BaseModel):
    document_id: str = Field(pattern=r"^[^/\\\s][^/\\]*\.md$")
    text: str = Field(min_length=2, pattern=r"^\S(?:[\s\S]*\S)?$")


class DraftQuestion(BaseModel):
    id: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(pattern=r"\S")
    evidence: tuple[DraftEvidence, ...]
