from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GoldenEntryEvidence:
    document_id: str
    start_index: int
    end_index: int
    text: str


@dataclass(frozen=True, slots=True)
class GoldenEntry:
    id: str
    question: str
    evidence: tuple[GoldenEntryEvidence, ...]
    reference: str | None = None


@dataclass(frozen=True, slots=True)
class GoldenSetBuildIssue:
    """A problem found while building one entry of the golden set."""

    location: str
    error_type: str
    message: str

    def __repr__(self):
        return f"[{self.error_type} en {self.location}] {self.message}"
