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
