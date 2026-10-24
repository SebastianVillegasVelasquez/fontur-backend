from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    id: int
    doc_id: int
    content: str
    metadata: dict[str, Any]
    embedding: list[float] | None = None


@dataclass(frozen=True, slots=True)
class RawDocument:
    document_id: str
    file_path: str
    content: str
    metadata: dict[str, Any]
