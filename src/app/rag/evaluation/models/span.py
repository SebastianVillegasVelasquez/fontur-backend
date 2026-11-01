from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    document_id: str
    start_index: int
    end_index: int

    @property
    def length(self) -> int:
        return self.end_index - self.start_index

    def __post_init__(self):
        if self.start_index < 0 or self.start_index >= self.end_index:
            raise ValueError("Invalid span range")
