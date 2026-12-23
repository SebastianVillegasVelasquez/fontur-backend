from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnswerScores:
    """RAGAS metrics of one answer, each in [0, 1] or None if it failed."""

    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    error: str | None = None
