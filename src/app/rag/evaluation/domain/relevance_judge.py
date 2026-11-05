import math
from collections.abc import Sequence

from app.rag.evaluation.models import Span


def is_relevant(chunk: Span, evidence: Span, min_coverage: float = 0.5) -> bool:
    """Checks whether a chunk covers enough of the evidence span.

    Args:
        chunk: Span returned by the retriever.
        evidence: Ground-truth span that should be retrieved.
        min_coverage: Minimum fraction of the evidence that the chunk must
            cover, in the range (0, 1].

    Returns:
        True if the overlap is at least `min_coverage` of the evidence length.

    Raises:
        ValueError: If `min_coverage` is not in the range (0, 1].
    """
    if not (0 < min_coverage <= 1):
        raise ValueError("min_coverage must be in the range (0, 1]")
    overlap = overlap_chars(chunk=chunk, evidence=evidence)
    needed = evidence.length * min_coverage
    return overlap >= needed or math.isclose(overlap, needed)


def overlap_chars(chunk: Span, evidence: Span) -> int:
    """Counts the characters shared by two spans.

    Args:
        chunk: Chunk span document.
        evidence: Evidence span document.

    Returns:
        Number of overlapping characters, or 0 if the spans belong to
        different documents or do not overlap.
    """
    if chunk.document_id != evidence.document_id:
        return 0

    result = min(chunk.end_index, evidence.end_index) - max(
        chunk.start_index, evidence.start_index
    )

    if result < 0:
        return 0
    return result


def relevance_flags(
    ranking: Sequence[Span], evidence: Span, min_coverage: float = 0.5
) -> list[bool]:
    """Judges each ranked chunk against the evidence.

    Args:
        ranking: Retrieved chunks, in rank order.
        evidence: Ground-truth span that should be retrieved.
        min_coverage: Minimum fraction of the evidence a chunk must cover.

    Returns:
        One relevance flag per chunk, in the same order as `ranking`.

    Raises:
        ValueError: If `min_coverage` is not in the range (0, 1].
    """
    return [is_relevant(chunk, evidence, min_coverage) for chunk in ranking]
