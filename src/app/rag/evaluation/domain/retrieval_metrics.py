from collections.abc import Sequence


def hit_at_k(ranking: Sequence[bool], k: int) -> float:
    """Computes hit@k for a single query.

    Args:
        ranking: Relevance flags in rank order.
        k: Number of top positions to inspect.

    Returns:
        1.0 if any of the first `k` flags is True, otherwise 0.0.

    Raises:
        ValueError: If `k` is less than 1.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    return 1.0 if any(ranking[:k]) else 0.0


def reciprocal_rank(ranking: Sequence[bool]) -> float:
    """Computes the reciprocal rank for a single query.

    Args:
        ranking: Relevance flags in rank order.

    Returns:
        1 / position of the first relevant flag (1-based), or 0.0 if none.
    """
    position = next(
        (position for position, flag in enumerate(ranking, start=1) if flag), None
    )
    return 1 / position if position is not None else 0.0
