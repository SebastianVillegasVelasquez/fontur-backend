from dataclasses import FrozenInstanceError

import pytest

from app.rag.evaluation.domain.relevance_judge import (
    is_relevant,
    overlap_chars,
    relevance_flags,
)
from app.rag.evaluation.domain.retrieval_metrics import hit_at_k, reciprocal_rank
from app.rag.evaluation.models import Span

DOC = "01_El_curso_y_los_tres_momentos.md"
OTHER_DOC = "02_otro_documento.md"


def test_span_length() -> None:
    assert Span(DOC, 716, 760).length == 44


def test_spans_with_same_values_are_equal_and_hashable() -> None:
    assert Span(DOC, 0, 10) == Span(DOC, 0, 10)
    assert len({Span(DOC, 0, 10), Span(DOC, 0, 10)}) == 1


def test_span_is_immutable() -> None:
    span = Span(DOC, 0, 10)
    with pytest.raises(FrozenInstanceError):
        span.start_index = 5  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(("start", "end"), [(5, 5), (10, 5), (-1, 5)])
def test_span_rejects_invalid_ranges(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="Invalid span range"):
        Span(DOC, start, end)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 10), (5, 15), 5),
        ((0, 10), (2, 8), 6),
        ((2, 8), (0, 10), 6),
        ((5, 15), (5, 15), 10),
        ((0, 10), (10, 20), 0),
        ((0, 10), (20, 30), 0),
    ],
)
def test_overlap_chars(a: tuple[int, int], b: tuple[int, int], expected: int) -> None:
    assert overlap_chars(Span(DOC, *a), Span(DOC, *b)) == expected


def test_overlap_is_zero_across_different_documents() -> None:
    assert overlap_chars(Span(DOC, 0, 10), Span(OTHER_DOC, 0, 10)) == 0


def test_chunk_that_contains_the_whole_evidence_is_relevant() -> None:
    evidence = Span(DOC, 716, 760)
    assert is_relevant(Span(DOC, 716, 948), evidence)
    assert is_relevant(Span(DOC, 700, 800), evidence)


def test_chunk_that_does_not_touch_the_evidence_is_not_relevant() -> None:
    evidence = Span(DOC, 716, 760)
    assert not is_relevant(Span(DOC, 496, 714), evidence)
    assert not is_relevant(Span(DOC, 1019, 1212), evidence)


def test_chunk_touching_only_the_boundary_is_not_relevant() -> None:
    assert not is_relevant(Span(DOC, 0, 100), Span(DOC, 100, 140))


def test_default_threshold_is_half_of_the_evidence_inclusive() -> None:
    evidence = Span(DOC, 100, 140)
    assert not is_relevant(Span(DOC, 121, 200), evidence)


def test_evidence_split_in_halves_makes_both_chunks_relevant() -> None:
    evidence = Span(DOC, 100, 200)
    assert is_relevant(Span(DOC, 50, 150), evidence)
    assert is_relevant(Span(DOC, 150, 300), evidence)


def test_evidence_split_unevenly_only_the_bigger_part_counts() -> None:
    evidence = Span(DOC, 100, 200)
    assert not is_relevant(Span(DOC, 50, 140), evidence)
    assert is_relevant(Span(DOC, 140, 300), evidence)


def test_chunk_from_another_document_is_never_relevant() -> None:
    evidence = Span(DOC, 716, 760)
    assert not is_relevant(Span(OTHER_DOC, 716, 948), evidence)


def test_custom_threshold() -> None:
    evidence = Span(DOC, 100, 140)
    chunk = Span(DOC, 130, 200)
    assert not is_relevant(chunk, evidence)
    assert is_relevant(chunk, evidence, min_coverage=0.2)


def test_threshold_of_one_requires_full_coverage() -> None:
    evidence = Span(DOC, 100, 140)
    assert is_relevant(Span(DOC, 90, 150), evidence, min_coverage=1.0)
    assert not is_relevant(Span(DOC, 101, 150), evidence, min_coverage=1.0)


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_threshold_must_be_in_zero_exclusive_one_inclusive(bad: float) -> None:
    with pytest.raises(ValueError, match="min_coverage"):
        is_relevant(Span(DOC, 0, 10), Span(DOC, 0, 10), min_coverage=bad)


def worked_example() -> tuple[list[Span], Span]:
    """Builds the three chunks returned by the retriever, in rank order.

    Returns:
        The ranking and the evidence span. Only the second chunk covers
        the evidence.
    """
    evidence = Span(DOC, 716, 760)
    ranking = [
        Span(DOC, 1019, 1212),
        Span(DOC, 716, 948),
        Span(DOC, 496, 714),
    ]
    return ranking, evidence


def test_flags_for_the_worked_example() -> None:
    ranking, evidence = worked_example()
    assert relevance_flags(ranking, evidence) == [False, True, False]


def test_flags_preserve_ranking_order() -> None:
    ranking, evidence = worked_example()
    assert relevance_flags(ranking[::-1], evidence) == [False, True, False]
    reordered = [ranking[1], ranking[0], ranking[2]]
    assert relevance_flags(reordered, evidence) == [True, False, False]


def test_flags_for_empty_ranking() -> None:
    _, evidence = worked_example()
    assert relevance_flags([], evidence) == []


def test_flags_are_builtin_bools() -> None:
    ranking, evidence = worked_example()
    assert all(type(flag) is bool for flag in relevance_flags(ranking, evidence))


def test_flags_forward_the_threshold() -> None:
    evidence = Span(DOC, 100, 200)
    ranking = [Span(DOC, 50, 150)]
    assert relevance_flags(ranking, evidence) == [True]
    assert relevance_flags(ranking, evidence, min_coverage=1.0) == [False]


def test_spans_at_different_positions_are_not_equal() -> None:
    assert Span(DOC, 0, 10) != Span(DOC, 100, 110)


def test_spans_in_different_documents_are_not_equal() -> None:
    assert Span(DOC, 0, 10) != Span(OTHER_DOC, 0, 10)


def test_different_spans_do_not_collapse_in_a_set() -> None:
    assert len({Span(DOC, 0, 10), Span(DOC, 100, 110)}) == 2


def test_equal_spans_have_equal_hashes() -> None:
    assert hash(Span(DOC, 0, 10)) == hash(Span(DOC, 0, 10))


def test_comparing_a_span_with_other_types_is_just_false() -> None:
    other: list[object] = [None, "texto", (0, 10)]
    span = Span(DOC, 0, 10)
    assert all(span != item for item in other)
    assert span not in other


@pytest.mark.parametrize("small", [0.01, 0.05, 0.09])
def test_small_positive_threshold_is_valid(small: float) -> None:
    evidence = Span(DOC, 0, 100)
    chunk = Span(DOC, 0, 10)
    assert is_relevant(chunk, evidence, min_coverage=small)


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_invalid_threshold_raises_even_when_documents_differ(bad: float) -> None:
    with pytest.raises(ValueError, match="min_coverage"):
        is_relevant(Span(DOC, 0, 10), Span(OTHER_DOC, 0, 10), min_coverage=bad)


def test_invalid_threshold_raises_even_when_ranges_do_not_touch() -> None:
    with pytest.raises(ValueError, match="min_coverage"):
        is_relevant(Span(DOC, 0, 10), Span(DOC, 500, 600), min_coverage=5)


@pytest.mark.parametrize(
    ("evidence_length", "shared", "coverage"),
    [(25, 7, 0.28), (25, 14, 0.56), (50, 7, 0.14), (50, 28, 0.56)],
)
def test_exact_fraction_counts_as_enough(
    evidence_length: int, shared: int, coverage: float
) -> None:
    evidence = Span(DOC, 0, evidence_length)
    chunk = Span(DOC, 0, shared)
    assert is_relevant(chunk, evidence, min_coverage=coverage)


def test_flags_accept_a_tuple_ranking() -> None:
    evidence = Span(DOC, 716, 760)
    ranking = (Span(DOC, 716, 948), Span(DOC, 1019, 1212))
    assert relevance_flags(ranking, evidence) == [True, False]


def test_judge_feeds_the_metrics() -> None:
    ranking, evidence = worked_example()
    flags = relevance_flags(ranking, evidence)
    assert hit_at_k(flags, k=1) == 0.0
    assert hit_at_k(flags, k=3) == 1.0
    assert reciprocal_rank(flags) == pytest.approx(1 / 2)
