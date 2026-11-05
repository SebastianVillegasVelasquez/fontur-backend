import pytest

from app.rag.evaluation.domain.retrieval_metrics import hit_at_k, reciprocal_rank

RELEVANT_AT_3_AND_5 = [False, False, True, False, True]
NOTHING_RELEVANT = [False, False, False, False, False]
NATIVE_RANKINGS = [
    [True, False, False],
    [False, False, True],
    [False, True, True],
    [False, False, False],
    [],
]


def numpy_flags() -> list:
    """Builds relevance flags the way they appear in practice.

    Returns:
        Numpy booleans from thresholding scores, relevant at position 2.
    """
    np = pytest.importorskip("numpy")
    return list(np.array([0.1, 0.9, 0.3]) > 0.5)


def test_hit_at_k_found_within_k():
    assert hit_at_k(RELEVANT_AT_3_AND_5, k=3) == 1.0


def test_hit_at_k_first_relevant_is_beyond_k():
    assert hit_at_k(RELEVANT_AT_3_AND_5, k=2) == 0.0


def test_hit_at_k_nothing_relevant():
    assert hit_at_k(NOTHING_RELEVANT, k=5) == 0.0


def test_hit_at_k_k_larger_than_list_is_allowed():
    assert hit_at_k([False, True], k=10) == 1.0


def test_hit_at_k_empty_ranking():
    assert hit_at_k([], k=5) == 0.0


@pytest.mark.parametrize("bad_k", [0, -1])
def test_hit_at_k_rejects_non_positive_k(bad_k):
    with pytest.raises(ValueError, match="k must be >= 1"):
        hit_at_k(RELEVANT_AT_3_AND_5, k=bad_k)


def test_reciprocal_rank_first_position():
    assert reciprocal_rank([True, False, False]) == 1.0


def test_reciprocal_rank_uses_only_the_first_relevant():
    # Relevant at 3 and 5, but only the first counts: 1/3.
    assert reciprocal_rank(RELEVANT_AT_3_AND_5) == pytest.approx(1 / 3)


def test_reciprocal_rank_nothing_relevant_is_zero():
    assert reciprocal_rank(NOTHING_RELEVANT) == 0.0


def test_reciprocal_rank_empty_ranking():
    assert reciprocal_rank([]) == 0.0


@pytest.mark.parametrize("ranking", NATIVE_RANKINGS)
def test_metrics_return_float(ranking):
    assert isinstance(hit_at_k(ranking, k=3), float)
    assert isinstance(reciprocal_rank(ranking), float)


def test_reciprocal_rank_accepts_numpy_bools():
    assert reciprocal_rank(numpy_flags()) == pytest.approx(1 / 2)


def test_hit_at_k_accepts_numpy_bools():
    assert hit_at_k(numpy_flags(), k=3) == 1.0


@pytest.mark.parametrize("ranking", NATIVE_RANKINGS)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_a_hit_within_k_implies_reciprocal_rank_at_least_one_over_k(ranking, k):
    # A relevant item inside the top-k sits at a position <= k, so the
    # reciprocal rank must be >= 1/k and never 0.
    if hit_at_k(ranking, k) == 1.0:
        assert reciprocal_rank(ranking) >= 1 / k


def test_invariant_also_holds_for_numpy_flags():
    flags = numpy_flags()
    if hit_at_k(flags, k=3) == 1.0:
        assert reciprocal_rank(flags) >= 1 / 3
