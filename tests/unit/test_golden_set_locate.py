import pytest

from app.rag.evaluation.domain.exceptions import (
    AmbiguousEvidenceError,
    EmptyEvidenceError,
    EvidenceNotFoundError,
    GoldenSetEvidenceException,
)
from app.rag.evaluation.domain.golden_set import locate_evidence
from app.rag.evaluation.models import Span

DOC = "01_El_curso_y_los_tres_momentos.md"
TEXT = "El curso tiene tres momentos. Cada momento vale un crédito. Fin."
#       0                          29 30                        59 60  64


def test_phrase_at_the_start_of_the_document():
    assert locate_evidence(DOC, TEXT, "El curso tiene tres momentos.") == Span(
        DOC, 0, 29
    )


def test_phrase_in_the_middle_of_the_document():
    assert locate_evidence(DOC, TEXT, "Cada momento vale un crédito.") == Span(
        DOC, 30, 59
    )


def test_phrase_after_accented_characters_uses_characters_not_bytes():
    # "é" is 2 bytes but 1 character: offsets are in characters, not bytes.
    assert locate_evidence(DOC, TEXT, "Fin.") == Span(DOC, 60, 64)


def test_phrase_can_be_the_whole_document():
    assert locate_evidence(DOC, TEXT, TEXT) == Span(DOC, 0, len(TEXT))


def test_span_carries_the_given_document_id():
    assert locate_evidence("otro.md", TEXT, "Fin.").document_id == "otro.md"


def test_surrounding_whitespace_is_part_of_the_evidence():
    # " dos" (with the leading space) spans [3, 7): evidence is never stripped.
    assert locate_evidence(DOC, "uno dos tres", " dos") == Span(DOC, 3, 7)


def test_match_is_case_sensitive():
    with pytest.raises(EvidenceNotFoundError):
        locate_evidence(DOC, TEXT, "CADA MOMENTO VALE UN CRÉDITO.")


def test_match_distinguishes_accents():
    with pytest.raises(EvidenceNotFoundError):
        locate_evidence(DOC, TEXT, "Cada momento vale un credito.")


@pytest.mark.parametrize("empty", ["", " ", "\n", " \t\n "])
def test_empty_or_whitespace_only_evidence_is_rejected(empty):
    with pytest.raises(EmptyEvidenceError):
        locate_evidence(DOC, TEXT, empty)


def test_phrase_not_in_the_document():
    with pytest.raises(EvidenceNotFoundError, match=DOC):
        locate_evidence(DOC, TEXT, "Esta frase no existe.")


def test_phrase_that_appears_twice_is_ambiguous():
    text = "Cada curso tiene un crédito. Otro curso tiene un crédito."
    with pytest.raises(AmbiguousEvidenceError, match=DOC):
        locate_evidence(DOC, text, "tiene un crédito")


def test_overlapping_occurrences_are_also_ambiguous():
    # "aa" occurs at 0 and 1; counting non-overlapping matches would miss it.
    with pytest.raises(AmbiguousEvidenceError):
        locate_evidence(DOC, "aaa", "aa")


def test_empty_document_means_not_found():
    with pytest.raises(EvidenceNotFoundError):
        locate_evidence(DOC, "", "algo")


@pytest.mark.parametrize(
    "error",
    [EmptyEvidenceError, EvidenceNotFoundError, AmbiguousEvidenceError],
)
def test_all_evidence_errors_share_one_base_class(error):
    assert issubclass(error, GoldenSetEvidenceException)
