"""Unit tests for `build_golden_entry`.

The function turns one draft question into a golden entry. It is pure: it
receives the documents' text and never opens files.

- `documents` maps each document id to its full text; it may include documents
  the question does not cite.
- The entry keeps the draft's evidence order. Each evidence has `document_id`,
  `start_index` and `end_index` (a [start, end) range in characters) and `text`.
- Any problem raises one `GoldenSetBuildError` holding every issue. Each issue
  has `location` (question id and evidence number, from 1), `error_type` (the
  original error class name) and `message` (the original error message).
- A document missing from `documents` raises `EvidenceDocumentNotFoundError`,
  which belongs to the `EvidenceError` family.

Drafts are built with `parse_draft` so the tests do not depend on how
`DraftQuestion` is represented.
"""

import pytest

from app.rag.evaluation.domain.exceptions import (
    DraftException,
    EvidenceDocumentNotFoundError,
    EvidenceError,
    GoldenSetBuildError,
)
from app.rag.evaluation.domain.golden_set import (
    build_golden_entry,
    parse_draft,
)

A = "01_El_curso_y_los_tres_momentos.md"
B = "02_otro_documento.md"
TEXT_A = "El curso tiene tres momentos. Cada momento vale un crédito. Fin."
#         0                          29 30                        59 60  64
TEXT_B = "Otro documento. Con una frase única aquí."
DOCS = {A: TEXT_A, B: TEXT_B}


def make(*evidence, qid="q001", question="¿Cuántos momentos tiene el curso?"):
    """Builds a valid draft from (document, phrase) pairs."""
    data = {
        "questions": [
            {
                "id": qid,
                "question": question,
                "evidence": [{"document_id": d, "text": t} for d, t in evidence],
            }
        ]
    }
    return parse_draft(data)[0]


def make_empy_evidence(qid="q001", question="¿Cuántos momentos tiene el curso?"):
    """Builds a valid draft question that has no evidence."""
    data = {
        "questions": [
            {
                "id": qid,
                "question": question,
                "evidence": [],
            }
        ]
    }
    return parse_draft(data)[0]


def issues_of(draft, documents=DOCS):
    with pytest.raises(GoldenSetBuildError) as info:
        build_golden_entry(draft, documents)
    return info.value.issues


# --- Happy path ----------------------------------------------------------------


def test_one_evidence_is_located():
    entry = build_golden_entry(make((A, "El curso tiene tres momentos.")), DOCS)
    assert entry.id == "q001"
    assert entry.question == "¿Cuántos momentos tiene el curso?"
    assert len(entry.evidence) == 1
    ev = entry.evidence[0]
    assert (ev.document_id, ev.start_index, ev.end_index) == (A, 0, 29)
    assert ev.text == "El curso tiene tres momentos."


def test_offsets_count_characters_not_bytes():
    entry = build_golden_entry(make((A, "Fin.")), DOCS)
    assert (entry.evidence[0].start_index, entry.evidence[0].end_index) == (60, 64)


def test_the_range_always_points_back_to_the_evidence_text():
    # Invariant: slicing the document with the range gives back the evidence text.
    entry = build_golden_entry(
        make((A, "Cada momento vale un crédito."), (B, "Con una frase única aquí.")),
        DOCS,
    )
    for ev in entry.evidence:
        assert DOCS[ev.document_id][ev.start_index : ev.end_index] == ev.text


def test_evidences_in_different_documents_keep_their_order():
    entry = build_golden_entry(make((B, "Otro documento."), (A, "Fin.")), DOCS)
    assert [e.document_id for e in entry.evidence] == [B, A]


def test_two_evidences_in_the_same_document():
    entry = build_golden_entry(
        make((A, "El curso tiene tres momentos."), (A, "Fin.")), DOCS
    )
    assert [(e.start_index, e.end_index) for e in entry.evidence] == [(0, 29), (60, 64)]


def test_documents_that_nobody_cites_are_ignored():
    entry = build_golden_entry(make((A, "Fin.")), {A: TEXT_A, "99_sobra.md": "x"})
    assert len(entry.evidence) == 1


def test_inner_newlines_of_the_evidence_are_matched_exactly():
    docs = {A: "primera línea\nsegunda línea\ntercera"}
    entry = build_golden_entry(make((A, "primera línea\nsegunda línea")), docs)
    assert (entry.evidence[0].start_index, entry.evidence[0].end_index) == (0, 27)


# --- One error type per situation ----------------------------------------------


def test_phrase_not_in_the_document():
    found = issues_of(make((A, "Esta frase no existe.")))
    assert len(found) == 1
    assert found[0].error_type == "EvidenceNotFoundError"


def test_ambiguous_phrase():
    docs = {A: "Cada curso tiene un crédito. Otro curso tiene un crédito."}
    found = issues_of(make((A, "tiene un crédito")), docs)
    assert len(found) == 1
    assert found[0].error_type == "AmbiguousEvidenceError"


def test_missing_document_has_its_own_error():
    found = issues_of(make((A, "Fin.")), {B: TEXT_B})
    assert len(found) == 1
    assert found[0].error_type == "EvidenceDocumentNotFoundError"
    assert A in found[0].message


def test_missing_document_error_belongs_to_the_evidence_family():
    assert issubclass(EvidenceDocumentNotFoundError, EvidenceError)


def test_the_build_error_is_an_exception_with_a_list_of_issues():
    with pytest.raises(GoldenSetBuildError) as info:
        build_golden_entry(make((A, "no existe")), DOCS)
    assert isinstance(info.value, Exception)
    assert len(info.value.issues) == 1


def test_empty_evidence_should_raise_an_exception():
    with pytest.raises(DraftException):
        build_golden_entry(make_empy_evidence(A, "no existe"), DOCS)


# --- Where it happened ---------------------------------------------------------


def test_location_names_the_question_and_the_evidence_number():
    found = issues_of(make((A, "Fin."), (A, "no existe"), qid="q007"))
    assert len(found) == 1
    assert "q007" in found[0].location
    assert "2" in found[0].location


def test_issue_fields_are_plain_strings():
    found = issues_of(make((A, "no existe")))
    assert isinstance(found[0].location, str)
    assert isinstance(found[0].error_type, str)
    assert isinstance(found[0].message, str)


# --- Collecting every issue ----------------------------------------------------


def test_a_good_evidence_does_not_hide_a_bad_one_and_is_not_reported():
    found = issues_of(make((A, "Fin."), (A, "no existe")))
    assert len(found) == 1


def test_two_different_problems_in_one_question_are_both_reported():
    docs = {A: "Cada curso tiene un crédito. Otro curso tiene un crédito."}
    found = issues_of(make((A, "no existe"), (A, "tiene un crédito")), docs)
    assert [i.error_type for i in found] == [
        "EvidenceNotFoundError",
        "AmbiguousEvidenceError",
    ]


def test_three_kinds_of_problem_in_one_question():
    docs = {A: "Cada curso tiene un crédito. Otro curso tiene un crédito."}
    found = issues_of(
        make((A, "no existe"), (A, "tiene un crédito"), (B, "lo que sea")), docs
    )
    assert {i.error_type for i in found} == {
        "EvidenceNotFoundError",
        "AmbiguousEvidenceError",
        "EvidenceDocumentNotFoundError",
    }


def test_the_same_missing_document_is_reported_once_per_evidence():
    found = issues_of(make((A, "Fin."), (A, "Cada momento")), {})
    assert len(found) == 2


def test_issues_follow_the_order_of_the_evidences():
    # With id q001, the digits 2 and 3 can only come from the evidence number.
    found = issues_of(make((A, "no existe uno"), (A, "Fin."), (A, "no existe dos")))
    assert len(found) == 2
    assert "3" not in found[0].location
    assert "3" in found[1].location
