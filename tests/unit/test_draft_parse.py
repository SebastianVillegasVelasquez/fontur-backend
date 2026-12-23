"""Unit tests for `parse_draft`, the boundary between the draft TOML and the domain.

`parse_draft` receives the raw dict returned by `tomllib` and returns the validated
questions in order. If anything is invalid it raises a single `DraftValidationError`
whose `.issues` contains every problem found, each one naming the question (its id,
or its position when it has none) and the failing field.
"""

import tomllib

import pytest

from app.rag.evaluation.domain.exceptions import DraftValidationError
from app.rag.evaluation.domain.golden_set import parse_draft

DOC = "01_El_curso_y_los_tres_momentos.md"


def question(qid="q001", text="¿Cuántos momentos tiene el curso?", evidence=None):
    if evidence is None:
        evidence = [{"document_id": DOC, "text": "El curso tiene tres momentos."}]
    return {"id": qid, "question": text, "evidence": evidence}


def draft(*questions):
    return {"questions": list(questions)}


def issues_of(data):
    with pytest.raises(DraftValidationError) as info:
        parse_draft(data)
    return [str(issue) for issue in info.value.issues]


# --- Happy path ---------------------------------------------------------------


def test_valid_draft_returns_the_questions():
    result = parse_draft(draft(question()))
    assert len(result) == 1
    assert result[0].id == "q001"
    assert result[0].question == "¿Cuántos momentos tiene el curso?"
    assert len(result[0].evidence) == 1
    assert result[0].evidence[0].document_id == DOC
    assert result[0].evidence[0].text == "El curso tiene tres momentos."


def test_questions_keep_their_order():
    result = parse_draft(draft(question("q002"), question("q001"), question("q003")))
    assert [q.id for q in result] == ["q002", "q001", "q003"]


def test_a_question_can_have_several_evidences():
    evidence = [
        {"document_id": DOC, "text": "uno"},
        {"document_id": "02_otro.md", "text": "dos"},
    ]
    result = parse_draft(draft(question(evidence=evidence)))
    assert [e.text for e in result[0].evidence] == ["uno", "dos"]


def test_inner_whitespace_and_newlines_of_the_evidence_are_preserved():
    text = "primera línea\n  segunda línea con  doble espacio"
    evidence = [{"document_id": DOC, "text": text}]
    result = parse_draft(draft(question(evidence=evidence)))
    assert result[0].evidence[0].text == text


# --- Overall draft shape ------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [{}, {"questions": "q001"}, {"questions": {"id": "q001"}}]
)
def test_questions_must_be_a_list(bad):
    with pytest.raises(DraftValidationError):
        parse_draft(bad)


def test_a_question_that_is_not_a_table_is_rejected():
    with pytest.raises(DraftValidationError):
        parse_draft(draft("q001"))


# --- Question fields ----------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", 5, None])
def test_invalid_id_is_rejected(bad):
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(qid=bad)))


def test_missing_id_is_rejected():
    q = question()
    del q["id"]
    with pytest.raises(DraftValidationError):
        parse_draft(draft(q))


@pytest.mark.parametrize("bad", ["", "   ", "\n", 5, None])
def test_invalid_question_text_is_rejected(bad):
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(text=bad)))


def test_evidence_must_be_a_list():
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(evidence="El curso tiene tres momentos.")))


# --- Evidence fields ----------------------------------------------------------


@pytest.mark.parametrize(
    "document_id", ["guia.docx", "manual.PDF", "modulo 1/unidad/tema.md"]
)
def test_any_ingested_format_and_subfolder_is_a_valid_document_id(document_id):
    evidence = [{"document_id": document_id, "text": "algo"}]
    result = parse_draft(draft(question(evidence=evidence)))
    assert result[0].evidence[0].document_id == document_id


@pytest.mark.parametrize("bad", ["", "   ", "notas.txt", "sin_extension", 5, None])
def test_invalid_document_id_is_rejected(bad):
    evidence = [{"document_id": bad, "text": "algo"}]
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(evidence=evidence)))


@pytest.mark.parametrize("bad", ["", "   ", "\n", 5, None])
def test_blank_or_non_string_evidence_text_is_rejected(bad):
    evidence = [{"document_id": DOC, "text": bad}]
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(evidence=evidence)))


def test_missing_evidence_text_is_rejected():
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(evidence=[{"document_id": DOC}])))


@pytest.mark.parametrize(
    "text",
    ["El curso.\n", "El curso. ", " El curso.", "\nEl curso.", "El curso.\n\n"],
)
def test_evidence_with_whitespace_at_the_edges_is_rejected(text):
    # `locate_evidence` matches exactly, so such text would never be found in the
    # document. Reject it early with a message that names the real cause.
    evidence = [{"document_id": DOC, "text": text}]
    with pytest.raises(DraftValidationError):
        parse_draft(draft(question(evidence=evidence)))


def test_the_message_for_edge_whitespace_names_the_field():
    evidence = [{"document_id": DOC, "text": "El curso.\n"}]
    found = issues_of(draft(question("q007", evidence=evidence)))
    assert len(found) == 1
    assert "q007" in found[0]
    assert "text" in found[0]


# --- Collection rules (a single model cannot see them) ------------------------


def test_duplicate_ids_are_rejected():
    found = issues_of(draft(question("q001"), question("q001")))
    assert len(found) == 1
    assert "q001" in found[0]


def test_three_questions_with_the_same_id_report_two_duplicates():
    found = issues_of(draft(question("q001"), question("q001"), question("q001")))
    assert len(found) == 2


# --- Collecting every issue ---------------------------------------------------


def test_one_issue_per_bad_question():
    found = issues_of(
        draft(question("q001", text=""), question("q002"), question("q003", text=" "))
    )
    assert len(found) == 2


def test_a_good_question_does_not_hide_a_bad_one():
    found = issues_of(draft(question("q001"), question("q002", text="")))
    assert len(found) == 1
    assert "q002" in found[0]


def test_issues_point_at_the_question_that_has_the_problem():
    found = issues_of(
        draft(question("q001"), question("q002", text=""), question("q003"))
    )
    assert "q002" in found[0]
    assert "q001" not in found[0]


def test_a_question_without_id_is_located_by_its_position():
    q = question()
    del q["id"]
    found = issues_of(draft(question("q001"), q))
    assert len(found) == 1
    assert "2" in found[0]


def test_several_problems_in_one_question_are_all_reported():
    bad = question(
        "q001", text="", evidence=[{"document_id": "notas.txt", "text": "x\n"}]
    )
    # Blank question, invalid document id and edge whitespace in the evidence.
    assert len(issues_of(draft(bad))) >= 3


def test_problems_in_several_evidences_of_one_question_are_all_reported():
    evidence = [
        {"document_id": DOC, "text": ""},
        {"document_id": DOC, "text": "bien"},
        {"document_id": "x.txt", "text": "bien"},
    ]
    assert len(issues_of(draft(question(evidence=evidence)))) == 2


def test_the_error_message_lists_every_issue():
    with pytest.raises(DraftValidationError) as info:
        parse_draft(draft(question("q001", text=""), question("q002", text="")))
    message = str(info.value)
    assert "q001" in message
    assert "q002" in message


# --- End to end with real TOML ------------------------------------------------

GOOD_TOML = """
[[questions]]
id = "q001"
question = "¿Cuántos momentos tiene el curso?"

[[questions.evidence]]
document_id = "01_El_curso_y_los_tres_momentos.md"
text = '''El curso tiene tres momentos.'''
"""

TOML_CLOSING_ON_ITS_OWN_LINE = """
[[questions]]
id = "q001"
question = "¿Cuántos momentos tiene el curso?"

[[questions.evidence]]
document_id = "01_El_curso_y_los_tres_momentos.md"
text = '''El curso tiene tres momentos.
'''
"""


def test_toml_that_closes_next_to_the_text_is_accepted():
    result = parse_draft(tomllib.loads(GOOD_TOML))
    assert result[0].evidence[0].text == "El curso tiene tres momentos."


def test_toml_that_closes_on_its_own_line_is_rejected():
    found = issues_of(tomllib.loads(TOML_CLOSING_ON_ITS_OWN_LINE))
    assert len(found) == 1
    assert "q001" in found[0]
