import json

import pytest

from app.rag.evaluation.domain.exceptions import (
    DocumentNotFoundError,
    DraftLoadError,
    DraftValidationError,
    GoldenSetBuildError,
)
from app.rag.evaluation.domain.golden_set import parse_draft
from app.rag.evaluation.use_cases.golden_set_generator import GenerateGoldenSetUseCase

A = "01_FAQ.md"
B = "02_otro.md"
DOCS = {
    A: "¿Qué es pctur? Es la plataforma de turismo. Se usa en los cursos.",
    B: "Otro documento. Con una frase única aquí.",
}


class FakeDraftSource:
    """Returns a preloaded draft, or raises `error` to simulate a load failure."""

    def __init__(self, data=None, error=None, log=None):
        self.data = data
        self.error = error
        self.log = log if log is not None else []

    def load(self):
        self.log.append("load")
        if self.error:
            raise self.error
        return self.data


class FakeCorpus:
    """Dict-backed corpus. `failing` maps a document id to an exception to raise."""

    def __init__(self, documents, failing=None, log=None):
        self.documents = documents
        self.failing = failing or {}
        self.log = log if log is not None else []
        self.reads = []

    def read(self, document_id):
        self.reads.append(document_id)
        self.log.append(f"read:{document_id}")
        if document_id in self.failing:
            raise self.failing[document_id]
        if document_id not in self.documents:
            raise DocumentNotFoundError(document_id)
        return self.documents[document_id]


class InMemoryStore:
    """Records the lines received by each `save` call."""

    def __init__(self, log=None):
        self.log = log if log is not None else []
        self.calls = []

    def save(self, lines):
        self.log.append("save")
        self.calls.append(list(lines))


def q(qid, *evidence, question="¿Qué es pctur?"):
    """Builds a raw draft question from (document_id, text) evidence pairs."""
    return {
        "id": qid,
        "question": question,
        "evidence": [{"document_id": d, "text": t} for d, t in evidence],
    }


def build(questions=None, documents=None, failing=None, source_error=None):
    if documents is None:
        documents = DOCS
    log = []
    source = FakeDraftSource({"questions": questions}, source_error, log)
    corpus = FakeCorpus(documents, failing, log)
    store = InMemoryStore(log)
    use_case = GenerateGoldenSetUseCase(corpus=corpus, store=store, draft_source=source)
    return use_case, source, corpus, store, log


def run(questions, **kw):
    use_case, source, corpus, store, log = build(questions, **kw)
    return use_case.execute(), source, corpus, store, log


def failing_run(questions, error=GoldenSetBuildError, **kw):
    """Runs the use case expecting `error`; returns the raised exception."""
    use_case, source, corpus, store, log = build(questions, **kw)
    with pytest.raises(error) as info:
        use_case.execute()
    return info.value, source, corpus, store, log


def test_it_saves_one_line_per_question_and_returns_the_count():
    count, _, _, store, _ = run(
        [
            q("q001", (A, "Es la plataforma de turismo.")),
            q("q002", (B, "Con una frase única aquí.")),
        ]
    )
    assert count == 2
    assert len(store.calls) == 1
    assert [json.loads(line)["id"] for line in store.calls[0]] == ["q001", "q002"]


def test_the_store_is_called_exactly_once_with_all_the_lines():
    _, _, _, store, _ = run(
        [q("q001", (A, "Es la plataforma")), q("q002", (A, "Se usa en los cursos."))]
    )
    assert len(store.calls) == 1
    assert len(store.calls[0]) == 2


def test_the_saved_lines_have_no_trailing_newline():
    _, _, _, store, _ = run([q("q001", (A, "Es la plataforma de turismo."))])
    assert not store.calls[0][0].endswith("\n")


def test_the_saved_ranges_point_back_to_the_evidence():
    _, _, _, store, _ = run(
        [
            q(
                "q001",
                (A, "Es la plataforma de turismo."),
                (B, "Con una frase única aquí."),
            )
        ]
    )
    for ev in json.loads(store.calls[0][0])["evidence"]:
        assert (
            DOCS[ev["document_id"]][ev["start_index"] : ev["end_index"]] == ev["text"]
        )


def test_the_draft_is_loaded_exactly_once():
    _, _, _, _, log = run([q("q001", (A, "Es la plataforma de turismo."))])
    assert log.count("load") == 1


def test_each_cited_document_is_read_only_once():
    _, _, corpus, _, _ = run(
        [
            q(
                "q001",
                (A, "Es la plataforma de turismo."),
                (A, "Se usa en los cursos."),
            ),
            q("q002", (A, "¿Qué es pctur?")),
        ]
    )
    assert corpus.reads == [A]


def test_documents_that_nobody_cites_are_never_read():
    _, _, corpus, _, _ = run([q("q001", (A, "Es la plataforma de turismo."))])
    assert B not in corpus.reads


def test_the_ports_are_used_in_order_load_then_read_then_save():
    _, _, _, _, log = run([q("q001", (A, "Es la plataforma de turismo."))])
    assert log == ["load", f"read:{A}", "save"]


def test_a_failing_draft_source_raises_before_touching_corpus_or_store():
    _, _, corpus, store, log = failing_run(
        None, error=DraftLoadError, source_error=DraftLoadError("no existe")
    )
    assert log == ["load"]
    assert corpus.reads == []
    assert store.calls == []


def test_an_invalid_draft_raises_before_touching_corpus_or_store():
    # Evidence text that fails draft validation (trailing newline).
    _, _, corpus, store, _ = failing_run(
        [q("q001", (A, "x\n"))], error=DraftValidationError
    )
    assert corpus.reads == []
    assert store.calls == []


def test_an_evidence_that_is_not_found_raises_and_saves_nothing():
    error, _, _, store, _ = failing_run([q("q001", (A, "Esta frase no existe."))])
    assert [i.error_type for i in error.issues] == ["EvidenceNotFoundError"]
    assert store.calls == []


def test_a_good_question_is_not_saved_when_another_one_fails():
    _, _, _, store, _ = failing_run(
        [
            q("q001", (A, "Es la plataforma de turismo.")),
            q("q002", (A, "Esta frase no existe.")),
        ]
    )
    assert store.calls == []


def test_a_missing_document_is_reported_as_an_evidence_problem():
    error, _, _, store, _ = failing_run(
        [q("q001", (B, "Con una frase única aquí."))], documents={A: DOCS[A]}
    )
    assert [i.error_type for i in error.issues] == ["EvidenceDocumentNotFoundError"]
    assert store.calls == []


def test_problems_of_several_questions_come_in_one_error():
    error, _, _, _, _ = failing_run(
        [
            q("q001", (A, "no existe uno")),
            q("q002", (A, "Es la plataforma de turismo.")),
            q("q003", (A, "no existe dos")),
        ]
    )
    assert len(error.issues) == 2
    assert "q001" in error.issues[0].location
    assert "q003" in error.issues[1].location


def test_a_missing_document_does_not_stop_the_other_questions_from_being_checked():
    error, _, _, _, _ = failing_run(
        [q("q001", (B, "lo que sea")), q("q002", (A, "no existe"))],
        documents={A: DOCS[A]},
    )
    assert sorted(i.error_type for i in error.issues) == [
        "EvidenceDocumentNotFoundError",
        "EvidenceNotFoundError",
    ]


def test_any_other_corpus_error_is_not_swallowed():
    use_case, _, _, store, _ = build(
        [q("q001", (A, "Es la plataforma de turismo."))],
        failing={A: PermissionError("sin permiso")},
    )
    with pytest.raises(PermissionError):
        use_case.execute()
    assert store.calls == []


def drafts(*questions):
    return parse_draft({"questions": list(questions)})


def test_extract_ids_returns_each_cited_document_once_sorted():
    parsed = drafts(
        q("q001", (B, "Con una frase única aquí."), (B, "Se usa en los cursos.")),
        q("q002", (A, "Es la plataforma de turismo."), (B, "¿Qué es pctur?")),
    )
    assert GenerateGoldenSetUseCase._extract_id_from_draft_question(parsed) == [A, B]


def test_extract_ids_of_no_questions_is_empty():
    assert GenerateGoldenSetUseCase._extract_id_from_draft_question([]) == []


def test_get_lines_returns_one_line_per_question_in_order():
    parsed = drafts(
        q("q001", (A, "Es la plataforma de turismo.")),
        q("q002", (B, "Con una frase única aquí.")),
    )
    lines = GenerateGoldenSetUseCase._get_lines(parsed, DOCS)
    assert [json.loads(line)["id"] for line in lines] == ["q001", "q002"]


def test_get_lines_collects_the_issues_of_all_failing_questions():
    parsed = drafts(
        q("q001", (A, "no existe uno")),
        q("q002", (A, "Es la plataforma de turismo.")),
        q("q003", (B, "no existe dos")),
    )
    with pytest.raises(GoldenSetBuildError) as info:
        GenerateGoldenSetUseCase._get_lines(parsed, DOCS)
    assert len(info.value.issues) == 2


def test_get_lines_of_no_questions_is_empty():
    assert GenerateGoldenSetUseCase._get_lines([], DOCS) == []


def make_use_case(documents, failing=None):
    corpus = FakeCorpus(documents, failing)
    use_case = GenerateGoldenSetUseCase(
        corpus=corpus, store=InMemoryStore(), draft_source=FakeDraftSource({})
    )
    return use_case, corpus


def test_validate_ids_returns_the_text_of_each_found_document():
    use_case, _ = make_use_case(DOCS)
    assert use_case._read_documents_by_id({A, B}) == DOCS


def test_validate_ids_skips_documents_the_corpus_does_not_have():
    use_case, _ = make_use_case({A: DOCS[A]})
    assert use_case._read_documents_by_id({A, B}) == {A: DOCS[A]}


def test_validate_ids_reads_every_id_once():
    use_case, corpus = make_use_case(DOCS)
    use_case._read_documents_by_id({A, B})
    assert sorted(corpus.reads) == [A, B]


def test_validate_ids_does_not_swallow_other_errors():
    use_case, _ = make_use_case(DOCS, failing={A: PermissionError("sin permiso")})
    with pytest.raises(PermissionError):
        use_case._read_documents_by_id({A})
