import json

from app.rag.evaluation.domain.golden_set import (
    build_golden_entry,
    entry_to_jsonl_line,
    parse_draft,
)

A = "01_FAQ.md"
B = "02_otro.md"
DOCS = {
    A: "¿Qué es pctur? Es la plataforma de turismo.\nSegunda línea del documento.",
    B: 'Dijo "hola" y escribió C:\\ruta\\archivo. Fin.',
}


def entry(*evidence, qid="q001", question="¿Qué es pctur?"):
    data = {
        "questions": [
            {
                "id": qid,
                "question": question,
                "evidence": [{"document_id": d, "text": t} for d, t in evidence],
            }
        ]
    }
    return build_golden_entry(parse_draft(data)[0], DOCS)


def line_of(*evidence, **kw):
    return entry_to_jsonl_line(entry(*evidence, **kw))


def test_the_line_is_a_string_without_line_breaks():
    line = line_of((A, "Es la plataforma de turismo."))
    assert isinstance(line, str)
    assert "\n" not in line
    assert "\r" not in line


def test_the_line_has_no_trailing_newline_because_the_writer_adds_it():
    assert not line_of((A, "Es la plataforma de turismo.")).endswith("\n")


def test_the_line_is_valid_json_with_an_object():
    assert isinstance(json.loads(line_of((A, "Es la plataforma de turismo."))), dict)


def test_an_evidence_that_contains_a_newline_still_fits_on_one_line():
    line = line_of((A, "turismo.\nSegunda línea"))
    assert "\n" not in line
    assert json.loads(line)["evidence"][0]["text"] == "turismo.\nSegunda línea"


def test_two_entries_joined_by_newline_are_two_lines():
    first = line_of((A, "Es la plataforma de turismo."), qid="q001")
    second = line_of((A, "turismo.\nSegunda línea"), qid="q002")
    lines = "\n".join([first, second]).split("\n")
    assert [json.loads(x)["id"] for x in lines] == ["q001", "q002"]


def test_top_level_keys_and_their_order():
    record = json.loads(line_of((A, "Es la plataforma de turismo.")))
    assert list(record) == ["schema_version", "id", "question", "evidence"]


def test_schema_version_is_the_integer_one():
    version = json.loads(line_of((A, "Es la plataforma de turismo.")))["schema_version"]
    assert version == 1
    assert type(version) is int


def test_the_values_of_the_record():
    record = json.loads(line_of((A, "Es la plataforma de turismo."), qid="q009"))
    assert record["id"] == "q009"
    assert record["question"] == "¿Qué es pctur?"


def test_evidence_keys_and_their_order():
    evidence = json.loads(line_of((A, "Es la plataforma de turismo.")))["evidence"]
    assert list(evidence[0]) == ["document_id", "start_index", "end_index", "text"]


def test_the_range_is_stored_as_integers():
    ev = json.loads(line_of((A, "Es la plataforma de turismo.")))["evidence"][0]
    assert type(ev["start_index"]) is int
    assert type(ev["end_index"]) is int


def test_the_stored_range_still_points_at_the_stored_text():
    record = json.loads(line_of((A, "Es la plataforma de turismo."), (B, "Fin.")))
    for ev in record["evidence"]:
        assert (
            DOCS[ev["document_id"]][ev["start_index"] : ev["end_index"]] == ev["text"]
        )


def test_several_evidences_keep_their_order():
    record = json.loads(line_of((B, "Fin."), (A, "Es la plataforma de turismo.")))
    assert [e["document_id"] for e in record["evidence"]] == [B, A]


def test_non_ascii_characters_are_written_literally_not_escaped():
    line = line_of((A, "Es la plataforma de turismo."))
    assert "¿Qué" in line
    assert "\\u" not in line


def test_quotes_and_backslashes_survive_the_round_trip():
    text = 'Dijo "hola" y escribió C:\\ruta\\archivo.'
    record = json.loads(line_of((B, text)))
    assert record["evidence"][0]["text"] == text


def test_the_same_entry_always_gives_the_same_line():
    e = entry((A, "Es la plataforma de turismo."), (B, "Fin."))
    assert entry_to_jsonl_line(e) == entry_to_jsonl_line(e)
