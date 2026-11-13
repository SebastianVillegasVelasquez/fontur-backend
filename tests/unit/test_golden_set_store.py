import json

import pytest

from app.rag.evaluation.adapters.jsonl_golden_set_store import JsonlGoldenSetStore

FILE_NAME = "golden_set.jsonl"


@pytest.fixture
def path(tmp_path):
    return tmp_path / FILE_NAME


def read_bytes(path):
    return path.read_bytes()


def test_each_line_is_followed_by_a_newline(path):
    JsonlGoldenSetStore(path).save(['{"a": 1}', '{"b": 2}'])
    assert read_bytes(path) == b'{"a": 1}\n{"b": 2}\n'


def test_the_file_is_utf_8_and_accents_are_not_escaped(path):
    JsonlGoldenSetStore(path).save(['{"q": "¿Qué es pctur?"}'])
    assert "¿Qué es pctur?" in read_bytes(path).decode("utf-8")


def test_the_line_separator_is_always_lf_never_crlf(path):
    JsonlGoldenSetStore(path).save(["uno", "dos"])
    assert b"\r" not in read_bytes(path)


def test_the_written_lines_can_be_read_back_as_jsonl(path):
    lines = [json.dumps({"id": "q001"}), json.dumps({"id": "q002"})]
    JsonlGoldenSetStore(path).save(lines)
    with open(path, encoding="utf-8", newline="") as handle:
        assert [json.loads(line)["id"] for line in handle] == ["q001", "q002"]


def test_it_accepts_any_sequence_not_only_lists(path):
    JsonlGoldenSetStore(path).save(("uno", "dos"))
    assert read_bytes(path) == b"uno\ndos\n"


def test_it_accepts_the_path_as_text_or_as_a_path_object(tmp_path):
    target = tmp_path / FILE_NAME
    JsonlGoldenSetStore(str(target)).save(["uno"])
    assert read_bytes(target) == b"uno\n"


def test_save_returns_nothing(path):
    assert JsonlGoldenSetStore(path).save(["uno"]) is None


def test_the_file_is_created_if_it_does_not_exist(path):
    assert not path.exists()
    JsonlGoldenSetStore(path).save(["uno"])
    assert path.exists()


def test_saving_twice_replaces_the_content_instead_of_appending(path):
    store = JsonlGoldenSetStore(path)
    store.save(["primero", "segundo"])
    store.save(["tercero"])
    assert read_bytes(path) == b"tercero\n"


def test_a_failure_leaves_the_previous_content_intact(path):
    store = JsonlGoldenSetStore(path)
    store.save(["viejo"])
    with pytest.raises(TypeError):
        store.save(["bueno", object()])
    assert read_bytes(path) == b"viejo\n"


def test_a_failure_does_not_create_the_file_when_there_was_none(path):
    with pytest.raises(TypeError):
        JsonlGoldenSetStore(path).save(["bueno", object()])
    assert not path.exists()


def test_a_failure_leaves_no_temporary_files_behind(path):
    store = JsonlGoldenSetStore(path)
    store.save(["viejo"])
    with pytest.raises(TypeError):
        store.save(["bueno", object()])
    assert [p.name for p in path.parent.iterdir()] == [FILE_NAME]


def test_a_successful_save_leaves_no_temporary_files_behind(path):
    JsonlGoldenSetStore(path).save(["uno"])
    assert [p.name for p in path.parent.iterdir()] == [FILE_NAME]
