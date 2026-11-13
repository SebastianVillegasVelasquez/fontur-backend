import tomllib

import pytest

from app.rag.evaluation.adapters.toml_draft_source import TOMLDraftSource
from app.rag.evaluation.domain.exceptions import DraftLoadError


def test_load_returns_parsed_dict(tmp_path):
    file = tmp_path / "draft.toml"
    file.write_text('[[questions]]\ntext = "What is X?"\n', encoding="utf-8")

    result = TOMLDraftSource(str(file)).load()

    assert result == {"questions": [{"text": "What is X?"}]}


def test_load_missing_file_raises_draft_load_error(tmp_path):
    path = tmp_path / "missing.toml"

    with pytest.raises(DraftLoadError) as exc_info:
        TOMLDraftSource(str(path)).load()

    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert str(path) in str(exc_info.value)


def test_load_directory_raises_draft_load_error(tmp_path):
    with pytest.raises(DraftLoadError) as exc_info:
        TOMLDraftSource(str(tmp_path)).load()

    assert isinstance(exc_info.value.__cause__, OSError)


def test_load_malformed_toml_raises_draft_load_error(tmp_path):
    file = tmp_path / "bad.toml"
    file.write_text("this is = = not toml", encoding="utf-8")

    with pytest.raises(DraftLoadError) as exc_info:
        TOMLDraftSource(str(file)).load()

    assert isinstance(exc_info.value.__cause__, tomllib.TOMLDecodeError)
    assert str(file) in str(exc_info.value)


def test_load_non_utf8_file_raises_draft_load_error(tmp_path):
    file = tmp_path / "latin.toml"
    file.write_bytes(b'text = "\xff\xfe"\n')

    with pytest.raises(DraftLoadError) as exc_info:
        TOMLDraftSource(str(file)).load()

    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)
