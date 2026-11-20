import os
from pathlib import Path

import pytest

from app.core.exceptions import DirectoryNotExists
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)


class _FakeReader(StreamingReadFilesUseCase):
    """Reads '.txt' files; raises when the file contains 'boom'."""

    extension = ".txt"
    source_type = "text"

    def _extract_text(self, file_path: Path) -> str | None:
        text = file_path.read_text(encoding="utf-8")
        if text == "boom":
            raise RuntimeError("boom")
        if text == "none":
            return None
        return text


def _ids(reader: StreamingReadFilesUseCase) -> list[str]:
    return [doc.metadata["document_id"] for doc in reader.execute()]


# --- base class: happy path ---


def test_yields_document_with_metadata(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    (doc,) = _FakeReader(tmp_path).execute()

    assert doc.content == "hello"
    assert doc.file_path == str(tmp_path / "a.txt")
    assert doc.metadata == {
        "file_name": "a.txt",
        "source_type": "text",
        "document_id": "a.txt",
    }


def test_discovers_files_recursively_with_posix_relative_ids(tmp_path: Path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "deep.txt").write_text("x", encoding="utf-8")
    (tmp_path / "top.txt").write_text("y", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == ["top.txt", "a/b/deep.txt"]


def test_accepts_base_dir_as_string(tmp_path: Path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")

    assert _ids(_FakeReader(str(tmp_path))) == ["a.txt"]


def test_output_order_is_deterministic(tmp_path: Path):
    for name in ("c.txt", "a.txt", "b.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == ["a.txt", "b.txt", "c.txt"]


def test_execute_is_lazy(tmp_path: Path):
    (tmp_path / "a.txt").write_text("boom", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ok", encoding="utf-8")

    stream = _FakeReader(tmp_path).execute()

    assert next(stream).metadata["document_id"] == "b.txt"


# --- base class: bad cases ---


def test_missing_directory_raises(tmp_path: Path):
    with pytest.raises(DirectoryNotExists):
        _FakeReader(tmp_path / "missing")


def test_path_pointing_to_a_file_raises(tmp_path: Path):
    file_path = tmp_path / "a.txt"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(DirectoryNotExists):
        _FakeReader(file_path)


def test_failing_file_is_skipped_and_others_continue(tmp_path: Path):
    (tmp_path / "a.txt").write_text("boom", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ok", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == ["b.txt"]


def test_file_with_no_text_is_skipped(tmp_path: Path):
    (tmp_path / "none.txt").write_text("none", encoding="utf-8")
    (tmp_path / "blank.txt").write_text(" \n\t\n", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == []


# --- base class: edge cases ---


def test_ignores_other_extensions_and_directories_named_like_files(tmp_path: Path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "noext").write_text("x", encoding="utf-8")
    (tmp_path / "folder.txt").mkdir()

    assert _ids(_FakeReader(tmp_path)) == []


def test_extension_match_is_case_insensitive(tmp_path: Path):
    (tmp_path / "UPPER.TXT").write_text("x", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == ["UPPER.TXT"]


def test_office_lock_files_are_ignored(tmp_path: Path):
    (tmp_path / "~$draft.txt").write_text("x", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == []


def test_control_characters_are_removed_but_whitespace_is_kept(tmp_path: Path):
    (tmp_path / "a.txt").write_bytes(b"a\x00b\x07c\x1fd\x7fe\xc2\x9ff\tg\nh")

    (doc,) = _FakeReader(tmp_path).execute()

    assert doc.content == "abcdef\tg\nh"


def test_content_is_stripped(tmp_path: Path):
    (tmp_path / "a.txt").write_text("\n\n  body  \n\n", encoding="utf-8")

    (doc,) = _FakeReader(tmp_path).execute()

    assert doc.content == "body"


def test_unicode_text_is_preserved(tmp_path: Path):
    (tmp_path / "a.txt").write_text("Educación ñ — ✓", encoding="utf-8")

    (doc,) = _FakeReader(tmp_path).execute()

    assert doc.content == "Educación ñ — ✓"


def test_empty_directory_yields_nothing(tmp_path: Path):
    assert _ids(_FakeReader(tmp_path)) == []


# --- recursive traversal ---


def _touch(root: Path, *relative_paths: str) -> None:
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


def test_folder_is_fully_read_before_moving_to_the_next(tmp_path: Path):
    _touch(
        tmp_path,
        "b.txt",
        "a.txt",
        "c/y.txt",
        "a/x.txt",
        "a/sub/z.txt",
        "a/sub/deeper/w.txt",
    )

    assert _ids(_FakeReader(tmp_path)) == [
        "a.txt",
        "b.txt",
        "a/x.txt",
        "a/sub/z.txt",
        "a/sub/deeper/w.txt",
        "c/y.txt",
    ]


def test_traversal_order_does_not_depend_on_creation_order(tmp_path: Path):
    first, second = tmp_path / "first", tmp_path / "second"
    _touch(first, "z/1.txt", "a/2.txt", "m.txt")
    _touch(second, "m.txt", "a/2.txt", "z/1.txt")

    assert _ids(_FakeReader(first)) == _ids(_FakeReader(second))


def test_repeated_runs_return_the_same_sequence(tmp_path: Path):
    _touch(tmp_path, "b/2.txt", "a/1.txt", "c/d/3.txt", "top.txt")
    reader = _FakeReader(tmp_path)

    assert _ids(reader) == _ids(reader)


def test_empty_subdirectories_are_ignored(tmp_path: Path):
    (tmp_path / "empty" / "nested").mkdir(parents=True)
    _touch(tmp_path, "full/a.txt")

    assert _ids(_FakeReader(tmp_path)) == ["full/a.txt"]


def test_very_deep_nesting_does_not_hit_recursion_limits(tmp_path: Path):
    deep = tmp_path.joinpath(*[f"d{n}" for n in range(60)])
    deep.mkdir(parents=True)
    (deep / "leaf.txt").write_text("x", encoding="utf-8")

    (doc,) = _FakeReader(tmp_path).execute()

    assert doc.metadata["document_id"].endswith("d59/leaf.txt")


def test_unreadable_directory_is_skipped_and_the_rest_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _touch(tmp_path, "a/1.txt", "blocked/2.txt", "c/3.txt")
    real_scandir = os.scandir

    def scandir(path):
        if Path(path).name == "blocked":
            raise PermissionError("denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)

    assert _ids(_FakeReader(tmp_path)) == ["a/1.txt", "c/3.txt"]


def test_unreadable_entry_is_skipped_and_siblings_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _touch(tmp_path, "a.txt", "b.txt")
    real_scandir = os.scandir

    class _Entry:
        def __init__(self, entry: os.DirEntry) -> None:
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def is_dir(self, follow_symlinks: bool = True) -> bool:
            if self.name == "a.txt":
                raise OSError("broken entry")
            return self._entry.is_dir(follow_symlinks=follow_symlinks)

        def is_file(self) -> bool:
            return self._entry.is_file()

    monkeypatch.setattr(
        os, "scandir", lambda path: [_Entry(e) for e in real_scandir(path)]
    )

    assert _ids(_FakeReader(tmp_path)) == ["b.txt"]


def test_symlinked_directory_cycle_is_not_followed(tmp_path: Path):
    _touch(tmp_path, "real/a.txt")
    try:
        (tmp_path / "real" / "loop").symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this system")

    assert _ids(_FakeReader(tmp_path)) == ["real/a.txt"]


def test_broken_symlink_is_ignored(tmp_path: Path):
    _touch(tmp_path, "ok.txt")
    try:
        (tmp_path / "dangling.txt").symlink_to(tmp_path / "missing.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this system")

    assert _ids(_FakeReader(tmp_path)) == ["ok.txt"]


def test_one_failing_file_in_a_subfolder_does_not_stop_the_next_folder(
    tmp_path: Path,
):
    _touch(tmp_path, "b/ok.txt")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "bad.txt").write_text("boom", encoding="utf-8")

    assert _ids(_FakeReader(tmp_path)) == ["b/ok.txt"]


# --- markdown reader ---


def test_markdown_reader_reads_md_files_only(tmp_path: Path):
    (tmp_path / "ok.md").write_text("# Title\n\nbody", encoding="utf-8")
    (tmp_path / "other.txt").write_text("ignored", encoding="utf-8")

    (doc,) = StreamingReadMarkdownFilesUseCase(tmp_path).execute()

    assert doc.content == "# Title\n\nbody"
    assert doc.metadata["source_type"] == "markdown"


def test_markdown_reader_skips_empty_and_undecodable_files(tmp_path: Path):
    (tmp_path / "ok.md").write_text("text", encoding="utf-8")
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00bad")

    assert _ids(StreamingReadMarkdownFilesUseCase(tmp_path)) == ["ok.md"]


def test_markdown_reader_keeps_existing_tables_untouched(tmp_path: Path):
    table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    (tmp_path / "t.md").write_text(table, encoding="utf-8")

    (doc,) = StreamingReadMarkdownFilesUseCase(tmp_path).execute()

    assert doc.content == table


# --- progress reporting ---


def test_count_files_counts_only_candidates_recursively(tmp_path: Path):
    _touch(tmp_path, "a.txt", "sub/b.txt", "sub/deep/c.txt", "ignored.md", "~$lock.txt")

    assert _FakeReader(tmp_path).count_files() == 3


def test_count_files_is_zero_for_empty_directory(tmp_path: Path):
    assert _FakeReader(tmp_path).count_files() == 0


def test_on_file_done_is_called_for_documents_and_skipped_files(tmp_path: Path):
    (tmp_path / "a_ok.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "b_boom.txt").write_text("boom", encoding="utf-8")
    (tmp_path / "c_blank.txt").write_text(" ", encoding="utf-8")
    done: list[int] = []

    docs = list(_FakeReader(tmp_path).execute(on_file_done=lambda: done.append(1)))

    assert len(docs) == 1
    assert len(done) == 3


def test_on_file_done_matches_count_files(tmp_path: Path):
    _touch(tmp_path, "a.txt", "s/b.txt", "s/t/c.txt")
    reader = _FakeReader(tmp_path)
    done: list[int] = []

    list(reader.execute(on_file_done=lambda: done.append(1)))

    assert len(done) == reader.count_files()
