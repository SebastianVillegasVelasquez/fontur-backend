from pathlib import Path

import pytest
from docx import Document

from app.rag.use_cases.streaming_read_docx_files import StreamingReadDocxFilesUseCase


def _read(tmp_path: Path) -> list:
    return list(StreamingReadDocxFilesUseCase(tmp_path).execute())


def _blocks(tmp_path: Path) -> list[str]:
    (doc,) = _read(tmp_path)
    return doc.content.split("\n\n")


# --- happy path ---


def test_reads_paragraphs_headings_lists_and_tables_in_order(tmp_path: Path):
    document = Document()
    document.add_heading("Guide", level=1)
    document.add_paragraph("Intro text")
    document.add_paragraph("first item", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Course"
    table.cell(0, 1).text = "Credits"
    table.cell(1, 0).text = "Math"
    document.add_paragraph("After table")
    document.save(tmp_path / "guide.docx")

    assert _blocks(tmp_path) == [
        "# Guide",
        "Intro text",
        "- first item",
        "| Course | Credits |\n| --- | --- |\n| Math |  |",
        "After table",
    ]


def test_metadata_and_relative_document_id(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    document = Document()
    document.add_paragraph("text")
    document.save(tmp_path / "sub" / "a.docx")

    (doc,) = _read(tmp_path)

    assert doc.metadata == {
        "file_name": "a.docx",
        "source_type": "docx",
        "document_id": "sub/a.docx",
    }


def test_heading_levels_map_to_markdown_levels(tmp_path: Path):
    document = Document()
    document.add_heading("One", level=1)
    document.add_heading("Two", level=2)
    document.add_heading("Three", level=3)
    document.save(tmp_path / "h.docx")

    assert _blocks(tmp_path) == ["# One", "## Two", "### Three"]


def test_title_style_becomes_top_level_heading(tmp_path: Path):
    document = Document()
    document.add_heading("Main title", level=0)
    document.save(tmp_path / "t.docx")

    assert _blocks(tmp_path) == ["# Main title"]


# --- bad cases ---


def test_corrupt_file_is_skipped(tmp_path: Path):
    (tmp_path / "corrupt.docx").write_bytes(b"not a zip")

    assert _read(tmp_path) == []


def test_empty_document_is_skipped(tmp_path: Path):
    Document().save(tmp_path / "empty.docx")

    assert _read(tmp_path) == []


def test_corrupt_file_does_not_stop_valid_ones(tmp_path: Path):
    (tmp_path / "a_corrupt.docx").write_bytes(b"not a zip")
    document = Document()
    document.add_paragraph("valid")
    document.save(tmp_path / "b_valid.docx")

    (doc,) = _read(tmp_path)

    assert doc.content == "valid"


def test_office_lock_file_is_ignored(tmp_path: Path):
    (tmp_path / "~$lock.docx").write_bytes(b"lock")

    assert _read(tmp_path) == []


def test_legacy_doc_extension_is_not_read(tmp_path: Path):
    (tmp_path / "old.doc").write_bytes(b"legacy")

    assert _read(tmp_path) == []


# --- edge cases ---


def test_blank_and_whitespace_paragraphs_are_ignored(tmp_path: Path):
    document = Document()
    document.add_paragraph("")
    document.add_paragraph("   ")
    document.add_paragraph("real")
    document.add_paragraph("\t")
    document.save(tmp_path / "blank.docx")

    assert _blocks(tmp_path) == ["real"]


def test_empty_heading_is_ignored(tmp_path: Path):
    document = Document()
    document.add_heading("", level=2)
    document.add_paragraph("body")
    document.save(tmp_path / "h.docx")

    assert _blocks(tmp_path) == ["body"]


def test_heading_beyond_level_six_is_capped(tmp_path: Path):
    document = Document()
    document.add_paragraph("deep", style="Heading 9")
    document.save(tmp_path / "deep.docx")

    assert _blocks(tmp_path) == ["###### deep"]


def test_table_only_document(tmp_path: Path):
    document = Document()
    table = document.add_table(rows=2, cols=2)
    for r, row in enumerate([["A", "B"], ["1", "2"]]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    document.save(tmp_path / "table.docx")

    assert _blocks(tmp_path) == ["| A | B |\n| --- | --- |\n| 1 | 2 |"]


def test_table_with_all_cells_empty_is_dropped(tmp_path: Path):
    document = Document()
    document.add_table(rows=2, cols=2)
    document.add_paragraph("after")
    document.save(tmp_path / "empty_table.docx")

    assert _blocks(tmp_path) == ["after"]


def test_table_cells_with_pipes_and_line_breaks(tmp_path: Path):
    document = Document()
    table = document.add_table(rows=2, cols=1)
    table.cell(0, 0).text = "Header"
    table.cell(1, 0).text = "a|b\nsecond line"
    document.save(tmp_path / "t.docx")

    assert _blocks(tmp_path) == ["| Header |\n| --- |\n| a\\|b second line |"]


def test_horizontally_merged_cell_text_is_not_duplicated(tmp_path: Path):
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Merged"
    table.cell(1, 0).text = "a"
    table.cell(1, 1).text = "b"
    document.save(tmp_path / "merged.docx")

    assert _blocks(tmp_path) == ["| Merged |  |\n| --- | --- |\n| a | b |"]


def test_multiple_tables_keep_their_position(tmp_path: Path):
    document = Document()
    for label in ("first", "second"):
        document.add_paragraph(label)
        table = document.add_table(rows=1, cols=1)
        table.cell(0, 0).text = label.upper()
    document.save(tmp_path / "two.docx")

    assert _blocks(tmp_path) == [
        "first",
        "| FIRST |\n| --- |",
        "second",
        "| SECOND |\n| --- |",
    ]


def test_unicode_text_is_preserved(tmp_path: Path):
    document = Document()
    document.add_paragraph("Educación ñ — ✓")
    document.save(tmp_path / "u.docx")

    assert _blocks(tmp_path) == ["Educación ñ — ✓"]


def test_extension_is_case_insensitive(tmp_path: Path):
    document = Document()
    document.add_paragraph("text")
    document.save(tmp_path / "UPPER.DOCX")

    assert len(_read(tmp_path)) == 1


@pytest.mark.parametrize("style", ["List Bullet", "List Number"])
def test_list_styles_become_bullets(tmp_path: Path, style: str):
    document = Document()
    document.add_paragraph("item", style=style)
    document.save(tmp_path / "l.docx")

    assert _blocks(tmp_path) == ["- item"]
