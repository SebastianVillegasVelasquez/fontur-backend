from pathlib import Path

from app.rag.use_cases.streaming_read_pdf_files import StreamingReadPdfFilesUseCase
from tests.unit.pdf_factory import PageSpec, build_pdf


def _write(tmp_path: Path, name: str, pages: list[PageSpec]) -> None:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_pdf(pages))


def _read(tmp_path: Path) -> list:
    return list(StreamingReadPdfFilesUseCase(tmp_path).execute())


# --- happy path ---


def test_extracts_text_and_metadata(tmp_path: Path):
    _write(tmp_path, "sub/doc.pdf", [PageSpec(before=["Hello PDF"])])

    (doc,) = _read(tmp_path)

    assert doc.content == "Hello PDF"
    assert doc.metadata == {
        "file_name": "doc.pdf",
        "source_type": "pdf",
        "document_id": "sub/doc.pdf",
    }


def test_text_and_table_keep_their_order(tmp_path: Path):
    page = PageSpec(
        before=["Intro text"],
        table=[["Course", "Credits"], ["Math", "4"]],
        after=["After table"],
    )
    _write(tmp_path, "t.pdf", [page])

    (doc,) = _read(tmp_path)

    assert doc.content.split("\n\n") == [
        "Intro text",
        "| Course | Credits |\n| --- | --- |\n| Math | 4 |",
        "After table",
    ]


def test_table_text_is_not_repeated_in_the_paragraphs(tmp_path: Path):
    page = PageSpec(table=[["Course", "Credits"], ["Math", "4"]], after=["End"])
    _write(tmp_path, "t.pdf", [page])

    (doc,) = _read(tmp_path)

    assert doc.content.count("Course") == 1
    assert doc.content.count("Math") == 1


def test_multiple_pages_are_joined_in_order(tmp_path: Path):
    _write(
        tmp_path,
        "m.pdf",
        [PageSpec(before=["Page one"]), PageSpec(before=["Page two"])],
    )

    (doc,) = _read(tmp_path)

    assert doc.content == "Page one\n\nPage two"


# --- bad cases ---


def test_corrupt_file_is_skipped_and_valid_ones_continue(tmp_path: Path):
    (tmp_path / "a_corrupt.pdf").write_bytes(b"not a pdf")
    _write(tmp_path, "b_valid.pdf", [PageSpec(before=["valid"])])

    (doc,) = _read(tmp_path)

    assert doc.metadata["document_id"] == "b_valid.pdf"


def test_zero_byte_file_is_skipped(tmp_path: Path):
    (tmp_path / "empty.pdf").write_bytes(b"")

    assert _read(tmp_path) == []


def test_pdf_without_text_layer_is_skipped(tmp_path: Path):
    _write(tmp_path, "scan.pdf", [PageSpec()])

    assert _read(tmp_path) == []


def test_non_pdf_extensions_are_ignored(tmp_path: Path):
    (tmp_path / "a.pdf.txt").write_bytes(build_pdf([PageSpec(before=["x"])]))

    assert _read(tmp_path) == []


# --- edge cases ---


def test_blank_page_between_text_pages_is_ignored(tmp_path: Path):
    _write(
        tmp_path,
        "gap.pdf",
        [PageSpec(before=["first"]), PageSpec(), PageSpec(before=["last"])],
    )

    (doc,) = _read(tmp_path)

    assert doc.content == "first\n\nlast"


def test_table_with_empty_cells_renders_empty_columns(tmp_path: Path):
    _write(tmp_path, "t.pdf", [PageSpec(table=[["A", "B"], ["x", ""]])])

    (doc,) = _read(tmp_path)

    assert doc.content == "| A | B |\n| --- | --- |\n| x |  |"


def test_table_only_page_has_no_surrounding_text(tmp_path: Path):
    _write(tmp_path, "t.pdf", [PageSpec(table=[["A"], ["1"]])])

    (doc,) = _read(tmp_path)

    assert doc.content == "| A |\n| --- |\n| 1 |"


def test_table_on_each_page_is_extracted(tmp_path: Path):
    _write(
        tmp_path,
        "two.pdf",
        [
            PageSpec(table=[["A"], ["1"]]),
            PageSpec(table=[["B"], ["2"]]),
        ],
    )

    (doc,) = _read(tmp_path)

    assert doc.content == "| A |\n| --- |\n| 1 |\n\n| B |\n| --- |\n| 2 |"


def test_parentheses_in_text_are_preserved(tmp_path: Path):
    _write(tmp_path, "p.pdf", [PageSpec(before=["Total (approx.)"])])

    (doc,) = _read(tmp_path)

    assert doc.content == "Total (approx.)"


def test_extension_is_case_insensitive(tmp_path: Path):
    _write(tmp_path, "UPPER.PDF", [PageSpec(before=["text"])])

    assert len(_read(tmp_path)) == 1
