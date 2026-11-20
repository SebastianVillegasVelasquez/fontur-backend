from app.rag.domain.tables import rows_to_markdown_table


def test_renders_header_separator_and_rows():
    table = rows_to_markdown_table([["Name", "Score"], ["Ana", "10"], ["Luis", "8"]])

    assert table.splitlines() == [
        "| Name | Score |",
        "| --- | --- |",
        "| Ana | 10 |",
        "| Luis | 8 |",
    ]


def test_header_only_table_is_valid():
    assert rows_to_markdown_table([["A", "B"]]) == "| A | B |\n| --- | --- |"


def test_none_cells_become_empty():
    table = rows_to_markdown_table([["A", None], [None, "x"]])

    assert table.splitlines()[2] == "|  | x |"
    assert "None" not in table


def test_pipes_are_escaped_so_cells_cannot_break_the_row():
    table = rows_to_markdown_table([["a|b", "c"]])

    assert table.splitlines()[0] == "| a\\|b | c |"


def test_line_breaks_and_repeated_spaces_are_collapsed():
    table = rows_to_markdown_table([["multi\nline\r\ntext", "  a   b  "]])

    assert table.splitlines()[0] == "| multi line text | a b |"


def test_short_rows_are_padded_to_the_widest_row():
    table = rows_to_markdown_table([["A"], ["x", "y", "z"]])

    assert table.splitlines() == [
        "| A |  |  |",
        "| --- | --- | --- |",
        "| x | y | z |",
    ]


def test_rows_without_content_are_dropped():
    table = rows_to_markdown_table([[None, " "], ["A", "B"], [""], ["x", "y"]])

    assert table.splitlines() == ["| A | B |", "| --- | --- |", "| x | y |"]


def test_empty_header_row_is_skipped_and_next_row_becomes_header():
    table = rows_to_markdown_table([[None, None], ["H1", "H2"], ["a", "b"]])

    assert table.splitlines()[0] == "| H1 | H2 |"


def test_table_without_rows_returns_empty_string():
    assert rows_to_markdown_table([]) == ""


def test_table_with_only_blank_cells_returns_empty_string():
    assert rows_to_markdown_table([[None, " "], [""], []]) == ""


def test_unicode_and_markdown_symbols_are_preserved():
    table = rows_to_markdown_table([["Código", "Año"], ["*énfasis*", "2026"]])

    assert "| *énfasis* | 2026 |" in table
