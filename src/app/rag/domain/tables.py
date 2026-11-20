import re
from collections.abc import Sequence

_WHITESPACE = re.compile(r"\s+")


def rows_to_markdown_table(rows: Sequence[Sequence[str | None]]) -> str:
    """Renders extracted table rows as a Markdown table.

    Null cells become empty, line breaks inside a cell are collapsed and the
    pipe character is escaped so a cell can never break the row. Rows with no
    content are dropped and short rows are padded to the widest one. The first
    non-empty row is used as the header.

    Args:
        rows: Table rows as extracted from the source, possibly with None cells.

    Returns:
        The Markdown table, or an empty string if the table has no content.
    """
    cleaned = [[_clean_cell(cell) for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return ""

    width = max(len(row) for row in cleaned)
    padded = [row + [""] * (width - len(row)) for row in cleaned]

    lines = [_format_row(padded[0]), _format_row(["---"] * width)]
    lines.extend(_format_row(row) for row in padded[1:])
    return "\n".join(lines)


def _clean_cell(cell: str | None) -> str:
    """Normalizes one cell: None to empty, single-line text, escaped pipes."""
    if cell is None:
        return ""
    return _WHITESPACE.sub(" ", cell).strip().replace("|", "\\|")


def _format_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"
