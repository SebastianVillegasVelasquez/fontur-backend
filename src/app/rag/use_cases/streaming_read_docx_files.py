from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.rag.domain.tables import rows_to_markdown_table
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase


class StreamingReadDocxFilesUseCase(StreamingReadFilesUseCase):
    """Reads the Word files (.docx) of a directory as RawDocument objects.

    Paragraphs and tables are emitted in document order. Headings and list
    items keep their Markdown markers, and tables become Markdown tables.
    Empty paragraphs and empty cells are ignored.
    """

    extension = ".docx"
    source_type = "docx"

    def _extract_text(self, file_path: Path) -> str | None:
        document = Document(str(file_path))
        blocks: list[str] = []

        for child in document.element.body.iterchildren():
            if child.tag == qn("w:p"):
                block = self._format_paragraph(Paragraph(child, document))
            elif child.tag == qn("w:tbl"):
                block = self._format_table(Table(child, document))
            else:
                continue

            if block:
                blocks.append(block)

        return "\n\n".join(blocks)

    @staticmethod
    def _format_paragraph(paragraph: Paragraph) -> str:
        text = paragraph.text.strip()
        if not text:
            return ""

        style_name = (paragraph.style.name if paragraph.style else None) or ""
        if style_name == "Title":
            return f"# {text}"
        if style_name.startswith("Heading "):
            level = style_name.removeprefix("Heading ")
            if level.isdigit():
                return f"{'#' * min(int(level), 6)} {text}"
        if style_name.startswith("List"):
            return f"- {text}"
        return text

    @staticmethod
    def _format_table(table: Table) -> str:
        rows: list[list[str | None]] = []
        for row in table.rows:
            cells = []
            previous = None
            for cell in row.cells:
                # A merged cell is repeated once per spanned column; keep the
                # column count but not the duplicated text.
                cells.append("" if cell._tc is previous else cell.text)
                previous = cell._tc
            rows.append(cells)
        return rows_to_markdown_table(rows)
