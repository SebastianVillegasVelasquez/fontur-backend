from pathlib import Path

import pdfplumber
from pdfplumber.page import Page

from app.rag.domain.tables import rows_to_markdown_table
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase


class StreamingReadPdfFilesUseCase(StreamingReadFilesUseCase):
    """Reads the PDF files (.pdf) of a directory as RawDocument objects.

    Each page is read top to bottom: text outside tables is kept as plain text
    and every detected table becomes a Markdown table in its original position,
    so table text is not duplicated or scrambled into the paragraphs. Pages with
    no text layer (scans) contribute nothing; OCR is not performed.
    """

    extension = ".pdf"
    source_type = "pdf"

    def _extract_text(self, file_path: Path) -> str | None:
        with pdfplumber.open(file_path) as pdf:
            pages = (self._extract_page(page) for page in pdf.pages)
            return "\n\n".join(text for text in pages if text)

    def _extract_page(self, page: Page) -> str:
        blocks: list[str] = []
        cursor = 0.0

        for table in sorted(page.find_tables(), key=lambda found: found.bbox[1]):
            _, top, _, bottom = table.bbox
            blocks.append(self._text_between(page, cursor, top))
            blocks.append(rows_to_markdown_table(table.extract()))
            cursor = max(cursor, bottom)

        blocks.append(self._text_between(page, cursor, float(page.height)))
        return "\n\n".join(block for block in blocks if block)

    @staticmethod
    def _text_between(page: Page, top: float, bottom: float) -> str:
        """Text of the full-width band of the page between two heights."""
        if bottom - top < 1:
            return ""
        band = page.within_bbox((0, top, float(page.width), bottom))
        return (band.extract_text() or "").strip()
