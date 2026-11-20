from dataclasses import dataclass, field

_CELL_WIDTH = 100
_CELL_HEIGHT = 20
_TABLE_LEFT = 72
_TABLE_TOP = 600


@dataclass
class PageSpec:
    """Content of one test PDF page, drawn top to bottom."""

    before: list[str] = field(default_factory=list)
    table: list[list[str]] | None = None
    after: list[str] = field(default_factory=list)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _text(x: int, y: int, text: str) -> str:
    return f"BT /F1 12 Tf {x} {y} Td ({_escape(text)}) Tj ET\n"


def _page_stream(page: PageSpec) -> str:
    stream = ""
    for index, line in enumerate(page.before):
        stream += _text(72, 740 - 14 * index, line)

    if page.table:
        rows, cols = len(page.table), max(len(row) for row in page.table)
        right = _TABLE_LEFT + _CELL_WIDTH * cols
        bottom = _TABLE_TOP - _CELL_HEIGHT * rows
        for r in range(rows + 1):
            y = _TABLE_TOP - _CELL_HEIGHT * r
            stream += f"{_TABLE_LEFT} {y} m {right} {y} l S\n"
        for c in range(cols + 1):
            x = _TABLE_LEFT + _CELL_WIDTH * c
            stream += f"{x} {_TABLE_TOP} m {x} {bottom} l S\n"
        for r, row in enumerate(page.table):
            for c, cell in enumerate(row):
                if cell:
                    x = _TABLE_LEFT + _CELL_WIDTH * c + 4
                    y = _TABLE_TOP - _CELL_HEIGHT * r - 14
                    stream += _text(x, y, cell)

    for index, line in enumerate(page.after):
        stream += _text(72, 500 - 14 * index, line)
    return stream


def build_pdf(pages: list[PageSpec]) -> bytes:
    """Builds a valid PDF with Helvetica text and optional ruled tables."""
    page_ids = [4 + 2 * n for n in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, page in zip(page_ids, pages, strict=True):
        stream = _page_stream(page)
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {page_id + 1} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")

    body = "%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    body += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    body += f"startxref\n{xref}\n%%EOF"
    return body.encode("latin-1")
