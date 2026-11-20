from pathlib import Path

from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase


class StreamingReadMarkdownFilesUseCase(StreamingReadFilesUseCase):
    """Reads the markdown files (.md) of a directory as RawDocument objects.

    Files that are not valid UTF-8 are skipped.
    """

    extension = ".md"
    source_type = "markdown"

    def _extract_text(self, file_path: Path) -> str | None:
        return file_path.read_text(encoding="utf-8")
