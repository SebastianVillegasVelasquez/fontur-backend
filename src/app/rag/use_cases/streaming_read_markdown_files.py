from collections.abc import Iterator
from pathlib import Path

from app.core.exceptions import DirectoryNotExists
from app.rag.domain.models import RawDocument


class StreamingReadMarkdownFilesUseCase:
    """Use case for reading and extracting markdown files from a directory.

    This class recursively discovers all markdown files (.md) in a specified
    directory and yields them as RawDocument objects with metadata extraction.
    Files with encoding errors are skipped gracefully.

    Attributes:
        base_dir (Path): The root directory to search for markdown files.
    """

    def __init__(self, base_dir: Path | str) -> None:
        """Initialize the use case with a base directory.

        Args:
            base_dir: Path to the directory containing markdown files.
                Can be a string or Path object.

        Raises:
            DirectoryNotExists: If the directory does not exist.
        """
        self.base_dir = self._validate_base_dir(base_dir=base_dir)

    def execute(self) -> Iterator[RawDocument]:
        """Recursively discover and yield markdown files as RawDocument objects.

        Iterates through all markdown files (.md) in the base directory and
        its subdirectories, reading their content and extracting metadata.
        Files that cannot be decoded as UTF-8 are skipped.

        Yields:
            RawDocument: Document objects with the following fields:
                - file_path: Full path to the file
                - content: Cleaned file content as string
                - metadata: Dict with 'file_name' and 'document_id', the
                  path relative to the base directory in POSIX form, which
                  is unique and stable across ingestion runs
        """
        for file_path in self.base_dir.rglob("*.md"):
            try:
                content: str = file_path.read_text(encoding="utf-8")
                clean_text: str = self._clean_unicode_text(content)

                yield RawDocument(
                    file_path=str(file_path),
                    content=clean_text,
                    metadata={
                        "file_name": file_path.name,
                        "document_id": file_path.relative_to(self.base_dir).as_posix(),
                    },
                )
            except UnicodeDecodeError:
                continue

    @staticmethod
    def _validate_base_dir(base_dir: Path | str) -> Path:
        """Validate that the given directory exists and return a Path object.

        Args:
            base_dir: Path to validate. Can be a string or Path object.

        Returns:
            Path: A Path object pointing to the validated directory.

        Raises:
            DirectoryNotExists: If the directory does not exist.
        """
        if isinstance(base_dir, str):
            base_dir = Path(base_dir)

        if (not base_dir.is_dir()) and (not base_dir.exists()):
            raise DirectoryNotExists(
                f"Directory {base_dir} does not found during the inspection"
            )
        return base_dir

    @staticmethod
    def _clean_unicode_text(text: str) -> str:
        """Removes non-printable Unicode control characters from the text.

        This method filters out ASCII and Unicode control characters (ranges
        00-08, 0B-0C, 0E-1F, and 7F-9F) while explicitly preserving standard
        formatting characters like tabs (\t), line feeds (\n), and carriage
        returns (\r) to maintain Markdown structure.

        Args:
            text (str): The input string to be cleaned.

        Returns:
            str: The cleaned string with control characters removed.
        """
        import re

        return re.sub(
            r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]", "", text
        )
