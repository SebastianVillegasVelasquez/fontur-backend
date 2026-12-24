import abc
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar

import structlog

from app.core.exceptions import (
    DirectoryNotExists,
    DocumentWithoutTextError,
    UnreadableDocumentError,
)
from app.rag.domain.models import RawDocument

logger = structlog.get_logger()

# Control characters to drop, keeping tab (9), line feed (10) and carriage
# return (13), which the text structure relies on.
_CONTROL_CODES = (*range(0, 9), 11, 12, *range(14, 32), *range(127, 160))
_CONTROL_TABLE = dict.fromkeys(_CONTROL_CODES)


class StreamingReadFilesUseCase(abc.ABC):
    """Base use case that lazily reads one kind of file from a directory.

    Subclasses only declare the file 'extension' and how to turn a file into
    text. Discovery, cleaning, metadata and error handling live here so every
    format behaves the same: a file that is unreadable, or has no text, is
    logged and skipped instead of aborting the ingestion.

    Attributes:
        base_dir: Root directory searched recursively.
    """

    extension: ClassVar[str]
    source_type: ClassVar[str]

    def __init__(self, base_dir: Path | str) -> None:
        """Initialize the use case with a base directory.

        Args:
            base_dir: Directory containing the files. A string or a Path.

        Raises:
            DirectoryNotExists: If the directory does not exist.
        """
        self.base_dir = self._validate_base_dir(base_dir=base_dir)

    def count_files(self) -> int:
        """Counts the files of this format that 'execute' will try to read.

        Only walks the directory tree; no file is opened.
        """
        return sum(1 for path in self.walk(self.base_dir) if self._is_candidate(path))

    def execute(
        self, on_file_done: Callable[[], None] | None = None
    ) -> Iterator[RawDocument]:
        """Yields one RawDocument per readable file with extractable text.

        Args:
            on_file_done: Called once per candidate file after it was handled,
                whether it produced a document or was skipped.

        Yields:
            RawDocument: With 'file_path', the cleaned 'content' and a
                metadata dict holding 'file_name', 'source_type' and
                'document_id', the path relative to the base directory in
                POSIX form, which is unique and stable across runs.
        """
        for file_path in self.walk(self.base_dir):
            if not self._is_candidate(file_path):
                continue

            document = self._read_document(file_path)
            if document is not None:
                yield document

            if on_file_done:
                on_file_done()

    def find(self, document_id: str) -> RawDocument | None:
        """Reads only the document with the given id, as 'execute' would.

        The id is compared with the discovered files and never turned into a
        path, so it cannot reach anything outside the base directory.

        Args:
            document_id: Path relative to the base directory, in POSIX form.

        Returns:
            The document, or None if there is no such file of this format or it
            would be skipped.
        """
        for file_path in self.walk(self.base_dir):
            if self._document_id(file_path) == document_id and self._is_candidate(
                file_path
            ):
                return self._read_document(file_path)
        return None

    def _document_id(self, file_path: Path) -> str:
        return file_path.relative_to(self.base_dir).as_posix()

    def _read_document(self, file_path: Path) -> RawDocument | None:
        """Reads a file, returning None when it must be skipped.

        Any failure is contained here because one corrupt file must not stop
        the ingestion of the rest.
        """
        try:
            return self.load(file_path)
        except UnreadableDocumentError:
            logger.warning("document_unreadable", file=str(file_path), exc_info=True)
        except DocumentWithoutTextError:
            logger.warning("document_without_text", file=str(file_path))
        return None

    def load(self, file_path: Path) -> RawDocument:
        """Reads one file under the base directory, telling why it failed.

        Raises:
            UnreadableDocumentError: If the text cannot be extracted.
            DocumentWithoutTextError: If there is no text to ingest.
        """
        try:
            text = self._extract_text(file_path)
        except Exception as error:
            raise UnreadableDocumentError(f"{type(error).__name__}: {error}") from error

        content = self._clean_unicode_text(text or "").strip()
        if not content:
            raise DocumentWithoutTextError(f"{file_path.name} has no text")
        return RawDocument(
            file_path=str(file_path),
            content=content,
            metadata={
                "file_name": file_path.name,
                "source_type": self.source_type,
                "document_id": self._document_id(file_path),
            },
        )

    @staticmethod
    def walk(root: Path) -> Iterator[Path]:
        """Yields every file under 'root', depth first and in a stable order.

        The files of a directory come first, sorted by name, and then each
        subdirectory is fully visited, also sorted by name, before moving on
        to the next one. Symlinked directories are not followed, so a cycle
        cannot loop forever, and a directory that cannot be listed is logged
        and skipped instead of aborting the walk.
        """
        pending = [root]
        while pending:
            directory = pending.pop()
            try:
                entries = sorted(os.scandir(directory), key=lambda e: e.name)
            except OSError:
                logger.warning(
                    "directory_unreadable", directory=str(directory), exc_info=True
                )
                continue

            subdirectories: list[Path] = []
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        subdirectories.append(Path(entry.path))
                    elif entry.is_file():
                        yield Path(entry.path)
                except OSError:
                    logger.warning("entry_unreadable", entry=entry.path, exc_info=True)

            pending.extend(reversed(subdirectories))

    @abc.abstractmethod
    def _extract_text(self, file_path: Path) -> str | None:
        """Extracts the text of one file.

        Args:
            file_path: File to read.

        Returns:
            The text, with tables rendered as Markdown. None or an empty string
            when the file has no text.
        """

    def _is_candidate(self, file_path: Path) -> bool:
        """Tells whether a path is a file of this format.

        Office lock files ('~$name.docx') share the extension but are not
        documents, so they are ignored.
        """
        return (
            file_path.is_file()
            and file_path.suffix.lower() == self.extension
            and not file_path.name.startswith("~$")
        )

    @staticmethod
    def _validate_base_dir(base_dir: Path | str) -> Path:
        """Validate that the given directory exists and return a Path object.

        Raises:
            DirectoryNotExists: If the directory does not exist.
        """
        base_dir = Path(base_dir)

        if not base_dir.is_dir():
            raise DirectoryNotExists(
                f"Directory {base_dir} does not found during the inspection"
            )
        return base_dir

    @staticmethod
    def _clean_unicode_text(text: str) -> str:
        """Removes non-printable control characters, keeping tabs and newlines."""
        return text.translate(_CONTROL_TABLE)
