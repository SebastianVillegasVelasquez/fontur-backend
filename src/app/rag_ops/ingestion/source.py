from pathlib import Path

from app.core.exceptions import DocumentWithoutTextError, UnreadableDocumentError
from app.rag.domain.models import RawDocument
from app.rag.use_cases.streaming_ingest_pipeline import build_file_readers
from app.rag.use_cases.streaming_read_files import StreamingReadFilesUseCase


class DocumentError(Exception):
    """A document cannot be read. 'code' identifies the reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class DocumentSource:
    """The directory of the server the index is built from."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def list_documents(self) -> tuple[list[str], list[str]]:
        """Returns the ids of the supported and the unsupported files.

        Both are empty when the directory does not exist. Office lock files and
        hidden files are ignored.
        """
        if not self.base_dir.is_dir():
            return [], []
        extensions = {reader.extension for reader in build_file_readers(self.base_dir)}
        supported, unsupported = [], []
        for path in StreamingReadFilesUseCase.walk(self.base_dir):
            if path.name.startswith(("~$", ".")):
                continue
            found = supported if path.suffix.lower() in extensions else unsupported
            found.append(path.relative_to(self.base_dir).as_posix())
        return supported, unsupported

    def read(self, document_id: str) -> RawDocument:
        """Reads a document listed by 'list_documents'.

        Raises:
            DocumentError: If it is missing, unreadable, or has no text.
        """
        path = self.base_dir / document_id
        if not path.is_file():
            raise DocumentError("missing_file", "The file is no longer there")
        for reader in build_file_readers(self.base_dir):
            if reader.extension == path.suffix.lower():
                try:
                    return reader.load(path)
                except UnreadableDocumentError as error:
                    raise DocumentError("unreadable", str(error)) from error
                except DocumentWithoutTextError as error:
                    raise DocumentError("without_text", str(error)) from error
        raise DocumentError("unsupported_format", f"Cannot read {path.suffix} files")
