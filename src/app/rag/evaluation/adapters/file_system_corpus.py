from pathlib import Path

from app.rag.evaluation.domain.exceptions import DocumentNotFoundError

# The corpus is flat: an id is a bare file name. Separators and ":" also rule out
# absolute paths, drive-relative paths and NTFS alternate data streams on Windows.
_FORBIDDEN_CHARS = frozenset("/\\:\x00")
_FORBIDDEN_NAMES = frozenset({".", ".."})


class FileSystemCorpus:
    """Corpus backed by a flat folder of files."""

    __slots__ = "path"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self, document_id: str) -> str:
        """Reads a document as UTF-8 text.

        Args:
            document_id: File name of the document.

        Returns:
            The document content.

        Raises:
            DocumentNotFoundError: If the document does not exist or the id is
                not a bare file name inside the corpus folder.
        """
        document_path = self._locate(document_id)
        # Same read as the ingestion, so character offsets match exactly.
        return document_path.read_text(encoding="utf-8")

    def _locate(self, document_id: str) -> Path:
        """Resolves an id to a file inside the corpus folder.

        Raises:
            DocumentNotFoundError: If the id is unsafe or no such file exists.
        """
        # One error for every rejection, so callers cannot tell
        # "does not exist" apart from "not allowed".
        not_found = DocumentNotFoundError(
            f"Document {document_id!r} was not found in {self.path}"
        )

        if (
            not document_id.strip()
            or document_id in _FORBIDDEN_NAMES
            or any(char in _FORBIDDEN_CHARS for char in document_id)
        ):
            raise not_found

        base = self.path.resolve()
        candidate = (base / document_id).resolve()

        # resolve() follows symlinks: a link pointing outside the folder ends up
        # with a different parent and is rejected here.
        if candidate.parent != base or not candidate.is_file():
            raise not_found
        return candidate
