from pathlib import Path

from app.rag.evaluation.domain.exceptions import DocumentNotFoundError
from app.rag.use_cases.streaming_ingest_pipeline import build_file_readers


class FileSystemCorpus:
    """Corpus that serves the documents exactly as the ingestion reads them.

    Evidence offsets are compared with chunk offsets, so the text comes from the
    ingestion readers: same formats, cleaning and document ids.
    """

    __slots__ = ("path",)

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self, document_id: str) -> str:
        """Returns the text of a document as the ingestion sees it.

        Args:
            document_id: Path relative to the corpus folder, in POSIX form.

        Returns:
            The document content.

        Raises:
            DocumentNotFoundError: If no readable document has that id, or it
                is a link that points outside the folder.
            DirectoryNotExists: If the corpus folder does not exist.
        """
        for reader in build_file_readers(self.path):
            document = reader.find(document_id)
            if document is not None and self._is_inside(document.file_path):
                return document.content
        raise DocumentNotFoundError(
            f"Document {document_id!r} was not found in {self.path}"
        )

    def _is_inside(self, file_path: str) -> bool:
        return Path(file_path).resolve().is_relative_to(self.path.resolve())
