from collections.abc import Sequence
from typing import Protocol


class Corpus(Protocol):
    """Source of document texts."""

    def read(self, document_id: str) -> str:
        """Reads a document from the corpus.

        Unsafe ids are rejected. The text is exactly what the indexing pipeline
        sees.

        Args:
            document_id: Identifier of the document.

        Returns:
            The document content.

        Raises:
            DocumentNotFoundError: If the document is missing or the id is unsafe.
        """
        ...


class DraftSource(Protocol):
    """Source of the draft questions."""

    def load(self) -> dict:
        """Loads the draft.

        The source location is configured on the implementation, so callers
        never deal with paths or file formats.

        Returns:
            The parsed draft.

        Raises:
            DraftLoadError: If the draft cannot be loaded.
        """
        ...


class GoldenSetStore(Protocol):
    """Destination of the generated golden set."""

    def save(self, lines: Sequence[str]) -> None:
        """Replaces the stored golden set with the given lines.

        Either all lines are stored or the previous content is left untouched.

        Args:
            lines: Serialized lines, without trailing newline.
        """
        ...
