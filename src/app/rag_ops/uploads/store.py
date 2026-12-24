import shutil
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from app.rag.domain.models import RawDocument
from app.rag_ops.ingestion.source import DocumentSource

LIFETIME = timedelta(hours=24)
# Where the uploaded files end up inside the data directory.
UPLOADS_FOLDER = "ingesta/cargas"

_FORBIDDEN = set('<>:"/\\|?*')


def is_safe_filename(name: str) -> bool:
    """Accepts plain file names, valid in every system, that readers do not skip."""
    return (
        0 < len(name) <= 200
        and not name.startswith((".", "~$", " "))
        and all(char.isprintable() and char not in _FORBIDDEN for char in name)
    )


@dataclass(frozen=True, slots=True)
class Draft:
    """An uploaded file that is not part of the index yet."""

    id: uuid.UUID
    directory: Path
    path: Path

    @property
    def document_id(self) -> str:
        return f"{UPLOADS_FOLDER}/{self.path.name}"

    @property
    def expires_at(self) -> datetime:
        created = datetime.fromtimestamp(self.directory.stat().st_mtime, UTC)
        return created + LIFETIME

    @property
    def document(self) -> RawDocument:
        content = (self.directory / "content.txt").read_text(encoding="utf-8")
        return RawDocument(
            file_path=str(self.path),
            content=content,
            metadata={"document_id": self.document_id},
        )

    def load_vectors(self, configuration_id: str) -> np.ndarray | None:
        path = self.directory / "vectors" / f"{configuration_id}.npy"
        return np.load(path) if path.is_file() else None

    def save_vectors(self, configuration_id: str, vectors: np.ndarray) -> None:
        # The draft may be indexed or discarded while a slow search is running.
        with suppress(FileNotFoundError):
            np.save(self.directory / "vectors" / f"{configuration_id}.npy", vectors)


class DraftStore:
    """Keeps the drafts on disk, outside the data directory, for a day."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    def create(self, filename: str, content: bytes) -> Draft:
        """Stores a file and extracts its text once, because a PDF is slow to read.

        Raises:
            DocumentError: If the file has no readable text. Nothing is kept.
        """
        self._remove_expired()
        directory = self._base_dir / str(uuid.uuid4())
        files = directory / "file"
        files.mkdir(parents=True)
        # Created now: adding entries later would change the date of 'directory'.
        (directory / "vectors").mkdir()
        try:
            (files / filename).write_bytes(content)
            document = DocumentSource(files).read(filename)
            (directory / "content.txt").write_text(
                document.content, encoding="utf-8", newline=""
            )
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return self._load(directory)

    def get(self, draft_id: uuid.UUID) -> Draft | None:
        directory = self._base_dir / str(draft_id)
        if not (directory / "content.txt").is_file():
            return None
        draft = self._load(directory)
        return draft if draft.expires_at > datetime.now(UTC) else None

    def discard(self, draft: Draft) -> None:
        shutil.rmtree(draft.directory, ignore_errors=True)

    @staticmethod
    def _load(directory: Path) -> Draft:
        (path,) = (directory / "file").iterdir()
        return Draft(id=uuid.UUID(directory.name), directory=directory, path=path)

    def _remove_expired(self) -> None:
        if not self._base_dir.is_dir():
            return
        limit = (datetime.now(UTC) - LIFETIME).timestamp()
        for directory in self._base_dir.iterdir():
            if directory.stat().st_mtime < limit:
                shutil.rmtree(directory, ignore_errors=True)
