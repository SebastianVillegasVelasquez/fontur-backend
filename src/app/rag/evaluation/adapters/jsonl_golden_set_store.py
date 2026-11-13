import os
import tempfile
from collections.abc import Sequence
from pathlib import Path


class JsonlGoldenSetStore:
    """Golden set store that writes a JSONL file atomically."""

    __slots__ = "path"

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = path

    def save(self, lines: Sequence[str]) -> None:
        """Replaces the file content with the given lines.

        The lines are written to a temporary file that then replaces the target,
        so a failure leaves the previous content untouched.

        Args:
            lines: Serialized lines, without trailing newline.
        """
        parent_dir = Path(self.path).parent

        fd, tmp_path = tempfile.mkstemp(dir=parent_dir, suffix=".tmp")
        try:
            # newline="\n" disables Windows' "\n" -> "\r\n" translation in text mode.
            with os.fdopen(
                fd, mode="w", encoding="utf-8", newline="\n", buffering=1024 * 1024
            ) as f:
                f.writelines(line + "\n" for line in lines)
                f.flush()
                os.fsync(f.fileno())

            os.replace(tmp_path, self.path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
