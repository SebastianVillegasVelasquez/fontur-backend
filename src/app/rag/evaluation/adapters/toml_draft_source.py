import tomllib

from app.rag.evaluation.domain.exceptions import DraftLoadError


class TOMLDraftSource:
    __slots__ = ("path",)

    def __init__(self, path: str):
        self.path = path

    def load(self) -> dict:
        """Loads the draft from the configured TOML file.

        Returns:
            The parsed TOML content.

        Raises:
            DraftLoadError: If the file cannot be read, is not valid UTF-8,
                or is not well-formed TOML. The original error is kept as
                the cause.
        """
        try:
            with open(self.path, "rb") as f:
                return tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            raise DraftLoadError(
                f"Could not load the TOML draft. File path: {self.path!s}. "
                f"Specific error: {e}"
            ) from e
