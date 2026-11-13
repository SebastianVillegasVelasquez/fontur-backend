from typing import Any

from app.rag.evaluation.models.golden_entry import GoldenSetBuildIssue


class GoldenSetEvidenceException(Exception):
    """Base exceptions for golden set module"""


class EvidenceError(GoldenSetEvidenceException):
    """Base for every problem locating a piece of evidence."""


class EvidenceNotFoundError(EvidenceError):
    """"""


class EmptyEvidenceError(EvidenceError):
    """"""


class AmbiguousEvidenceError(EvidenceError):
    """"""


class EvidenceDocumentNotFoundError(EvidenceError):
    """The document cited by evidence was not provided."""


class DraftException(Exception):
    """Base exceptions for drafts models"""


class DraftLoadError(DraftException):
    """The draft could not be loaded from its source."""


class DraftValidationError(DraftException):
    def __init__(self, issues: list[Any]):
        self.issues = issues
        super().__init__("; ".join(str(i) for i in self.issues))


class GoldenSetBuildError(Exception):
    def __init__(self, issues: list[GoldenSetBuildIssue]):
        self.issues = issues
        message = "\n----------------------------------------\n".join(
            repr(i) for i in self.issues
        )
        super().__init__(f"\nGoldenSetBuild related errors found:\n{message}")


class DocumentNotFoundError(Exception):
    """The document is missing from the corpus or its id is not allowed."""


class GoldenSetStoreException(Exception):
    """Base exception for golden set stores."""


class GoldenSetStoreSaveLinesError:
    """The lines could not be saved."""
