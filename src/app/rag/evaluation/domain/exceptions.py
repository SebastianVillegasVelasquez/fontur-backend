from typing import Any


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
    """The document cited by an evidence was not provided."""


class DraftException(Exception):
    """Base exceptions for drafts models"""


class DraftValidationError(DraftException):
    def __init__(self, issues: list[Any]):
        self.issues = issues
        super().__init__("; ".join(str(i) for i in self.issues))
