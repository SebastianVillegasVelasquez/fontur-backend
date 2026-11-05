from typing import Any


class GoldenSetEvidenceException(Exception):
    """Base exceptions for golden set module"""


class EvidenceNotFoundError(GoldenSetEvidenceException):
    """"""


class EmptyEvidenceError(GoldenSetEvidenceException):
    """"""


class AmbiguousEvidenceError(GoldenSetEvidenceException):
    """"""


class DraftException(Exception):
    """Base exceptions for drafts models"""


class DraftValidationError(DraftException):
    def __init__(self, issues):
        self.issues: list[Any] = issues
        super().__init__("; ".join(str(i) for i in self.issues))
