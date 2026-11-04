class GoldenSetEvidenceException(Exception):
    """Base exceptions for golden set module"""


class EvidenceNotFoundError(GoldenSetEvidenceException):
    """"""


class EmptyEvidenceError(GoldenSetEvidenceException):
    """"""


class AmbiguousEvidenceError(GoldenSetEvidenceException):
    """"""
