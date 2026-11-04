from app.rag.evaluation.domain.exceptions import (
    AmbiguousEvidenceError,
    EmptyEvidenceError,
    EvidenceNotFoundError,
)
from app.rag.evaluation.models import Span


def locate_evidence(
    document_id: str, document_content: str, text_to_locate: str
) -> Span:
    """Locates an evidence phrase inside a document and returns its span.

    Matching is exact (case, accents and whitespace sensitive) and the phrase is
    never stripped. The phrase must occur exactly once; overlapping occurrences
    count as separate matches.

    Args:
        document_id: Identifier of the document, used in the returned span and
            in error messages.
        document_content: Full text of the document to search in.
        text_to_locate: Evidence phrase to find.

    Returns:
        A Span with the document id and the character range [start, end).

    Raises:
        EmptyEvidenceError: If text_to_locate is empty or whitespace only.
        EvidenceNotFoundError: If the document is empty or the phrase is absent.
        AmbiguousEvidenceError: If the phrase occurs more than once.
    """
    _check_text_to_locate(text_to_locate=text_to_locate)
    if document_content.strip() == "":
        raise EvidenceNotFoundError(f"Document content is empty in {document_id}")

    start_index = document_content.find(text_to_locate)
    if start_index == -1:
        raise EvidenceNotFoundError(
            f"Evidence not found in {document_id}: {text_to_locate!r}"
        )

    # Search from start + 1 (not start + len) so overlapping matches are detected.
    if document_content.find(text_to_locate, start_index + 1) != -1:
        raise AmbiguousEvidenceError(
            f"Evidence appears more than once in {document_id}: {text_to_locate!r}"
        )

    return Span(
        document_id=document_id,
        start_index=start_index,
        end_index=start_index + len(text_to_locate),
    )


def _check_text_to_locate(text_to_locate: str):
    if text_to_locate.strip() == "":
        raise EmptyEvidenceError("The evidence is empty")
