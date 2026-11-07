from collections.abc import Mapping
from tomllib import TOMLDecodeError
from typing import Any

from pydantic import ValidationError

from app.rag.evaluation.domain.exceptions import (
    AmbiguousEvidenceError,
    DraftException,
    DraftValidationError,
    EmptyEvidenceError,
    EvidenceDocumentNotFoundError,
    EvidenceError,
    EvidenceNotFoundError,
    GoldenSetBuildError,
    GoldenSetBuildIssue,
)
from app.rag.evaluation.models import Span
from app.rag.evaluation.models.draft import DraftEvidence, DraftQuestion
from app.rag.evaluation.models.golden_entry import GoldenEntry, GoldenEntryEvidence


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


def read_draft_file() -> dict[str, Any]:
    """Reads the draft TOML file located at DRAFT_PATH.

    The content is returned as-is, without validation; use `parse_draft` to
    validate it.

    Returns:
        The parsed TOML content as a dict, or None if the file has invalid TOML
        syntax (the error is printed instead of raised).

    Raises:
        FileNotFoundError: If the draft file does not exist.
    """
    import tomllib

    from app.core.utils import DRAFT_PATH

    try:
        with open(str(DRAFT_PATH), "rb") as f:
            return tomllib.load(f)

    except TOMLDecodeError as e:
        print(
            "Error trying to read TOML file. \n"
            f"File path: {DRAFT_PATH!s}"
            f"Specific error: {e}"
        )


def parse_draft(data: dict) -> list[DraftQuestion]:
    """Validates the raw draft data and converts it into draft questions.

    Every question is validated independently, so all problems are collected and
    reported together instead of stopping at the first one. Besides the model
    rules, ids must be unique across the whole draft.

    Args:
        data: Raw dict as returned by `tomllib`, expected to hold a "questions"
            list.

    Returns:
        The validated questions, in the same order as in the draft.

    Raises:
        DraftValidationError: If "questions" is not a list, or if any question
            is invalid or repeats an id. Its `issues` attribute holds one
            message per problem, prefixed with the question id (or its
            position when the id is missing or invalid).
    """
    questions = data.get("questions")
    if not isinstance(questions, list):
        raise DraftValidationError(["Questions field must be a list type."])

    issues: list[str] = []
    parsed: list[DraftQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(questions, start=1):
        label = _label(raw, index)
        try:
            draft_question = DraftQuestion.model_validate(raw)
        except ValidationError as e:
            for err in e.errors():
                field = ".".join(str(p) for p in err["loc"])
                issues.append(f"{label}: {field}: {err['msg']}")
            continue

        if draft_question.id in seen_ids:
            issues.append(f"{label}: id: duplicate id")
            continue

        seen_ids.add(draft_question.id)
        parsed.append(draft_question)

    if issues:
        raise DraftValidationError(issues=issues)
    return parsed


def _label(raw, index: int) -> str:
    """Returns the question id for messages, or its 1-based position if unusable."""
    if isinstance(raw, dict) and isinstance(raw.get("id"), str) and raw["id"].strip():
        return raw["id"]
    return f"question #{index}"


def build_golden_entry(
    draft: DraftQuestion, documents: Mapping[str, str]
) -> GoldenEntry:
    """Converts one draft question into a golden entry with located evidence.

    Each evidence is located independently, so every problem in the question is
    reported together instead of stopping at the first one.

    Args:
        draft: A validated draft question.
        documents: Maps each document id to its full text. It may contain
            documents that the question does not cite.

    Returns:
        The golden entry, with its evidence in the same order as the draft.

    Raises:
        DraftException: If the question has no evidence.
        GoldenSetBuildError: If any evidence cannot be located. Each issue
            names the question, the evidence number (from 1) and the original
            error type and message.
    """
    if not draft.evidence:
        raise DraftException(f"There is no evidence for the question {draft.id}")
    located: list[GoldenEntryEvidence] = []
    issues: list[GoldenSetBuildIssue] = []

    for number, evidence in enumerate(draft.evidence, start=1):
        try:
            located.append(_build_golden_evidence(evidence, documents))
        except EvidenceError as e:
            issues.append(
                GoldenSetBuildIssue(
                    location=f"{draft.id}, evidence #{number}",
                    error_type=type(e).__name__,
                    message=str(e),
                )
            )

    if issues:
        raise GoldenSetBuildError(issues=issues)

    return GoldenEntry(id=draft.id, question=draft.question, evidence=tuple(located))


def _build_golden_evidence(
    evidence: DraftEvidence, documents: Mapping[str, str]
) -> GoldenEntryEvidence:
    """Locates one draft evidence and pairs its span with its own text."""
    if evidence.document_id not in documents:
        raise EvidenceDocumentNotFoundError(
            f"Document not provided: {evidence.document_id}"
        )

    span = locate_evidence(
        document_id=evidence.document_id,
        document_content=documents[evidence.document_id],
        text_to_locate=evidence.text,
    )
    return GoldenEntryEvidence(
        document_id=span.document_id,
        start_index=span.start_index,
        end_index=span.end_index,
        text=evidence.text,
    )
