from app.rag.evaluation.domain.exceptions import (
    DocumentNotFoundError,
    GoldenSetBuildError,
)
from app.rag.evaluation.domain.golden_set import (
    build_golden_entry,
    entry_to_jsonl_line,
    parse_draft,
)
from app.rag.evaluation.models.draft import DraftQuestion
from app.rag.evaluation.ports.ports import Corpus, DraftSource, GoldenSetStore


class GenerateGoldenSetUseCase:
    """Builds the golden set from the draft questions and stores it."""

    __slots__ = ("corpus", "draft_source", "store")

    def __init__(
        self,
        corpus: Corpus,
        store: GoldenSetStore,
        draft_source: DraftSource,
    ):
        self.corpus = corpus
        self.store = store
        self.draft_source = draft_source

    def execute(self) -> int:
        """Generates the golden set and saves it.

        Returns:
            The number of entries saved.

        Raises:
            DraftLoadError: If the draft cannot be loaded.
            DraftValidationError: If the draft is invalid.
            GoldenSetBuildError: If any evidence cannot be located. Nothing is
                saved in that case.
        """
        draft = self.draft_source.load()
        parsed_draft: list[DraftQuestion] = parse_draft(draft)
        ids = self._extract_id_from_draft_question(parsed_draft)
        documents = self._read_documents_by_id(ids)
        lines = self._get_lines(parsed_draft=parsed_draft, documents=documents)
        self.store.save(lines)
        return len(lines)

    @staticmethod
    def _get_lines(parsed_draft, documents) -> list[str]:
        """Serializes every draft question into a JSONL line.

        Args:
            parsed_draft: Validated draft questions.
            documents: Maps each document id to its full text.

        Returns:
            One JSONL line per question, in draft order.

        Raises:
            GoldenSetBuildError: With the issues of all failing questions.
        """
        lines: list[str] = []
        issues: list = []
        # Collect issues from every question so the caller gets a single error
        # and nothing is saved if any question fails.
        for question in parsed_draft:
            try:
                entry = build_golden_entry(question, documents)
            except GoldenSetBuildError as e:
                issues.extend(e.issues)
                continue
            lines.append(entry_to_jsonl_line(entry))
        if issues:
            raise GoldenSetBuildError(issues=issues)
        return lines

    @staticmethod
    def _extract_id_from_draft_question(documents: list[DraftQuestion]) -> list[str]:
        """Returns the ids of every document cited as evidence."""
        return sorted(
            {id.document_id for document in documents for id in document.evidence}
        )

    def _read_documents_by_id(self, ids: list[str]) -> dict:
        """Reads each document once, skipping the ones the corpus lacks.

        Args:
            ids: Document ids to read.

        Returns:
            Maps each found document id to its text.
        """
        documents: dict = {}
        for id in ids:
            try:
                document_content = self.corpus.read(id)
                documents[id] = document_content
            except DocumentNotFoundError:
                # Left out on purpose: build_golden_entry reports it as an
                # EvidenceDocumentNotFoundError issue for the citing question.
                continue
        return documents
