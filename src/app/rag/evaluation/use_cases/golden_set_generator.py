import structlog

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

logger = structlog.get_logger()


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
        logger.info("generate_golden_set_starting")

        logger.info("loading_draft_questions")
        draft = self.draft_source.load()

        logger.info("parsing_draft_questions")
        parsed_draft: list[DraftQuestion] = parse_draft(draft)
        logger.info("draft_questions_parsed", total_questions=len(parsed_draft))

        logger.info("extracting_document_ids_from_questions")
        ids = self._extract_id_from_draft_question(parsed_draft)
        logger.info("document_ids_extracted", unique_document_ids=len(ids))

        logger.info("reading_documents_from_corpus", document_count=len(ids))
        documents = self._read_documents_by_id(ids)
        logger.info(
            "documents_read",
            documents_found=len(documents),
            documents_requested=len(ids),
        )

        logger.info("building_golden_entries")
        lines = self._get_lines(parsed_draft=parsed_draft, documents=documents)
        logger.info("golden_entries_built", total_entries=len(lines))

        logger.info("saving_golden_set_to_store")
        self.store.save(lines)
        logger.info("generate_golden_set_completed", entries_saved=len(lines))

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
        logger.info("starting_serialization", total_questions=len(parsed_draft))

        # Collect issues from every question so the caller gets a single error
        # and nothing is saved if any question fails.
        for idx, question in enumerate(parsed_draft, start=1):
            logger.debug(
                "processing_question", question_index=idx, total=len(parsed_draft)
            )
            try:
                entry = build_golden_entry(question, documents)
                logger.debug("golden_entry_created", question_index=idx)
            except GoldenSetBuildError as e:
                logger.warning(
                    "golden_entry_creation_failed",
                    question_index=idx,
                    issue_count=len(e.issues),
                )
                issues.extend(e.issues)
                continue

            jsonl_line = entry_to_jsonl_line(entry)
            lines.append(jsonl_line)
            logger.debug("entry_serialized_to_jsonl", question_index=idx)

        if issues:
            logger.error(
                "serialization_failed_with_issues",
                total_issues=len(issues),
                successful_entries=len(lines),
            )
            raise GoldenSetBuildError(issues=issues)

        logger.info("serialization_completed", total_entries=len(lines))
        return lines

    @staticmethod
    def _extract_id_from_draft_question(documents: list[DraftQuestion]) -> list[str]:
        """Returns the ids of every document cited as evidence."""
        logger.debug("extracting_ids", input_documents_count=len(documents))
        unique_ids = sorted(
            {id.document_id for document in documents for id in document.evidence}
        )
        logger.debug("ids_extraction_complete", unique_ids_found=len(unique_ids))
        return unique_ids

    def _read_documents_by_id(self, ids: list[str]) -> dict:
        """Reads each document once, skipping the ones the corpus lacks.

        Args:
            ids: Document ids to read.

        Returns:
            Maps each found document id to its text.
        """
        documents: dict = {}
        logger.debug("starting_document_read", document_ids_count=len(ids))

        not_found_count = 0
        for idx, id in enumerate(ids, start=1):
            logger.debug("reading_document", document_id=id, index=idx, total=len(ids))
            try:
                document_content = self.corpus.read(id)
                documents[id] = document_content
                logger.debug(
                    "document_read_success",
                    document_id=id,
                    content_length=len(document_content),
                )
            except DocumentNotFoundError:
                not_found_count += 1
                logger.debug("document_not_found_in_corpus", document_id=id, index=idx)
                # Left out on purpose: build_golden_entry reports it as an
                # EvidenceDocumentNotFoundError issue for the citing question.
                continue

        logger.info(
            "document_read_complete",
            documents_found=len(documents),
            documents_not_found=not_found_count,
            total_requested=len(ids),
        )
        return documents
