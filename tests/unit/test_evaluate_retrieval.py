import asyncio

import numpy as np
import pytest

from app.rag.domain.models import DocumentChunk
from app.rag.evaluation.models.golden_entry import GoldenEntry, GoldenEntryEvidence
from app.rag.evaluation.use_cases.evaluate_retrieval import EvaluateRetrievalUseCase


def chunk(document_id, content):
    return DocumentChunk(
        content=content, metadata={"document_id": document_id, "start_index": 0}
    )


class FakeEmbedder:
    def encode(self, **_kwargs):
        return np.array([1.0])


class FakeReranker:
    """Scores the chunk whose content is 'evidence' the highest."""

    def predict(self, pairs):
        return [1.0 if content == "evidence" else 0.0 for _, content in pairs]


class FakeRepository:
    def __init__(self, chunks):
        self.chunks = chunks

    async def search_similar(self, limit, **_kwargs):
        return self.chunks[:limit]


ENTRY = GoldenEntry(
    id="q001",
    question="?",
    evidence=(GoldenEntryEvidence("a.md", 0, 8, "evidence"),),
)


def evaluate(chunks, entries=(ENTRY,), **kwargs):
    use_case = EvaluateRetrievalUseCase(
        FakeEmbedder(), FakeReranker(), FakeRepository(chunks), **kwargs
    )
    return asyncio.run(use_case.execute(entries))


def test_it_measures_each_stage_separately():
    report = evaluate([chunk("b.md", "other"), chunk("a.md", "evidence")])
    assert (report.retrieval.hit_at_1, report.retrieval.mrr) == (0.0, 0.5)
    assert (report.rerank.hit_at_1, report.rerank.mrr) == (1.0, 1.0)
    assert report.questions[0].retrieval_rank == 2
    assert report.questions[0].rerank_rank == 1


def test_the_same_text_in_another_document_is_not_a_hit():
    report = evaluate([chunk("b.md", "evidence")])
    assert report.retrieval.hit_at_k == 0.0
    assert report.questions[0].retrieval_rank is None


def test_a_cutoff_that_drops_everything_counts_as_a_miss():
    report = evaluate([chunk("a.md", "evidence")], similarity_cutoff=2.0)
    assert report.retrieval.hit_at_1 == 1.0
    assert report.rerank.hit_at_k == 0.0


def test_an_empty_golden_set_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        evaluate([], entries=())
