import pytest

from app.rag.domain.models import DocumentChunk
from app.rag_ops.ingestion.indexer import StoredChunk, compare_chunks

CHUNKS = [
    DocumentChunk(content="uno", metadata={"start_index": 0}),
    DocumentChunk(content="dos", metadata={"start_index": 5}),
]


def stored(*contents, model="e5"):
    return [StoredChunk(n * 5, text, model) for n, text in enumerate(contents)]


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        ([], "new"),
        (stored("uno", "dos"), "unchanged"),
        (stored("uno", "dos", model=None), "unchanged"),
        (stored("uno", "dos", model="other"), "modified"),
        (stored("uno", "DOS"), "modified"),
        (stored("uno"), "modified"),
        (stored("uno", "dos", "tres"), "modified"),
    ],
)
def test_the_change_is_found_by_comparing_the_chunks(index, expected):
    assert compare_chunks(CHUNKS, index, "e5") == expected
