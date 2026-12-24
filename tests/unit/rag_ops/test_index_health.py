import pytest

from app.rag_ops.index_health.service import evaluate
from app.rag_ops.models import IndexHealthSnapshot

HEALTHY = {
    "total_chunks": 1000,
    "orphan_chunks": 0,
    "duplicate_chunks": 0,
    "stale_documents": 0,
    "unindexed_documents": 0,
    "embedding_model_mismatch": 0,
}


@pytest.mark.parametrize(
    ("key", "count", "expected"),
    [
        ("orphan_chunks", 1, "warning"),
        ("stale_documents", 1, "warning"),
        ("unindexed_documents", 1, "warning"),
        ("embedding_model_mismatch", 1, "critical"),
        ("duplicate_chunks", 50, "ok"),
        ("duplicate_chunks", 51, "warning"),
        ("duplicate_chunks", 201, "critical"),
    ],
)
def test_each_check_has_its_threshold(key, count, expected):
    checks = evaluate(IndexHealthSnapshot(**{**HEALTHY, key: count}))
    assert {c.key: c.status for c in checks if c.status != "ok" or c.key == key} == {
        key: expected
    }


def test_an_empty_index_has_no_duplicates():
    checks = evaluate(IndexHealthSnapshot(**{**HEALTHY, "total_chunks": 0}))
    assert {check.status for check in checks} == {"ok"}
