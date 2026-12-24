import pytest

from app.rag.evaluation.adapters.jsonl_golden_set import (
    golden_set_version,
    load_golden_set,
)
from app.rag_ops.evaluations.gate import evaluate_gate, worst_margin

KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def scores(*values):
    return dict(zip(KEYS, values, strict=True))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((0.85, 0.80, 0.75, 0.75), "pass"),
        ((0.80, 0.80, 0.75, 0.75), "review"),
        ((0.79, 0.80, 0.75, 0.75), "fail"),
        ((1.0, 1.0, 1.0, 0.0), "fail"),
        ((1.0, 1.0, 1.0, None), None),
    ],
)
def test_the_worst_metric_decides_the_gate(values, expected):
    assert evaluate_gate(scores(*values)) == expected


def test_cases_without_scores_come_first():
    unscored = worst_margin(scores(None, None, None, None))
    assert unscored < worst_margin(scores(0.0, 1.0, 1.0, None))


def test_the_version_ignores_the_line_endings(tmp_path):
    unix, windows = tmp_path / "unix.jsonl", tmp_path / "windows.jsonl"
    unix.write_bytes(b"{}\n{}\n")
    windows.write_bytes(b"{}\r\n{}\r\n")
    assert golden_set_version(unix) == golden_set_version(windows)


def test_every_question_can_be_evaluated():
    assert all(entry.reference for entry in load_golden_set())
