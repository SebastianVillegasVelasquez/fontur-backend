from collections.abc import Mapping
from typing import Literal

MetricKey = Literal[
    "faithfulness", "answer_relevancy", "context_precision", "context_recall"
]
Gate = Literal["pass", "review", "fail"]

THRESHOLDS: dict[MetricKey, float] = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_precision": 0.75,
    "context_recall": 0.75,
}
# How far below its threshold a metric can be and still deserve a human look.
TOLERANCE = 0.05


def _margin(key: MetricKey, value: float) -> float:
    return round(value - THRESHOLDS[key], 6)


def passes(key: MetricKey, value: float) -> bool:
    return _margin(key, value) >= 0


def evaluate_gate(values: Mapping[MetricKey, float | None]) -> Gate | None:
    """Decides whether a configuration is good enough. None if a metric is missing."""
    margins = []
    for key in THRESHOLDS:
        value = values[key]
        if value is None:
            return None
        margins.append(_margin(key, value))
    if min(margins) >= 0:
        return "pass"
    return "review" if min(margins) >= -TOLERANCE else "fail"


def worst_margin(values: Mapping[MetricKey, float | None]) -> float:
    """Distance to the threshold of the worst metric, to sort the cases."""
    return min(
        (_margin(key, v) for key in THRESHOLDS if (v := values[key]) is not None),
        default=float("-inf"),
    )
