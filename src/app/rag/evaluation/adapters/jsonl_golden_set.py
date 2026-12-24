import hashlib
from pathlib import Path

import orjson

from app.core.utils import JSONL_PATH
from app.rag.evaluation.models.golden_entry import GoldenEntry, GoldenEntryEvidence


def load_golden_set(path: Path = JSONL_PATH) -> list[GoldenEntry]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        data = orjson.loads(line)
        entries.append(
            GoldenEntry(
                id=data["id"],
                question=data["question"],
                evidence=tuple(GoldenEntryEvidence(**e) for e in data["evidence"]),
                reference=data.get("reference"),
            )
        )
    return entries


def golden_set_version(path: Path = JSONL_PATH) -> str:
    """Fingerprint of the golden set, the same whatever the line endings are."""
    text = path.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:12]
