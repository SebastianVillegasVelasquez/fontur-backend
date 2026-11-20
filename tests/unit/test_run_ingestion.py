import asyncio
from pathlib import Path

from app.rag.scripts import run_ingestion
from tests.unit.test_streaming_ingest_pipeline import (
    _FakeRepository,
    _pipeline,
    build_file_readers,
)


def test_run_with_progress_reaches_100_percent(tmp_path: Path, capsys):
    (tmp_path / "a.md").write_text("one", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("two", encoding="utf-8")
    (tmp_path / "bad.docx").write_bytes(b"not a zip")
    pipeline = _pipeline(build_file_readers(tmp_path), _FakeRepository())

    summary = asyncio.run(run_ingestion.run_with_progress(pipeline))

    err = capsys.readouterr().err
    assert (summary.documents, summary.chunks) == (2, 2)
    assert "100%" in err
    assert "3/3 files" in err


def test_run_with_progress_handles_an_empty_directory(tmp_path: Path):
    pipeline = _pipeline(build_file_readers(tmp_path), _FakeRepository())

    summary = asyncio.run(run_ingestion.run_with_progress(pipeline))

    assert (summary.documents, summary.chunks) == (0, 0)
