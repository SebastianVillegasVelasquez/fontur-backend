"""Ingestion jobs against a real Postgres. Run it with RUN_INTEGRATION=1."""

import os
import threading

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.domain.models import DocumentChunkORM
from app.rag_ops.ingestion.source import DocumentSource
from app.rag_ops.models import IngestionJob
from tests.database import temporary_database
from tests.integration.ops_support import (
    FakeEmbedder,
    ingestion_queue,
    run_ops,
    running_jobs,
    wait_for,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"
)

PRODUCTION = "recursive-256-20"
ENDED = ("completed", "completed_with_errors", "failed", "cancelled")


@pytest.fixture(scope="module")
def shared_database():
    with temporary_database() as name:
        yield name


@pytest.fixture
def database(shared_database):
    async def clean(_client, app):
        async with app.state.async_engine.begin() as connection:
            await connection.execute(
                text("truncate document_chunks, ingestion_jobs cascade")
            )

    run_ops(shared_database, clean)
    return shared_database


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "a.md").write_text("Primer documento", encoding="utf-8")
    (tmp_path / "b.md").write_text("Segundo documento", encoding="utf-8")
    return tmp_path


async def ingest(client, configurations=(PRODUCTION,), **body):
    response = await client.post(
        "/ingestion-jobs", json={"configuration_ids": list(configurations), **body}
    )
    assert response.status_code == 202, response.text
    return f"/ingestion-jobs/{response.json()['id']}"


async def stored(app):
    async with AsyncSession(app.state.async_engine) as session:
        rows = await session.execute(
            select(DocumentChunkORM.document_id, DocumentChunkORM.content).order_by(
                DocumentChunkORM.document_id
            )
        )
        return [tuple(row) for row in rows]


def test_only_what_changed_is_embedded_again(database, folder):
    embedder = FakeEmbedder()

    async def scenario(client, app):
        queue = ingestion_queue(app, DocumentSource(folder), embedder)
        async with running_jobs(app, queue):
            first = await wait_for(client, await ingest(client), *ENDED)
            after_first = embedder.embedded
            (folder / "a.md").write_text("Texto corregido", encoding="utf-8")
            (folder / "b.md").unlink()
            (folder / "c.md").write_text("Tercer documento", encoding="utf-8")
            second = await wait_for(client, await ingest(client), *ENDED)
            kept = await stored(app)
            third_path = await ingest(client, delete_missing=True)
            third = await wait_for(client, third_path, *ENDED)
            return first, after_first, second, kept, third, await stored(app)

    first, after_first, second, kept, third, final = run_ops(database, scenario)

    assert (first["status"], first["counts"]["new"], after_first) == ("completed", 2, 2)
    counts = second["counts"]
    assert (counts["modified"], counts["new"], counts["deleted"]) == (1, 1, 1)
    assert kept == [
        ("a.md", "Texto corregido"),
        ("b.md", "Segundo documento"),
        ("c.md", "Tercer documento"),
    ]
    assert third["counts"]["unchanged"] == 2
    assert embedder.embedded == 4
    assert [document for document, _ in final] == ["a.md", "c.md"]


def test_a_broken_file_does_not_stop_the_job_and_can_be_retried(database, folder):
    (folder / "roto.pdf").write_bytes(b"not a pdf")
    (folder / "hoja.xlsx").write_bytes(b"x")

    async def scenario(client, app):
        queue = ingestion_queue(app, DocumentSource(folder), FakeEmbedder())
        async with running_jobs(app, queue):
            path = await ingest(client, [PRODUCTION, "simple-512-30"])
            job = await wait_for(client, path, *ENDED)
            failed = await client.get(f"{path}/documents", params={"status": "failed"})
            (folder / "roto.pdf").unlink()
            (folder / "roto.pdf").write_bytes(b"still not a pdf")
            again = (await client.post(f"{path}/retry")).status_code
            retried = await wait_for(client, path, *ENDED)
            documents = await client.get(
                f"{path}/documents", params={"status": "failed"}
            )
            return job, failed.json(), again, retried, documents.json()

    job, failed, again, retried, documents = run_ops(database, scenario)

    assert job["status"] == "completed_with_errors"
    assert job["counts"] == {
        "total": 8,
        "pending": 0,
        "failed": 2,
        "skipped": 2,
        "new": 4,
        "modified": 0,
        "unchanged": 0,
        "deleted": 0,
    }
    assert failed["total"] == 2
    assert {item["error_code"] for item in failed["items"]} == {"unreadable"}
    assert (again, retried["status"]) == (202, "completed_with_errors")
    assert [item["attempts"] for item in documents["items"]] == [2, 2]


def test_an_empty_directory_never_empties_the_index(database, folder, tmp_path):
    async def scenario(client, app):
        queue = ingestion_queue(app, DocumentSource(folder), FakeEmbedder())
        async with running_jobs(app, queue):
            await wait_for(client, await ingest(client), *ENDED)
        missing = DocumentSource(tmp_path / "not-mounted")
        async with running_jobs(app, ingestion_queue(app, missing, FakeEmbedder())):
            path = await ingest(client, delete_missing=True)
            return await wait_for(client, path, *ENDED), await stored(app)

    job, chunks = run_ops(database, scenario)
    assert (job["status"], job["error_code"]) == ("failed", "empty_source")
    assert len(chunks) == 2


def test_a_running_job_is_cancelled_and_blocks_another(database, folder):
    gate = threading.Event()

    async def scenario(client, app):
        queue = ingestion_queue(app, DocumentSource(folder), FakeEmbedder(gate))
        async with running_jobs(app, queue):
            path = await ingest(client)
            await wait_for(client, path, "running")
            body = {"configuration_ids": [PRODUCTION]}
            conflict = await client.post("/ingestion-jobs", json=body)
            cancel = await client.post(f"{path}/cancel")
            job = await wait_for(client, path, *ENDED)
            gate.set()
            finished = await client.post(f"{path}/cancel")
            return conflict, cancel, job, finished, await stored(app)

    conflict, cancel, job, finished, chunks = run_ops(database, scenario)
    assert (conflict.status_code, cancel.status_code) == (409, 202)
    assert (job["status"], job["counts"]["skipped"]) == ("cancelled", 2)
    assert finished.status_code == 409
    assert chunks == []


def test_a_queued_job_is_cancelled_at_once(database):
    async def scenario(client, _app):
        path = await ingest(client)
        return (await client.post(f"{path}/cancel")).json()

    assert run_ops(database, scenario)["status"] == "cancelled"


def test_a_job_interrupted_by_a_restart_fails_and_is_resumed(database, folder):
    async def scenario(client, app):
        path = await ingest(client)
        async with AsyncSession(app.state.async_engine) as session:
            await session.execute(
                update(IngestionJob).values(status="running", started_at=func.now())
            )
            await session.commit()
        queue = ingestion_queue(app, DocumentSource(folder), FakeEmbedder())
        async with running_jobs(app, queue):
            interrupted = await wait_for(client, path, *ENDED)
            await client.post(f"{path}/retry")
            return interrupted, await wait_for(client, path, "completed")

    interrupted, resumed = run_ops(database, scenario)
    assert (interrupted["status"], interrupted["error_code"]) == (
        "failed",
        "interrupted",
    )
    assert resumed["counts"]["new"] == 2
    assert resumed["error_code"] is None


def test_two_runners_never_run_the_same_job(database, folder):
    embedder = FakeEmbedder()

    async def scenario(client, app):
        queues = [
            ingestion_queue(app, DocumentSource(folder), embedder) for _ in range(2)
        ]
        async with running_jobs(app, queues[0]), running_jobs(app, queues[1]):
            path = await ingest(client)
            await wait_for(client, path, *ENDED)
            async with AsyncSession(app.state.async_engine) as session:
                return await session.scalar(
                    select(func.count()).select_from(DocumentChunkORM)
                )

    assert run_ops(database, scenario) == 2
    assert embedder.embedded == 2


def test_the_history_is_paginated(database):
    async def scenario(client, _app):
        for _ in range(3):
            await client.post(f"{await ingest(client)}/cancel")
        first = (await client.get("/ingestion-jobs", params={"limit": 2})).json()
        cursor = first["next_cursor"]
        params = {"limit": 2, "cursor": cursor}
        return first, (await client.get("/ingestion-jobs", params=params)).json()

    first, second = run_ops(database, scenario)
    assert (len(first["items"]), len(second["items"])) == (2, 1)
    assert second["next_cursor"] is None


@pytest.mark.parametrize("configurations", [[], ["nope"]])
def test_invalid_configurations_are_rejected(database, configurations):
    async def scenario(client, _app):
        body = {"configuration_ids": configurations}
        return (await client.post("/ingestion-jobs", json=body)).status_code

    assert run_ops(database, scenario) == 422
