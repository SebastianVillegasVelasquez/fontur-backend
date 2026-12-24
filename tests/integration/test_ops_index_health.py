"""Reconciliation against a real Postgres. Run it with RUN_INTEGRATION=1."""

import os

import pytest

from app.rag_ops.ingestion.queue import IngestionQueue
from app.rag_ops.ingestion.source import DocumentSource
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

ENDED = ("completed", "completed_with_errors", "failed", "cancelled")


async def reconcile(client):
    response = await client.post("/index-health/reconciliations")
    assert response.status_code == 202
    job = await wait_for(client, f"/ingestion-jobs/{response.json()['id']}", *ENDED)
    health = (await client.get("/index-health")).json()
    return job, health, {c["key"]: c["count"] for c in health["checks"]}


def test_the_reconciliation_finds_every_difference(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.md").write_text("Mismo texto", encoding="utf-8")

    async def scenario(client, app):
        before = (await client.get("/index-health")).json()
        source = DocumentSource(tmp_path)
        async with running_jobs(app, ingestion_queue(app, source, FakeEmbedder())):
            body = {"configuration_ids": ["recursive-256-20"]}
            job = (await client.post("/ingestion-jobs", json=body)).json()
            await wait_for(client, f"/ingestion-jobs/{job['id']}", *ENDED)
            clean = await reconcile(client)

            (tmp_path / "a.md").write_text("Texto nuevo", encoding="utf-8")
            (tmp_path / "b.md").unlink()
            (tmp_path / "d.md").write_text("Otro", encoding="utf-8")
            changed = await reconcile(client)

        other = IngestionQueue(app.state.async_engine, source, FakeEmbedder(), "other")
        async with running_jobs(app, other):
            other_model = await reconcile(client)
        summary = (await client.get("/summary")).json()
        return before, clean, changed, other_model, summary

    with temporary_database() as database:
        before, clean, changed, other_model, summary = run_ops(database, scenario)

    assert before == {"last_reconciled_at": None, "status": None, "checks": []}
    assert clean[0]["status"] == "completed"
    assert clean[2] == {
        "orphan_chunks": 0,
        "duplicate_chunks": 2,
        "stale_documents": 0,
        "unindexed_documents": 0,
        "embedding_model_mismatch": 0,
    }
    assert (changed[2]["orphan_chunks"], changed[2]["stale_documents"]) == (1, 1)
    assert changed[2]["unindexed_documents"] == 1
    assert other_model[2]["embedding_model_mismatch"] == 3
    assert other_model[1]["status"] == summary["index_health"] == "critical"
