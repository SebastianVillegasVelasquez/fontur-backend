"""Runs scenarios against the real application, a real Postgres and fake models."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import numpy as np

from app.core.config import get_config
from app.rag_ops.ingestion.queue import IngestionQueue
from app.rag_ops.runner import JobRunner
from tests.database import engine_for

KEY = "operator-key-for-tests"


def run_ops(database, scenario, **state):
    """Runs 'scenario(client, app)' with an authenticated client."""
    from app.main import app

    async def run():
        engine = engine_for(database)
        values = {
            "async_engine": engine,
            "config": get_config().model_copy(update={"OPS_API_KEY": KEY}),
            "embedding_model": SimpleNamespace(),
            **state,
        }
        for name, value in values.items():
            setattr(app.state, name, value)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test/api/v1/ops",
                headers={"Authorization": f"Bearer {KEY}"},
            ) as client:
                return await scenario(client, app)
        finally:
            await engine.dispose()

    return asyncio.run(run())


class FakeEmbedder:
    """Counts the embedded passages, and can block or fail on demand."""

    def __init__(self, gate=None):
        self.embedded = 0
        self.gate = gate

    def encode(self, inputs, **_kwargs):
        if self.gate:
            self.gate.wait(timeout=20)
        if isinstance(inputs, str):
            return np.array([1.0] + [0.0] * 383)
        self.embedded += len(inputs)
        return np.array([[1.0] + [0.0] * 383 for _ in inputs])


@asynccontextmanager
async def running_jobs(app, *queues):
    """Runs the queued jobs while the block is active."""
    runner = JobRunner(app.state.async_engine, queues, poll_seconds=0.05)
    runner.start()
    try:
        yield runner
    finally:
        await runner.stop()


def ingestion_queue(app, source, embedder):
    return IngestionQueue(app.state.async_engine, source, embedder, "e5")


async def wait_for(client, path, *statuses):
    """Polls a job or run until it reaches one of the statuses."""
    for _ in range(400):
        job = (await client.get(path)).json()
        if job["status"] in statuses:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(f"{path} stayed as {job}")
