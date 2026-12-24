"""Runs scenarios against the real application, a real Postgres and fake models."""

import asyncio
from types import SimpleNamespace

import httpx

from app.core.config import get_config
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
