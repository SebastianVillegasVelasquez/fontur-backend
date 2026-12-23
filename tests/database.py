"""Throwaway Postgres databases for the integration and end-to-end tests."""

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import get_config
from app.core.utils import ROOT_DIR

REPOSITORY_DIR = ROOT_DIR.parent.parent


def engine_for(database: str, **kwargs) -> AsyncEngine:
    url = get_config().build_async_database_url.set(database=database)
    return create_async_engine(url, **kwargs)


def run_python(database: str, *arguments: str) -> str:
    """Runs a Python module against 'database' and returns its output."""
    environment = os.environ | {
        "PGVECTOR_DATABASE": database,
        "PYTHONPATH": str(ROOT_DIR.parent),
        "PYTHONIOENCODING": "utf-8",
    }
    completed = subprocess.run(
        [sys.executable, "-m", *arguments],
        cwd=REPOSITORY_DIR,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return completed.stdout


async def _execute(database: str, statement: str) -> None:
    engine = engine_for(database, isolation_level="AUTOCOMMIT")
    async with engine.connect() as connection:
        await connection.execute(text(statement))
    await engine.dispose()


@contextmanager
def temporary_database() -> Iterator[str]:
    """Creates a migrated database, and drops it on exit.

    It only ever drops the uniquely named database it created itself.
    """
    server_database = get_config().PGVECTOR_DATABASE
    name = f"fontur_test_{uuid.uuid4().hex[:12]}"
    asyncio.run(_execute(server_database, f'CREATE DATABASE "{name}"'))
    try:
        asyncio.run(_execute(name, "CREATE EXTENSION IF NOT EXISTS vector"))
        run_python(name, "alembic", "upgrade", "head")
        yield name
    finally:
        asyncio.run(_execute(server_database, f'DROP DATABASE "{name}" WITH (FORCE)'))
