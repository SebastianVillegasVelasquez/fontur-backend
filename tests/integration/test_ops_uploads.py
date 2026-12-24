"""Single uploads against a real Postgres. Run it with RUN_INTEGRATION=1."""

import os

import numpy as np
import pytest

from app.rag_ops.ingestion.source import DocumentSource
from app.rag_ops.uploads import router as uploads
from app.rag_ops.uploads.store import DraftStore
from tests.database import temporary_database
from tests.integration.ops_support import (
    ingestion_queue,
    run_ops,
    running_jobs,
    wait_for,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"
)

PRODUCTION = "recursive-256-20"
TEXT = "\n\n".join(f"Párrafo {n} " + "palabra " * 25 for n in range(4))


class WordEmbedder:
    """Two texts are close when both mention 'Párrafo 2'."""

    max_seq_length = 20

    def tokenizer(self, texts, **_kwargs):
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, inputs, **_kwargs):
        texts = [inputs] if isinstance(inputs, str) else inputs
        vectors = np.zeros((len(texts), 384))
        for row, text in enumerate(texts):
            vectors[row, 0 if "Párrafo 2" in text else 1] = 1.0
        return vectors[0] if isinstance(inputs, str) else vectors


@pytest.fixture(scope="module")
def database():
    with temporary_database() as name:
        yield name


def run(database, scenario, tmp_path):
    state = {
        "document_source": DocumentSource(tmp_path / "data"),
        "draft_store": DraftStore(tmp_path / "drafts"),
        "embedding_model": WordEmbedder(),
    }
    return run_ops(database, scenario, **state)


async def upload(client, name="guia.md", content=TEXT):
    data = content if isinstance(content, bytes) else content.encode()
    return await client.post("/uploads", files={"file": (name, data)})


def test_a_document_goes_from_draft_to_index(database, tmp_path):
    async def scenario(client, app):
        draft = (await upload(client)).json()
        path = f"/uploads/{draft['id']}"
        chunks = (
            await client.get(
                f"{path}/chunks", params={"configuration_id": PRODUCTION, "limit": 2}
            )
        ).json()
        body = {"configuration_id": PRODUCTION, "query": "Párrafo 2", "top_k": 1}
        probe = (await client.post(f"{path}/probe", json=body)).json()
        nothing_yet = list((tmp_path / "data").glob("**/*"))

        body = {"configuration_ids": [PRODUCTION]}
        queue = ingestion_queue(
            app, app.state.document_source, app.state.embedding_model
        )
        async with running_jobs(app, queue):
            job = (await client.post(f"{path}/commit", json=body)).json()
            done = await wait_for(
                client, f"/ingestion-jobs/{job['id']}", "completed", "failed"
            )
        gone = (await client.get(path + "/chunks?configuration_id=x")).status_code

        second = (await upload(client)).json()
        path = f"/uploads/{second['id']}"
        conflict = (await client.post(f"{path}/commit", json=body)).status_code
        body["replace"] = True
        replaced = (await client.post(f"{path}/commit", json=body)).status_code
        return (
            draft,
            chunks,
            probe,
            nothing_yet,
            done,
            gone,
            second,
            conflict,
            replaced,
        )

    draft, chunks, probe, nothing_yet, done, gone, second, conflict, replaced = run(
        database, scenario, tmp_path
    )

    assert (draft["replaces_existing"], draft["similar_documents"]) == (False, [])
    assert chunks["stats"]["chunk_count"] == 4
    assert len(chunks["items"]) == 2
    assert chunks["stats"]["truncated_count"] == 4
    assert probe[0]["index"] == 2
    assert probe[0]["score"] == pytest.approx(1)
    assert nothing_yet == []
    assert (done["kind"], done["document_id"]) == ("single", "ingesta/cargas/guia.md")
    assert (done["status"], done["counts"]["new"]) == ("completed", 1)
    assert gone in (404, 422)
    assert second["replaces_existing"] is True
    assert second["similar_documents"] == [
        {"document_id": "ingesta/cargas/guia.md", "similarity": 1.0}
    ]
    assert (conflict, replaced) == (409, 202)


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("hoja.xlsx", b"x", 415),
        ("vacio.md", b" ", 422),
        ("roto.pdf", b"not a pdf", 422),
        (".oculto.md", b"hola", 422),
    ],
)
def test_unusable_files_are_rejected(database, tmp_path, name, content, status):
    async def scenario(client, _app):
        return await upload(client, name, content)

    response = run(database, scenario, tmp_path)
    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"


def test_a_large_file_is_rejected(database, tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_BYTES", 10)

    async def scenario(client, _app):
        return (await upload(client)).status_code

    assert run(database, scenario, tmp_path) == 413


def test_a_discarded_draft_is_gone(database, tmp_path):
    async def scenario(client, _app):
        draft = (await upload(client)).json()
        path = f"/uploads/{draft['id']}"
        return [(await client.delete(path)).status_code for _ in range(2)]

    assert run(database, scenario, tmp_path) == [200, 404]
