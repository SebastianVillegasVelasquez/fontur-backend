from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.lab_evaluation.presentation.router import router as lab_router
from app.rag.evaluation.presentation.router import router as evaluation_router
from app.rag.presentation.router import router as rag_router
from app.rag_ops.problems import register_problem_handlers
from app.rag_ops.router import router as ops_router

PROTECTED = [
    ("GET", "/api/v1/ops/session"),
    ("GET", "/api/v1/ops/summary"),
    ("POST", "/api/v1/rag/ingest"),
    ("POST", "/api/v1/lab/ingest/strategies"),
    ("POST", "/api/v1/evaluation/"),
]


def client(key):
    app = FastAPI()
    for router in (ops_router, rag_router, lab_router, evaluation_router):
        app.include_router(router, prefix="/api/v1")
    register_problem_handlers(app)
    app.state.config = SimpleNamespace(OPS_API_KEY=key)
    app.state.async_engine = None
    app.state.embedding_model = None
    return TestClient(app)


@pytest.mark.parametrize(("method", "path"), PROTECTED)
@pytest.mark.parametrize("header", [None, "Bearer wrong", "Bearer ", "Basic secret"])
def test_a_missing_or_wrong_key_is_rejected(method, path, header):
    headers = {"Authorization": header} if header else {}
    response = client("secret").request(method, path, headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize(("method", "path"), PROTECTED)
@pytest.mark.parametrize("key", [None, ""])
@pytest.mark.parametrize("header", ["Bearer ", "Bearer any"])
def test_a_server_without_a_key_answers_as_if_it_were_wrong(method, path, key, header):
    def answer(configured):
        response = client(configured).request(
            method, path, headers={"Authorization": header}
        )
        return response.status_code, response.json(), response.headers

    assert answer(key)[0] == 401
    assert answer(key) == answer("secret")


def test_the_right_key_opens_the_console():
    headers = {"Authorization": "Bearer secret"}
    response = client("secret").get("/api/v1/ops/session", headers=headers)
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_errors_of_the_console_are_problem_documents():
    response = client("secret").get("/api/v1/ops/session")
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == {
        "type": "about:blank",
        "title": "Unauthorized",
        "status": 401,
        "detail": "Invalid operator key",
    }


def test_errors_of_the_other_routes_keep_their_format():
    response = client("secret").post("/api/v1/rag/ingest")
    assert response.json() == {"detail": "Invalid operator key"}
