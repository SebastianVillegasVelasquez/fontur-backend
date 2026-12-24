import json
import os
import subprocess
import sys

import pytest

from app.core.utils import ROOT_DIR

OPENAPI_PATH = ROOT_DIR.parent.parent / "openapi.json"

# Placeholders: building the schema needs a configuration, not real services.
SETTINGS = {
    "LLM_KEY": "test",
    "LLM_MODEL": "test",
    "EMBEDDING_MODEL": "test",
    "PGVECTOR_DATABASE": "test",
    "PGVECTOR_USER": "test",
    "PGVECTOR_PASSWORD": "test",
    "PGVECTOR_HOST": "test",
    "PGVECTOR_PORT": "5432",
    "PGVECTOR_TABLE_NAME": "test",
    "PGVECTOR_SCHEMA": "public",
}


def run_app_code(code: str, **settings: str) -> str:
    """Runs code in a new process, so the settings do not leak into other tests."""
    environment = os.environ | SETTINGS | settings
    environment |= {"PYTHONPATH": str(ROOT_DIR.parent), "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return completed.stdout


@pytest.fixture(scope="module")
def schema():
    code = "from app.core.export_openapi import render; print(render())"
    output = run_app_code(code)
    # Anything logged while importing comes before the document.
    return json.loads(output[output.index("{\n") :])


def test_the_committed_contract_is_up_to_date(schema):
    committed = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    assert schema == committed, "Run: python -m app.core.export_openapi"


def test_every_success_response_describes_its_body(schema):
    undocumented = [
        f"{method.upper()} {path}"
        for path, operations in schema["paths"].items()
        for method, operation in operations.items()
        for status, response in operation["responses"].items()
        if status.startswith("2")
        and not all(body["schema"] for body in response["content"].values())
    ]
    assert undocumented == []


@pytest.mark.parametrize("path", ["/api/v1/rag", "/api/v1/lab/evaluation"])
def test_streamed_answers_are_plain_text(schema, path):
    content = schema["paths"][path]["post"]["responses"]["200"]["content"]
    assert list(content) == ["text/plain"]


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [("true", "/api/v1/openapi.json /api/v1/docs"), ("false", "None None")],
)
def test_the_documentation_can_be_turned_off(enabled, expected):
    code = "from app.main import app; print(app.openapi_url, app.docs_url)"
    output = run_app_code(code, ENABLE_API_DOCS=enabled)
    assert output.strip().splitlines()[-1] == expected
