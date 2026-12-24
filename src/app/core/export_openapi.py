"""Writes the OpenAPI contract of the application to 'openapi.json'.

Run it after changing any endpoint:

    python -m app.core.export_openapi
"""

import json

from app.core.utils import ROOT_DIR
from app.main import app

OPENAPI_PATH = ROOT_DIR.parent.parent / "openapi.json"


def render() -> str:
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OPENAPI_PATH.write_text(render(), encoding="utf-8", newline="\n")
