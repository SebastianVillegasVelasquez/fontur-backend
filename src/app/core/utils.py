from pathlib import Path

"""System paths used throughout the application.

Paths are resolved relative to this file's location, so they remain
correct regardless of the working directory the process is started from.
"""

ROOT_DIR = Path(__file__).resolve().parent.parent
RAG_DIR = ROOT_DIR / "rag"
DATA_DIR = ROOT_DIR / "data"
ENV_PATH = ROOT_DIR / ".env"
MODELS_PATH = ROOT_DIR / "models" / "multilingual-e5-small"
RAG_EVALUATION_PATH = RAG_DIR / "evaluation"
DRAFT_PATH = RAG_EVALUATION_PATH / "data" / "draft.toml"
JSONL_PATH = RAG_EVALUATION_PATH / "data" / "golden_set.jsonl"
