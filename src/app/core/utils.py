from pathlib import Path

"""System paths used throughout the application.

Paths are resolved relative to this file's location, so they remain
correct regardless of the working directory the process is started from.
"""

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAG_DIR = DATA_DIR / "rag"
ENV_PATH = ROOT_DIR / ".env"