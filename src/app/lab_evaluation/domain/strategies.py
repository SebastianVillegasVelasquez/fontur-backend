from collections.abc import Callable

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TextSplitter,
)

from app.core.exceptions import UnknownChunkingStrategyError

SENTENCE_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]


def _build_simple_splitter(chunk_size: int, chunk_overlap: int) -> TextSplitter:
    return CharacterTextSplitter(
        separator="\n\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def _build_sentence_splitter(chunk_size: int, chunk_overlap: int) -> TextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=SENTENCE_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def _build_recursive_splitter() -> TextSplitter:
    return RecursiveCharacterTextSplitter(add_start_index=True)


strategies: dict[str, Callable[..., TextSplitter]] = {
    "simple": _build_simple_splitter,
    "sentence": _build_sentence_splitter,
    "recursive": _build_recursive_splitter,
}

parameters = {
    "low": {"chunk_size": 512, "chunk_overlap": 100},
    "medium": {"chunk_size": 1024, "chunk_overlap": 200},
    "high": {"chunk_size": 2048, "chunk_overlap": 300},
}

# Strategies that ignore chunk_size/chunk_overlap and are ingested only once.
parameterless_strategies = frozenset({"recursive"})


def ensure_known_strategy(strategy_name: str) -> None:
    """Validates that 'strategy_name' exists in the 'strategies' mapping.

    Raises:
        UnknownChunkingStrategyError: If 'strategy_name' is not registered.
    """
    if strategy_name not in strategies:
        raise UnknownChunkingStrategyError(
            f"Unknown chunking strategy '{strategy_name}'. "
            f"Available strategies: {sorted(strategies.keys())}."
        )


def build_strategy_table_name(
    strategy_name: str, chunk_size: int | None, chunk_overlap: int | None
) -> str:
    """Builds the deterministic pgvector table name for a chunking strategy.

    Ingestion and evaluation must both use this function so a strategy picked
    at request time resolves to the table that was actually ingested.
    """
    if not chunk_size and not chunk_overlap:
        return f"strategy_{strategy_name}"

    return f"strategy_{strategy_name}_size_{chunk_size}_overlap_{chunk_overlap}"
