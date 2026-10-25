import numpy as np

from app.rag.domain.embedding import (
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    embed_passages,
    embed_query,
)
from app.rag.domain.ingestion import stream_embedded_batches
from app.rag.domain.models import RawDocument


class FakeEmbeddingModel:
    """Records the inputs it receives and returns constant 3-d vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str] | str] = []

    def encode(self, inputs, **_options):
        self.calls.append(inputs)
        count = len(inputs) if isinstance(inputs, list) else 1
        vectors = np.ones((count, 3))
        return vectors if isinstance(inputs, list) else vectors[0]


def _document(name: str, size: int) -> RawDocument:
    return RawDocument(
        file_path=name,
        content="word " * size,
        metadata={"document_id": name},
    )


def test_embed_passages_prefixes_only_the_model_input():
    model = FakeEmbeddingModel()

    embed_passages(model, ["hello"], batch_size=8)

    assert model.calls == [[f"{PASSAGE_PREFIX}hello"]]


def test_embed_query_uses_query_prefix():
    model = FakeEmbeddingModel()

    embed_query(model, "where?")

    assert model.calls == [f"{QUERY_PREFIX}where?"]


def test_batches_flush_the_last_incomplete_batch():
    model = FakeEmbeddingModel()
    docs = iter([_document("a.md", 400)])

    batches = list(
        stream_embedded_batches(raw_docs=docs, batch_size=4, embedding_model=model)
    )

    sizes = [len(batch) for batch in batches]
    assert all(size == 4 for size in sizes[:-1])
    assert 0 < sizes[-1] <= 4
    assert len(model.calls) == len(batches)


def test_chunks_keep_document_metadata_and_embeddings():
    model = FakeEmbeddingModel()
    docs = iter([_document("a.md", 100), _document("b.md", 100)])

    chunks = [
        chunk
        for batch in stream_embedded_batches(
            raw_docs=docs, batch_size=4, embedding_model=model
        )
        for chunk in batch
    ]

    assert {chunk.metadata["document_id"] for chunk in chunks} == {"a.md", "b.md"}
    assert all("start_index" in chunk.metadata for chunk in chunks)
    assert all(chunk.embeddings == [1.0, 1.0, 1.0] for chunk in chunks)
    assert all(not chunk.content.startswith(PASSAGE_PREFIX) for chunk in chunks)
