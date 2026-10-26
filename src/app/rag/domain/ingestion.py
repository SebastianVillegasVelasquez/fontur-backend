import dataclasses
from collections.abc import Generator, Iterator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from sentence_transformers import SentenceTransformer

from app.rag.domain.embedding import embed_passages
from app.rag.domain.models import DocumentChunk, RawDocument

CHUNK_SIZE = 256
CHUNK_OVERLAP = 20


def stream_chunks_from_docs(
    raw_docs: Iterator[RawDocument],
    splitter: TextSplitter | None = None,
) -> Generator[DocumentChunk]:
    """Lazily splits raw documents into chunks.

    The metadata of each document is copied to all of its chunks by the
    splitter, which also adds 'start_index' (the chunk offset inside the
    original text).

    Args:
        raw_docs: Iterator of documents to split.
        splitter: Splitter that must be configured with 'add_start_index'.
            Defaults to the production recursive splitter.

    Yields:
        One DocumentChunk at a time, without embedding.
    """
    splitter = splitter or _build_text_splitter()

    for raw_doc in raw_docs:
        for split in _split_document(raw_doc=raw_doc, splitter=splitter):
            yield DocumentChunk(content=split.page_content, metadata=split.metadata)


def stream_embedded_batches(
    raw_docs: Iterator[RawDocument],
    batch_size: int,
    embedding_model: SentenceTransformer,
    splitter: TextSplitter | None = None,
) -> Generator[list[DocumentChunk]]:
    """Groups chunks into batches and embeds each batch with a single call.

    Memory usage is bounded by one batch. The last batch may be smaller than
    'batch_size'; it is flushed once the input is exhausted.

    Args:
        raw_docs: Iterator of documents to process.
        batch_size: Number of chunks embedded together.
        embedding_model: Loaded E5 model.
        splitter: Forwarded to 'stream_chunks_from_docs'.

    Yields:
        Lists of chunks with their 'embeddings' field filled in.
    """
    pending_chunks: list[DocumentChunk] = []

    for chunk in stream_chunks_from_docs(raw_docs=raw_docs, splitter=splitter):
        pending_chunks.append(chunk)
        if len(pending_chunks) == batch_size:
            yield _embed_batch(
                embedding_model=embedding_model,
                chunks=pending_chunks,
                batch_size=batch_size,
            )
            pending_chunks.clear()

    if pending_chunks:
        yield _embed_batch(
            embedding_model=embedding_model,
            chunks=pending_chunks,
            batch_size=batch_size,
        )


def _build_text_splitter() -> RecursiveCharacterTextSplitter:
    """Builds the splitter used for every document of an ingestion run."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )


def _split_document(raw_doc: RawDocument, splitter: TextSplitter) -> list[Document]:
    """Splits one document, propagating its metadata to every chunk.

    Args:
        raw_doc: Document to split.
        splitter: Splitter configured with the chunking strategy.

    Returns:
        LangChain documents carrying the chunk text and the inherited metadata.
    """
    return splitter.create_documents(
        [raw_doc.content],
        metadatas=[raw_doc.metadata],
    )


def _embed_batch(
    embedding_model: SentenceTransformer,
    chunks: list[DocumentChunk],
    batch_size: int,
) -> list[DocumentChunk]:
    """Embeds a batch of chunks without mutating the originals.

    Args:
        embedding_model: Loaded E5 model.
        chunks: Chunks to embed.
        batch_size: Number of texts the model processes per forward pass.

    Returns:
        New chunks, in the same order, with 'embeddings' filled in.
    """
    vectors = embed_passages(
        embedding_model=embedding_model,
        texts=[chunk.content for chunk in chunks],
        batch_size=batch_size,
    )

    return [
        dataclasses.replace(chunk, embeddings=vector)
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
