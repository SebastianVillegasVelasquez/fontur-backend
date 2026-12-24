import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.domain.embedding import PASSAGE_PREFIX, embed_passages, embed_query
from app.rag.domain.models import DocumentChunk
from app.rag_ops.configurations import PRODUCTION, ChunkingConfiguration
from app.rag_ops.ingestion.indexer import BATCH_SIZE, split_document
from app.rag_ops.uploads.schemas import (
    ChunkItem,
    ChunkPreview,
    ChunkStats,
    ProbeResult,
    SimilarDocument,
)
from app.rag_ops.uploads.store import Draft

MIN_SIMILARITY = 0.3


def count_pages(path: Path) -> int | None:
    if path.suffix.lower() != ".pdf":
        return None
    with pdfplumber.open(path) as pdf:
        return len(pdf.pages)


async def find_similar(
    session: AsyncSession, chunks: Sequence[DocumentChunk]
) -> list[SimilarDocument]:
    """Finds indexed documents that already hold the same chunks."""
    contents = {chunk.content for chunk in chunks}
    model = PRODUCTION.model
    matches = func.count(model.content.distinct())
    rows = await session.execute(
        select(model.document_id, matches)
        .where(model.content.in_(contents))
        .group_by(model.document_id)
        .having(matches >= MIN_SIMILARITY * len(contents))
        .order_by(matches.desc())
        .limit(3)
    )
    return [
        SimilarDocument(document_id=row[0], similarity=row[1] / len(contents))
        for row in rows
    ]


def overlap_with_previous(chunks: Sequence[DocumentChunk], index: int) -> int:
    if index == 0:
        return 0
    previous, current = chunks[index - 1], chunks[index]
    end = previous.metadata["start_index"] + len(previous.content)
    return min(max(0, end - current.metadata["start_index"]), len(current.content))


def preview_chunks(
    draft: Draft,
    configuration: ChunkingConfiguration,
    embedding_model: SentenceTransformer,
    offset: int,
    limit: int,
) -> ChunkPreview:
    chunks = split_document(draft.document, configuration)
    encoded = embedding_model.tokenizer(
        [f"{PASSAGE_PREFIX}{chunk.content}" for chunk in chunks], verbose=False
    )
    tokens = [len(ids) for ids in encoded["input_ids"]]
    max_tokens = embedding_model.max_seq_length or max(tokens)
    return ChunkPreview(
        stats=ChunkStats(
            chunk_count=len(chunks),
            average_tokens=round(sum(tokens) / len(tokens)),
            min_tokens=min(tokens),
            max_tokens=max(tokens),
            truncated_count=sum(count > max_tokens for count in tokens),
        ),
        items=[
            ChunkItem(
                index=index,
                text=chunks[index].content,
                token_count=tokens[index],
                overlap_chars=overlap_with_previous(chunks, index),
                is_truncated=tokens[index] > max_tokens,
            )
            for index in range(offset, min(offset + limit, len(chunks)))
        ],
    )


def probe(
    draft: Draft,
    configuration: ChunkingConfiguration,
    embedding_model: SentenceTransformer,
    query: str,
    top_k: int,
) -> list[ProbeResult]:
    """Searches only the chunks of the draft, embedding them the first time."""
    chunks = split_document(draft.document, configuration)
    vectors = draft.load_vectors(configuration.id)
    if vectors is None:
        texts = [chunk.content for chunk in chunks]
        vectors = np.asarray(embed_passages(embedding_model, texts, BATCH_SIZE))
        draft.save_vectors(configuration.id, vectors)
    scores = vectors @ np.asarray(embed_query(embedding_model, query))
    return [
        ProbeResult(index=int(i), score=float(scores[i]), text=chunks[i].content)
        for i in np.argsort(-scores, kind="stable")[:top_k]
    ]


def publish_file(draft: Draft, destination: Path) -> None:
    """Copies the draft into the data directory, replacing the file at once."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Hidden files are ignored by the ingestion while the copy is in progress.
    partial = destination.with_name(f".{draft.id}.partial")
    try:
        shutil.copyfile(draft.path, partial)
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
