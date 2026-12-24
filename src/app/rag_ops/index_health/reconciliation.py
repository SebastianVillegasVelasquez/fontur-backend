import asyncio

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag_ops.configurations import PRODUCTION
from app.rag_ops.ingestion.indexer import (
    MODEL_KEY,
    compare_chunks,
    load_stored_chunks,
    split_document,
)
from app.rag_ops.ingestion.source import DocumentError, DocumentSource
from app.rag_ops.models import IndexHealthSnapshot
from app.rag_ops.runner import JobError


async def reconcile(
    session: AsyncSession, source: DocumentSource, model_name: str
) -> IndexHealthSnapshot:
    """Compares the production index with the documents of the directory.

    It only reads. Files that cannot be read are left out: the ingestion is what
    reports them.

    Raises:
        JobError: If the directory has no documents, because every chunk would
            be reported as orphan.
    """
    documents, _ = await asyncio.to_thread(source.list_documents)
    if not documents:
        raise JobError("empty_source", "The data directory has no documents")

    changes = {"new": 0, "modified": 0, "unchanged": 0}
    for document_id in documents:
        try:
            document = await asyncio.to_thread(source.read, document_id)
        except DocumentError:
            continue
        chunks = await asyncio.to_thread(split_document, document, PRODUCTION)
        stored = await load_stored_chunks(session, PRODUCTION, document_id)
        changes[compare_chunks(chunks, stored, model_name)] += 1

    model = PRODUCTION.model
    recorded_model = model.metadata_[MODEL_KEY].as_string()
    total, distinct, orphans, mismatches = (
        await session.execute(
            select(
                func.count(),
                func.count(func.md5(model.content).distinct()),
                func.count().filter(model.document_id.not_in(documents)),
                func.count().filter(recorded_model != model_name),
            )
        )
    ).one()
    return IndexHealthSnapshot(
        total_chunks=total,
        orphan_chunks=orphans,
        duplicate_chunks=total - distinct,
        stale_documents=changes["modified"],
        unindexed_documents=changes["new"],
        embedding_model_mismatch=mismatches,
    )
