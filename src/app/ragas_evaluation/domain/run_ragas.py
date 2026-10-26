import asyncio

from groq import AsyncGroq
from ragas import experiment
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.rag.domain.embedding import embed_query
from app.rag.domain.ports import AbstractDocumentRepository
from app.rag.domain.retriever import rerank_chunks, search_top_k_embeddings
from app.rag.domain.synthesis import generate_answer
from app.ragas_evaluation.presentation.schemas import EvalResult

_llm_semaphore = asyncio.Semaphore(1)
# An AsyncSession cannot run concurrent statements, and rows run concurrently.
_retrieval_lock = asyncio.Lock()


async def _scored_call(scorer, **kwargs):
    """Runs a single RAGAS metric scoring call under the shared semaphore.

    This wraps 'scorer.ascore' so that, regardless of how many rows
    'evaluate.arun' runs concurrently, only one LLM call reaches Groq at a
    time. This keeps token usage under the free tier's TPM rate limit.

    Args:
        scorer: A RAGAS metric instance (Faithfulness, ContextPrecision, etc).
        **kwargs: Arguments forwarded to 'scorer.ascore'.

    Returns:
        The metric score result.
    """
    async with _llm_semaphore:
        return await scorer.ascore(**kwargs)


@experiment(experiment_model=EvalResult)
async def evaluate(
    row,
    reranker: "CrossEncoder",
    embedding_model: "SentenceTransformer",
    repository: "AbstractDocumentRepository",
    llm: "InstructorBaseRagasLLM",
    rag_llm: "AsyncGroq",
    llm_model: str,
    top_k: int = 5,
    top_n: int = 3,
    similarity_cutoff: float | None = None,
) -> EvalResult:
    """Scores a single dataset row against the RAG pipeline.

    Runs the RAG pipeline for the row's query, serializes the retrieved
    context, and scores the answer with the Faithfulness, ContextPrecision and
    ContextRecall RAGAS metrics using the given judge LLM. 'ragas' injects
    'row' automatically when this is run through 'evaluate.arun'.

    Args:
        row: A single dataset entry with 'query' and 'reference'.
        reranker: Cross-encoder loaded once at startup.
        embedding_model: Model used to embed the query.
        repository: Store holding the embedded chunks.
        llm: RAGAS judge LLM.
        rag_llm: Groq client used by the RAG pipeline to synthesize the answer.
        llm_model: Groq model name used for the answer.
        top_k: Number of first-stage candidates fetched before reranking.
        top_n: Number of chunks to keep after reranking.
        similarity_cutoff: Optional minimum reranker score.

    Returns:
        The scores obtained for the row.
    """
    query_embedding = await asyncio.to_thread(
        embed_query, embedding_model=embedding_model, query=row["query"]
    )
    async with _retrieval_lock:
        candidates = await search_top_k_embeddings(
            query_embeddings=query_embedding, top_k=top_k, repository=repository
        )
    chunks = await asyncio.to_thread(
        rerank_chunks,
        chunks=candidates,
        query=row["query"],
        reranker=reranker,
        top_n=top_n,
        similarity_cutoff=similarity_cutoff,
    )
    answer: str = await generate_answer(
        llm=rag_llm, model=llm_model, query=row["query"], chunks=chunks
    )

    context: list[str] = [chunk.content for chunk in chunks]

    faithfulness = Faithfulness(llm=llm)
    context_recall = ContextRecall(llm=llm)
    context_precision = ContextPrecision(llm=llm)

    faithfulness_result = await _scored_call(
        faithfulness,
        user_input=row["query"],
        response=answer,
        retrieved_contexts=context,
    )
    precision_result = await _scored_call(
        context_precision,
        user_input=row["query"],
        retrieved_contexts=context,
        reference=row["reference"],
    )
    recall_result = await _scored_call(
        context_recall,
        user_input=row["query"],
        retrieved_contexts=context,
        reference=row["reference"],
    )

    return EvalResult(
        query="mock query",
        reference="mock reference",
        answer="mock answer",
        faithfulness=faithfulness_result.value,
        answer_relevancy=None,
        context_precision=precision_result.value,
        context_recall=recall_result.value,
    )
