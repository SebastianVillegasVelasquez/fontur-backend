import asyncio

from groq import AsyncGroq
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from ragas import experiment
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from sentence_transformers import CrossEncoder

from app.rag.domain.retrieval import rerank_nodes, retrieve
from app.rag.domain.synthesis import generate_answer
from app.ragas_evaluation.presentation.schemas import EvalResult

_llm_semaphore = asyncio.Semaphore(1)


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
    index: "VectorStoreIndex",
    llm: "InstructorBaseRagasLLM",
    rag_llm: "AsyncGroq",
    llm_model: str,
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
        index: Vector index to retrieve from.
        llm: RAGAS judge LLM.
        rag_llm: Groq client used by the RAG pipeline to synthesize the answer.
        llm_model: Groq model name used for the answer.
        top_n: Number of nodes to keep after reranking.
        similarity_cutoff: Optional minimum score applied before reranking.

    Returns:
        The scores obtained for the row.
    """
    nodes = await retrieve(vector_index=index, query=row["query"])
    nodes = rerank_nodes(
        nodes=nodes,
        query=row["query"],
        reranker=reranker,
        top_n=top_n,
        similarity_cutoff=similarity_cutoff,
    )
    answer: str = await generate_answer(
        llm=rag_llm, model=llm_model, query=row["query"], nodes=nodes
    )

    context: list[str] = await _serialize_context(nodes)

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

    # return EvalResult(
    #     faithfulness=faith_result.value,
    #     answer_relevancy=None,
    #     context_precision=precision_result.value,
    #     context_recall=recall_result.value,
    #     query=row["query"],
    #     reference=row["reference"],
    #     answer=row["answer"],
    # )

    return EvalResult(
        query="mock query",
        reference="mock reference",
        answer="mock answer",
        faithfulness=faithfulness_result.value,
        answer_relevancy=None,
        context_precision=precision_result.value,
        context_recall=recall_result.value,
    )


async def _serialize_context(context: list[NodeWithScore]) -> list[str]:
    """Serializes retrieved nodes into plain text for RAGAS metrics.

    RAGAS metrics expect 'retrieved_contexts' as a list of strings, so each
    'NodeWithScore' is converted into its string representation.

    Args:
        context: Reranked nodes used to answer the query.

    Returns:
        One string per node, in the same order.
    """
    return [str(node.node) for node in context]
