import asyncio

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore
from llama_index.llms.groq import Groq
from ragas import experiment
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.rag.domain.retrieval import rerank_nodes
from app.rag.domain.services import (
    build_synthesizer,
    get_synthesizer_response,
    retrieve_documents,
)
from app.rag.presentation.schemas import PromptRequest
from app.ragas_evaluation.presentation.schemas import EvalResult

_llm_semaphore = asyncio.Semaphore(1)


async def _scored_call(scorer, **kwargs):
    """
    Runs a single RAGAS metric scoring call under the shared semaphore.

    This wraps 'scorer.ascore' so that, regardless of how many rows
    'evaluate.arun' runs concurrently, only one LLM call reaches Groq at a
    time, this keeps token usage under the free tier's TPM rate limit.

    :param scorer: A RAGAS metric instance (Faithfulness, ContextPrecision, ContextRecall, etc).
    :param kwargs: Arguments forwarded to 'scorer.ascore'.
    :return: The metric score result.
    """

    async with _llm_semaphore:
        return await scorer.ascore(**kwargs)


@experiment(experiment_model=EvalResult)
async def evaluate(
    row,
    reranker: "SentenceTransformerRerank",
    index: "VectorStoreIndex",
    llm: "InstructorBaseRagasLLM",
    rag_llm: "Groq",
    similarity_cutoff: float | None = None,
) -> EvalResult:
    """
    Scores a single dataset row against the RAG pipeline.

    This method will run the RAG pipeline for the row's query, serialize the
    retrieved context, and score the answer with the Faithfulness,
    ContextPrecision and ContextRecall RAGAS metrics using the given judge
    LLM, 'ragas' injects 'row' automatically when this is run through
    'evaluate.arun'.

    :param reranker: A reranker strategy.
    :param row: A single dataset entry with 'query' and 'reference'.
    :param index: VectorStoreIndex
    :param llm: InstructorBaseRagasLLM used as the RAGAS judge.
    :param rag_llm: LLM used by the RAG pipeline to synthesize the answer.
    :param similarity_cutoff: Optional minimum score applied before reranking.
    :return: EvalResult
    """

    request = PromptRequest(query=row["query"])
    nodes = await retrieve_documents(request=request, index=index)
    nodes = rerank_nodes(
        nodes=nodes,
        query=request.query,
        reranker=reranker,
        similarity_cutoff=similarity_cutoff,
    )
    synthesizer = await build_synthesizer(llm=rag_llm, use_streaming=False)
    answer = await get_synthesizer_response(
        synthesizer, request, nodes, use_streaming=False
    )

    context: list[str] = await _serialize_context(nodes)
    answer = str(answer.response)

    faithfulness = Faithfulness(llm=llm)
    context_recall = ContextRecall(llm=llm)
    context_precision = ContextPrecision(llm=llm)

    faith_result = await _scored_call(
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
        faithfulness=faith_result.value,
        answer_relevancy=None,
        context_precision=precision_result.value,
        context_recall=recall_result.value,
    )


async def _serialize_context(context: list[NodeWithScore]) -> list[str]:
    """
    Serializes retrieved nodes into plain text for RAGAS metrics.

    This converts each 'NodeWithScore' into its string representation, since
    RAGAS metrics expect 'retrieved_contexts' as a list of strings.

    :param context: list[NodeWithScore]
    :return: list[str]
    """

    return [str(node.node) for node in context]
