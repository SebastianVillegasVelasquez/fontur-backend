from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from ragas import experiment
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.eval.schemas import EvalResult
from app.rag.schemas import PromptRequest
from app.rag.services import orchestrate_response


@experiment(EvalResult)
async def evaluate(
    row,
    index: "VectorStoreIndex",
    llm: InstructorBaseRagasLLM,
):
    request = PromptRequest(query=row["query"])
    answer, context = await orchestrate_response(
        request=request, index=index, return_nodes=True
    )

    context: list[str] = await _serialize_context(context)

    faithfulness = Faithfulness(llm=llm)
    context_recall = ContextRecall(llm=llm)
    context_precision = ContextPrecision(llm=llm)

    faith_result = await faithfulness.ascore(
        user_input=row["query"], response=answer, retrieved_contexts=context
    )
    # relevancy_result = await answer_relevancy.ascore(
    #     user_input=row["query"], response=answer
    # )

    precision_result = await context_precision.ascore(
        user_input=row["query"],
        retrieved_contexts=context,
        reference=row["reference"],
    )
    recall_result = await context_recall.ascore(
        user_input=row["query"],
        retrieved_contexts=context,
        reference=row["reference"],
    )

    return EvalResult(
        faithfulness=faith_result.value,
        answer_relevancy=None,
        context_precision=precision_result.value,
        context_recall=recall_result.value,
    )


async def _serialize_context(context: list[NodeWithScore]) -> list[str]:
    return [str(node.node) for node in context]
