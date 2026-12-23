import asyncio
import math

from groq import AsyncGroq
from instructor import Mode, from_groq
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM, InstructorLLM
from ragas.llms.base import InstructorModelArgs
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from sentence_transformers import SentenceTransformer

from app.rag.domain.embedding import embed_query
from app.rag.evaluation.models.answer_scores import AnswerScores


class E5RagasEmbedding(BaseRagasEmbedding):
    """Lets RAGAS use the embedding model of the application."""

    def __init__(self, model: SentenceTransformer):
        super().__init__()
        self.model = model

    def embed_text(self, text: str, **_kwargs) -> list[float]:
        # Answer relevancy compares questions with questions, both are queries.
        return embed_query(embedding_model=self.model, query=text)

    async def aembed_text(self, text: str, **_kwargs) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


def build_judge_llm(api_key: str, model: str) -> InstructorBaseRagasLLM:
    """Builds the Groq judge, retrying patiently because of the rate limits."""
    client = from_groq(
        AsyncGroq(api_key=api_key, max_retries=10), mode=Mode.JSON_SCHEMA
    )
    return InstructorLLM(
        client=client,
        model=model,
        provider="groq",
        model_args=InstructorModelArgs(max_tokens=4096),
        reasoning_effort="low",
    )


class RagasAnswerJudge:
    """Scores an answer with the four RAGAS metrics, one call at a time."""

    def __init__(self, llm: InstructorBaseRagasLLM, embeddings: BaseRagasEmbedding):
        self.faithfulness = Faithfulness(llm=llm)
        self.answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
        self.context_precision = ContextPrecision(llm=llm)
        self.context_recall = ContextRecall(llm=llm)

    async def score(
        self, question: str, answer: str, contexts: list[str], reference: str
    ) -> AnswerScores:
        """Computes the metrics. A failing one is left as None with its error."""
        grounded = {"reference": reference, "retrieved_contexts": contexts}
        calls = {
            "faithfulness": (
                self.faithfulness,
                {"response": answer, "retrieved_contexts": contexts},
            ),
            "answer_relevancy": (self.answer_relevancy, {"response": answer}),
            "context_precision": (self.context_precision, grounded),
            "context_recall": (self.context_recall, grounded),
        }
        values: dict[str, float | None] = {}
        errors: list[str] = []
        for name, (metric, arguments) in calls.items():
            try:
                result = await metric.ascore(user_input=question, **arguments)
                value = float(result.value)
                values[name] = None if math.isnan(value) else value
                if values[name] is None:
                    errors.append(f"{name}: not a number")
            except Exception as error:
                values[name] = None
                errors.append(f"{name}: {type(error).__name__}: {error}"[:500])
        return AnswerScores(**values, error="\n".join(errors) or None)
