from typing import Any

import structlog
from groq import AsyncGroq
from instructor import Mode
from ragas import Experiment
from ragas.dataset import Dataset
from ragas.llms import InstructorBaseRagasLLM
from ragas.llms.base import InstructorModelArgs
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import _ProjectConfig
from app.rag.adapters.sqlalchemy_adapter import SQLAlchemyRepository
from app.rag.domain.ports import AbstractDocumentRepository
from app.ragas_evaluation.domain.llm_wrapper import LlmWrapper
from app.ragas_evaluation.domain.models import EvaluationRun
from app.ragas_evaluation.domain.run_ragas import evaluate

logger = structlog.get_logger()


def load_dataset() -> "Dataset":
    """Builds the sample dataset used to exercise the RAG pipeline.

    Creates a fixed, in-memory 'ragas' Dataset with query/reference pairs
    about the PCTUR program. It is consumed by 'evaluate.arun' to run the
    RAGAS experiment end to end.

    Returns:
        The in-memory evaluation dataset.
    """
    data: list[dict[str, str]] = [
        {
            "query": "¿Qué es el PCTUR y cuáles entidades participan en su ejecución?",
            "reference": "El PCTUR (Programa de Capacitación en Turismo – Fase I) es una iniciativa del Ministerio de Comercio, Industria y Turismo (MinCIT) y FONTUR, ejecutada con Unicafam y Beta Group, para fortalecer las capacidades y el desarrollo humano de los actores de la cadena de valor ampliada del turismo en Colombia.",  # noqa: RUF001
        }
    ]

    return Dataset(name="pctur_eval", backend="inmemory", data=data)


async def run_evaluation(
    repository: "AbstractDocumentRepository",
    embedding_model: "SentenceTransformer",
    session: "AsyncSession",
    config: _ProjectConfig,
    reranker: "CrossEncoder",
    rag_llm: "AsyncGroq",
) -> list[dict[str, Any]]:
    """Runs the RAGAS evaluation against the sample dataset.

    Loads the sample dataset, builds the Groq LLM wrapper used as the RAGAS
    judge, runs the experiment against the RAG pipeline and stores the scored
    results.

    Args:
        repository: Store holding the embedded chunks.
        embedding_model: Model used to embed the queries.
        session: Database session used to store the results.
        config: Project configuration holding the judge LLM credentials.
        reranker: Cross-encoder loaded once at startup.
        rag_llm: LLM used by the RAG pipeline to synthesize the answers.

    Returns:
        One dictionary of scores per evaluated row.
    """
    dataset: Dataset = load_dataset()
    llm: InstructorBaseRagasLLM = _build_llm(config=config)
    try:
        results: Experiment = await evaluate.arun(
            repository=repository,
            embedding_model=embedding_model,
            dataset=dataset,
            llm=llm,
            reranker=reranker,
            rag_llm=rag_llm,
            llm_model=config.LLM_MODEL,
            top_n=config.RERANKER_TOP_N,
            similarity_cutoff=config.RERANK_SIMILARITY_CUTOFF,
        )
    except Exception as e:
        logger.error("Evaluation failed", error=str(e))
        raise
    results_dict: list[dict[str, Any]] = [result.model_dump() for result in results]

    logger.info("Evaluation completed", experiment=results_dict)
    await save_evaluation_results(results=results_dict, session=session)
    return results_dict


def _build_llm(config: _ProjectConfig) -> "InstructorBaseRagasLLM":
    """Builds the Groq-backed judge LLM used by RAGAS.

    Uses 'LlmWrapper' to patch a Groq SDK client with 'instructor' in JSON
    schema mode and wrap it into an 'InstructorLLM', configured with a higher
    token budget and a low reasoning effort so the judge can finish both its
    reasoning and the structured output without being truncated.

    Args:
        config: Project configuration holding the judge LLM credentials.

    Returns:
        The judge LLM.
    """
    llm_wrapper = LlmWrapper()
    llm_wrapper.client = "groq"
    return llm_wrapper.get_wrapper(
        client="groq",
        api_key=config.LLM_KEY,
        mode=Mode.JSON_SCHEMA,
        provider="groq",
        model=config.LLM_MODEL,
        model_args=InstructorModelArgs(max_tokens=4096),
        reasoning_effort="low",
    )


async def save_evaluation_results(
    results: list[dict[str, Any]], session: "AsyncSession"
) -> None:
    """Saves each evaluation result to the database.

    Args:
        results: Evaluation results, one dictionary per row.
        session: Database session used to store the results.
    """
    repository: SQLAlchemyRepository[EvaluationRun] = SQLAlchemyRepository(
        session=session, model=EvaluationRun
    )

    for result in results:
        eval_result = await map_to_evaluation_run(result)
        await repository.create(eval_result)

    logger.info("Evaluation results saved to database", count=len(results))


async def map_to_evaluation_run(result: dict[str, Any]) -> EvaluationRun:
    """Maps a RAGAS evaluation result to an EvaluationRun ORM model.

    Args:
        result: Dictionary representing a RAGAS evaluation result.

    Returns:
        The ORM instance, not yet persisted.
    """
    return EvaluationRun(
        query=result.get("query", ""),
        reference=result.get("reference", ""),
        answer=result.get("answer", ""),
        faithfulness=result.get("faithfulness"),
        answer_relevancy=result.get("answer_relevancy"),
        context_precision=result.get("context_precision"),
        context_recall=result.get("context_recall"),
    )
