from typing import Any

import structlog
from instructor import AsyncInstructor, Mode
from instructor.providers.groq.client import from_groq
from llama_index.core import VectorStoreIndex
from ragas import Experiment
from ragas.dataset import Dataset
from ragas.llms import InstructorBaseRagasLLM
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.shared import SQLAlchemyRepository
from app.eval.models import EvaluationRun
from app.eval.run_ragas import evaluate

logger = structlog.get_logger()


def load_dataset() -> "Dataset":
    """
    Builds the sample dataset used to exercise the RAG pipeline for evaluation.

    This creates a fixed, in-memory 'ragas' Dataset with query/reference pairs
    about the PCTUR program, this dataset is consumed by 'evaluate.arun' to
    run the RAGAS experiment end to end.

    :return: Dataset
    """

    data: list[dict[str, str]] = [
        {
            "query": "¿Qué es el PCTUR y cuáles entidades participan en su ejecución?",
            "reference": "El PCTUR (Programa de Capacitación en Turismo – Fase I) es una iniciativa del Ministerio de Comercio, Industria y Turismo (MinCIT) y FONTUR, ejecutada con Unicafam y Beta Group, para fortalecer las capacidades y el desarrollo humano de los actores de la cadena de valor ampliada del turismo en Colombia.",  # noqa: RUF001
        }
    ]

    return Dataset(name="pctur_eval", backend="inmemory", data=data)


async def run_evaluation(
    index: "VectorStoreIndex", session: "AsyncSession"
) -> list[dict[str, Any]]:
    """
    Runs the RAGAS evaluation against the sample dataset.

    This method will load the sample dataset, build the Groq LLM wrapper
    used as the RAGAS judge, run the experiment against the RAG pipeline and
    return the scored results.

    :param index: VectorStoreIndex
    :param session: AsyncSession
    :return: list of EvalResult.
    """

    dataset: Dataset = load_dataset()
    llm: InstructorBaseRagasLLM = await _build_llm_wrapper_for_ragas()
    try:
        results: Experiment = await evaluate.arun(index=index, dataset=dataset, llm=llm)
    except Exception as e:
        logger.error("Evaluation failed", error=str(e))
        raise
    # Materialize once: 'Experiment' may only be iterable a single time, and
    # both logging and persistence below need every row.
    results_dict: list[dict[str, Any]] = [result.model_dump() for result in results]

    logger.info("Evaluation completed", experiment=results_dict)
    await save_evaluation_results(results=results_dict, session=session)
    return results_dict


async def _build_llm_wrapper_for_ragas() -> "InstructorBaseRagasLLM":
    """
    Builds the Groq LLM wrapper used by RAGAS as the judge.

    This method will create an async Groq client, patch it with Instructor
    using the JSON schema mode instead of forced tool-calling, and wrap it
    into an InstructorLLM with a low reasoning effort and a higher token
    budget so the judge can finish both its reasoning and the structured
    output without being truncated.

    :return: InstructorBaseRagasLLM
    """

    from groq import AsyncGroq as GroqSDKClient
    from ragas.llms import InstructorLLM
    from ragas.llms.base import InstructorModelArgs

    from app.core.config import ProjectConfig

    groq_client: GroqSDKClient = GroqSDKClient(api_key=ProjectConfig.LLM_KEY)
    patched_client: AsyncInstructor = from_groq(groq_client, mode=Mode.JSON_SCHEMA)

    return InstructorLLM(
        client=patched_client,
        model=ProjectConfig.LLM_MODEL,
        provider="groq",
        model_args=InstructorModelArgs(max_tokens=4096),
        reasoning_effort="low",
    )


async def save_evaluation_results(
    results: list[dict[str, Any]], session: "AsyncSession"
) -> None:
    """
    Saves the evaluation results to the database.

    This method will iterate over the evaluation results and save each one
    to the database using the provided async session.

    :param results: List of evaluation results.
    :param session: AsyncSession for database operations.
    """

    repository: SQLAlchemyRepository[EvaluationRun] = SQLAlchemyRepository(
        session=session, model=EvaluationRun
    )

    for result in results:
        eval_result = await map_to_evaluation_run(result)
        await repository.create(eval_result)

    logger.info("Evaluation results saved to database", count=len(results))


async def map_to_evaluation_run(result: dict[str, Any]) -> EvaluationRun:
    """
    Maps a RAGAS evaluation result to an EvaluationRun ORM model.

    This method will take a dictionary representing a RAGAS evaluation result
    and map it to an instance of the EvaluationRun ORM model.

    :param result: Dictionary representing a RAGAS evaluation result.
    :return: EvaluationRun ORM model instance.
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
