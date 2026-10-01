from typing import Any

import structlog
from instructor import AsyncInstructor, Mode
from instructor.providers.groq.client import from_groq
from llama_index.core import VectorStoreIndex
from ragas.dataset import Dataset
from ragas.llms import InstructorBaseRagasLLM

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
        },
        {
            "query": "¿Cuáles son los dos componentes de entrega del programa PCTUR?",
            "reference": "1. La Academia Virtual de Turismo de Colombia, que aloja 40 cursos virtuales 100% en línea y autogestionables en aprendeturismo.mincit.gov.co.\n2. Talleres prácticos presenciales en las regiones para sensibilizar e incentivar a tomar los cursos virtuales.",
        },
    ]

    return Dataset(name="pctur_eval", backend="inmemory", data=data)


async def run_evaluation(index: "VectorStoreIndex") -> Any:
    """
    Runs the RAGAS evaluation against the sample dataset.

    This method will load the sample dataset, build the Groq LLM wrapper
    used as the RAGAS judge, run the experiment against the RAG pipeline and
    return the scored results.

    :param index: VectorStoreIndex
    :return: list of EvalResult.
    """

    dataset: Dataset = load_dataset()
    llm: InstructorBaseRagasLLM = await _build_llm_wrapper_for_ragas()
    results = await evaluate.arun(index=index, dataset=dataset, llm=llm)
    logger.info("Evaluation completed", experiment=[r.model_dump() for r in results])
    return list(results)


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
