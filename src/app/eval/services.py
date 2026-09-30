from typing import Any

from datasets import Dataset
from llama_index.core import VectorStoreIndex

from app.eval.run_ragas import evaluate


def load_dataset() -> Dataset:
    data: list[dict[str, str]] = [
        {
            "query": "¿Qué es el PCTUR y cuáles entidades participan en su ejecución?",
            "reference": "El PCTUR (Programa de Capacitación en Turismo – Fase I) es una iniciativa del Ministerio de Comercio, Industria y Turismo (MinCIT) y FONTUR, ejecutada con Unicafam y Beta Group, para fortalecer las capacidades y el desarrollo humano de los actores de la cadena de valor ampliada del turismo en Colombia.",  # noqa: RUF001
        },
        {
            "query": "¿Cuáles son los dos componentes de entrega del programa PCTUR?",
            "reference": "1. La Academia Virtual de Turismo de Colombia, que aloja 40 cursos virtuales 100% en línea y autogestionables en aprendeturismo.mincit.gov.co.\n2. Talleres prácticos presenciales en las regiones para sensibilizar e incentivar a tomar los cursos virtuales.",
        },
        {
            "query": "¿Qué modelo metodológico y tecnologías utilizan los cursos virtuales del PCTUR?",
            "reference": "Operan bajo el modelo MOOC sin tutor (retroalimentación automática e inmediata sin intervención humana), con progresión controlada, evaluación diagnóstica de entrada y evaluación final con certificado automático. La plataforma es Moodle/LMS con contenidos en H5P y RISE.",
        },
        {
            "query": "¿Cuáles son los cuatro componentes temáticos del programa?",
            "reference": "1. Planificación, gestión e innovación del turismo.\n2. Guianza turística especializada por tipologías de turismo en las que Colombia tiene ventaja competitiva.\n3. Experiencia del cliente aplicada a los actores clave de la cadena de valor ampliada.\n4. Inglés para el turismo (niveles A1, A2, B1 y B2).",
        },
        {
            "query": "¿Cuáles son los tres pilares transversales que deben reflejar todos los cursos del PCTUR?",
            "reference": "1. Sostenibilidad turística.\n2. Cultura turística para el desarrollo competitivo (incluida la accesibilidad).\n3. Turismo como herramienta de construcción de paz.",
        },
    ]

    dataset: Dataset = Dataset.from_list(data)
    return dataset


async def run_evaluation(index: VectorStoreIndex) -> Any:

    dataset: Dataset = load_dataset()

    return await evaluate(dataset=dataset, index=index)
