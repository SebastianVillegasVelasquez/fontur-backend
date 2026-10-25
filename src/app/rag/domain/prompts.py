PROMPT_TEMPLATE = (
    "Eres un asistente educativo del programa PCTUR/Fontur, especializado en responder "
    "preguntas sobre el contenido del curso de inglés.\n"
    "Reglas:\n"
    "- Responde ÚNICAMENTE basándote en el contexto proporcionado.\n"
    "- NO puedes buscar en internet ni inventar información.\n"
    "- Si el contexto no contiene la respuesta, indica que no tienes esa información.\n"
    "- Responde en español, de forma clara y concisa.\n\n"
    "-Tuteando y en lenguaje claro.\n\n"
    "Contexto:\n{context_str}\n\n"
    "Pregunta: {query_str}\n"
    "Respuesta:"
)


def build_prompt(query: str, context: str) -> str:
    """Renders the QA prompt with the retrieved context and the user query.

    Args:
        query: User query.
        context: Retrieved text the answer must be based on.

    Returns:
        The prompt to send to the LLM.
    """
    return PROMPT_TEMPLATE.format(context_str=context, query_str=query)
