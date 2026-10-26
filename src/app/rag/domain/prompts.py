from collections.abc import Sequence

from groq.types.chat import ChatCompletionMessageParam

SYSTEM_PROMPT = (
    "Eres un asistente educativo del programa PCTUR/Fontur, especializado en responder "
    "preguntas sobre el contenido del curso de inglés.\n"
    "Reglas:\n"
    "- Responde ÚNICAMENTE basándote en el contexto proporcionado.\n"
    "- NO puedes buscar en internet ni inventar información.\n"
    "- Si el contexto no contiene la respuesta, indica que no tienes esa información.\n"
    "- Responde en español, de forma clara y concisa.\n"
    "- Tutea al usuario y usa un lenguaje claro."
)

USER_PROMPT_TEMPLATE = "Contexto:\n{context_str}\n\nPregunta: {query_str}"


def build_messages(
    query: str, context: Sequence[str]
) -> list[ChatCompletionMessageParam]:
    """Builds the chat messages for the QA prompt.

    Args:
        query: User query.
        context: Retrieved text chunks the answer must be based on.

    Returns:
        A system message with the rules and a user message with the context
        and the query.
    """
    user_prompt = USER_PROMPT_TEMPLATE.format(
        context_str="\n\n".join(context), query_str=query
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
