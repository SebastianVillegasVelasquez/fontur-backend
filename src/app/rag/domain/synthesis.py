from collections.abc import Sequence

from groq import AsyncGroq

from app.rag.domain.models import DocumentChunk
from app.rag.domain.prompts import build_messages


async def generate_answer(
    llm: AsyncGroq,
    model: str,
    query: str,
    chunks: Sequence[DocumentChunk],
) -> str:
    """Answers the query from the retrieved chunks without streaming.

    Args:
        llm: Groq client built once at startup.
        model: Groq model name used for the completion.
        query: User query.
        chunks: Reranked chunks whose text is used as context.

    Returns:
        The full answer text, or an empty string if the model returned none.
    """
    response = await llm.chat.completions.create(
        model=model,
        messages=build_messages(query, [chunk.content for chunk in chunks]),
    )
    return response.choices[0].message.content or ""
