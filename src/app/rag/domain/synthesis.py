from collections.abc import AsyncIterator, Sequence

from groq import AsyncGroq
from groq.types.chat import ChatCompletionMessageParam
from llama_index.core.schema import NodeWithScore

from app.rag.domain.prompts import build_messages


def _build_messages(
    query: str, nodes: Sequence[NodeWithScore]
) -> list[ChatCompletionMessageParam]:
    """Builds the chat messages with the retrieved text as context.

    Args:
        query: User query.
        nodes: Reranked nodes whose text is used as the context.

    Returns:
        The system and user messages for the completion.
    """
    return build_messages(query, [node.get_content() for node in nodes])


async def generate_answer(
    llm: AsyncGroq,
    model: str,
    query: str,
    nodes: Sequence[NodeWithScore],
) -> str:
    """Answers the query from the retrieved nodes without streaming.

    Args:
        llm: Groq client built once at startup.
        model: Groq model name used for the completion.
        query: User query.
        nodes: Reranked nodes whose text is used as context.

    Returns:
        The full answer text, or an empty string if the model returned none.
    """
    response = await llm.chat.completions.create(
        model=model, messages=_build_messages(query, nodes)
    )
    return response.choices[0].message.content or ""


async def stream_synthesis(
    llm: AsyncGroq,
    model: str,
    query: str,
    nodes: Sequence[NodeWithScore],
) -> AsyncIterator[str]:
    """Answers the query from the retrieved nodes, streaming token by token.

    The request to the LLM is opened before returning, so connection and
    auth errors surface to the caller; only the token iteration is lazy.

    Args:
        llm: Groq client built once at startup.
        model: Groq model name used for the completion.
        query: User query.
        nodes: Reranked nodes whose text is used as context.

    Returns:
        An async iterator of answer text chunks.
    """
    stream = await llm.chat.completions.create(
        model=model, messages=_build_messages(query, nodes), stream=True
    )

    async def _tokens() -> AsyncIterator[str]:
        async for chunk in stream:
            if chunk.choices and (delta := chunk.choices[0].delta.content):
                yield delta

    return _tokens()
