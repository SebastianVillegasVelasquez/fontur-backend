from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers import BaseSynthesizer, ResponseMode
from llama_index.llms.groq import Groq

from app.rag.domain.prompts import get_prompt_template


def build_synthesizer(llm: Groq, use_streaming: bool = True) -> BaseSynthesizer:
    """Builds the response synthesizer used to answer from retrieved nodes.

    The synthesizer uses the compact response mode and the QA prompt template.
    Streaming is decided here, so callers must not request it again when
    calling `synthesize`.

    Args:
        llm: LLM built once at startup.
        use_streaming: Whether the response is streamed token by token.

    Returns:
        A synthesizer configured with the given LLM.
    """
    return get_response_synthesizer(
        llm=llm,
        response_mode=ResponseMode.COMPACT,
        text_qa_template=get_prompt_template(),
        streaming=use_streaming,
    )
