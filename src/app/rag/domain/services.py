from collections.abc import AsyncGenerator
from typing import Any

import structlog
from llama_index.core import VectorStoreIndex
from llama_index.core.base.response.schema import RESPONSE_TYPE
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.response_synthesizers import BaseSynthesizer, ResponseMode
from llama_index.core.schema import NodeWithScore
from llama_index.llms.groq import Groq
from starlette.concurrency import iterate_in_threadpool

from app.rag.presentation.schemas import PromptRequest

logger = structlog.get_logger()


async def retrieve_documents(
    request: PromptRequest, index: VectorStoreIndex
) -> list[NodeWithScore]:
    """
    Orchestrate the retrieval and synthesis of the response.

    Retrieves the relevant documents from the vector store,
    calls the LLM to synthesize the response using a prompt template,
    and returns the result.

    :param request: PromptRequest
    :param index: VectorStoreIndex
    :return: PromptResponse
    """

    from app.rag.domain.retrieval import retrieve

    nodes: list[NodeWithScore] = await retrieve(vector_index=index, query=request.query)

    return nodes


async def build_synthesizer(llm: Groq, use_streaming: bool = True) -> BaseSynthesizer:
    """
    Builds a BaseSynthesizer instance.

    This method will create a response synthesizer using the given LLM,
    the compact response mode, and the QA prompt template, this instance will
    be used to synthesize the final response from the retrieved nodes.

    :param llm: The LLM built once at startup.
    :param use_streaming: Bool
    :return: BaseSynthesizer
    """

    from llama_index.core import get_response_synthesizer

    from app.rag.domain.prompts import get_prompt_template

    synthesizer: BaseSynthesizer = get_response_synthesizer(
        llm=llm,
        response_mode=ResponseMode.COMPACT,
        text_qa_template=get_prompt_template(),
        streaming=use_streaming,
    )
    return synthesizer


async def get_synthesizer_response(
    synthesizer: BaseSynthesizer,
    request: PromptRequest,
    nodes: list[NodeWithScore],
    use_streaming: bool = True,
) -> RESPONSE_TYPE:
    """
    Synthesizes the response from the retrieved nodes.

    This method will call the synthesizer with the user query and the
    retrieved nodes and return the raw response produced by the LLM.

    :param use_streaming: Bool
    :param synthesizer: BaseSynthesizer
    :param request: PromptRequest
    :param nodes: list[NodeWithScore]
    :return: The synthesized response.
    """

    response = synthesizer.synthesize(
        query=request.query, nodes=nodes, use_streaming=use_streaming
    )
    return response


async def response_user_query_use_case(
    request: PromptRequest,
    index: VectorStoreIndex,
    reranker: SentenceTransformerRerank,
    llm: Groq,
    similarity_cutoff: float | None = None,
    use_streaming: bool = True,
) -> AsyncGenerator[str, None]:
    """
    Orchestrate the retrieval and synthesis of the response.

    This runs the two-stage retrieval cascade before synthesis: first the
    cheap, DB-level candidates from 'retrieve_documents' (lexical and/or
    metadata, depending on how the index's retriever was configured), then
    'rerank_nodes' narrows that set down locally (no LLM call) before the
    nodes ever reach the synthesizer, this is what keeps the synthesizer's
    prompt small and protects the Groq free tier's rate limit.

    :param use_streaming: Bool
    :param request: PromptRequest
    :param index: VectorStoreIndex
    :param reranker: SentenceTransformerRerank, loaded once at startup.
    :param llm: The LLM built once at startup.
    :param similarity_cutoff: Optional minimum score applied before reranking.
    :return: AsyncGenerator yielding response chunks as they are synthesized.
    """

    from app.rag.domain.retrieval import rerank_nodes

    nodes: list[NodeWithScore] = await retrieve_documents(request=request, index=index)
    nodes = rerank_nodes(
        nodes=nodes,
        query=request.query,
        reranker=reranker,
        similarity_cutoff=similarity_cutoff,
    )
    synthesizer: BaseSynthesizer = await build_synthesizer(
        llm=llm, use_streaming=use_streaming
    )
    response: Any = await get_synthesizer_response(
        synthesizer, request, nodes, use_streaming=use_streaming
    )

    try:
        async for chunk in iterate_in_threadpool(response.response_gen):
            yield chunk

    except Exception as e:
        logger.error(f"Error streaming response: {e}")
        raise e
