from collections.abc import AsyncGenerator
from typing import Any

import structlog
from llama_index.core import VectorStoreIndex
from llama_index.core.base.response.schema import RESPONSE_TYPE
from llama_index.core.response_synthesizers import BaseSynthesizer, ResponseMode
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from starlette.concurrency import iterate_in_threadpool

from app.core.config import ProjectConfig
from app.rag.schemas import PromptRequest

logger = structlog.get_logger()


async def connect_to_index(
    embedding_model: HuggingFaceEmbedding, use_async: bool = True
) -> VectorStoreIndex:
    """
    Connect to the vector store and return a VectorStoreIndex instance.

    This will create a connection to the vector store and return a VectorStoreIndex instance,
    this instance will be used into the StorageContext.

    :return: VectorStoreIndex
    """

    vector_store: PGVectorStore = await build_vector_store()

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store, embed_model=embedding_model, use_async=use_async
    )


async def build_vector_store(table_name: str | None = None) -> PGVectorStore:
    """
    Builds a PGVectorStore instance.

    This method will create a PGVectorStore instance using the environment variables,
    check the config.py file and .env file for the environment variables,
    if they are not set, or they need to be changed.

    :return: PGVectorStore.
    """
    return PGVectorStore.from_params(
        database=ProjectConfig.PGVECTOR_DATABASE,
        schema_name=ProjectConfig.PGVECTOR_SCHEMA,
        host=ProjectConfig.PGVECTOR_HOST,
        port=ProjectConfig.PGVECTOR_PORT,
        user=ProjectConfig.PGVECTOR_USER,
        table_name=ProjectConfig.PGVECTOR_TABLE_NAME
        if table_name is None
        else table_name,
        password=ProjectConfig.PGVECTOR_PASSWORD,
        debug=bool(ProjectConfig.DEBUG_MODE),
        embed_dim=384,
    )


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

    from app.rag.retrieval import retrieve

    nodes: list[NodeWithScore] = await retrieve(vector_index=index, query=request.query)

    return nodes


async def build_synthesizer(use_streaming: bool = True) -> BaseSynthesizer:
    """
    Builds a BaseSynthesizer instance.

    This method will create a response synthesizer using the configured LLM,
    the compact response mode, and the QA prompt template, this instance will
    be used to synthesize the final response from the retrieved nodes.

    :param use_streaming: Bool
    :return: BaseSynthesizer
    """

    from llama_index.core import get_response_synthesizer

    from app.rag.prompts import get_prompt_template

    synthesizer: BaseSynthesizer = get_response_synthesizer(
        llm=ProjectConfig.llm_model,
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


async def orchestrate_response(
    request: PromptRequest,
    index: VectorStoreIndex,
    return_nodes: bool = False,
    use_streaming: bool = True,
) -> tuple[Any, list[NodeWithScore]] | Any:
    """
    Orchestrate the retrieval and synthesis of the response.

    This method will retrieve the relevant documents from the vector store,
    build the synthesizer, and use it to synthesize the response for the
    user query.

    :param use_streaming: Bool
    :param return_nodes: Bool
    :param request: PromptRequest
    :param index: VectorStoreIndex
    :return: The synthesized response.
    """

    nodes: list[NodeWithScore] = await retrieve_documents(request=request, index=index)
    synthesizer: BaseSynthesizer = await build_synthesizer(use_streaming=use_streaming)
    response: Any = await get_synthesizer_response(
        synthesizer, request, nodes, use_streaming=use_streaming
    )

    return response, nodes if return_nodes else response


async def response_user_query(
    request: PromptRequest, index: VectorStoreIndex, return_nodes: bool = False
) -> AsyncGenerator[str, None]:
    """
    Streams the synthesized response for the user query.

    This method will orchestrate the response and yield each chunk as a
    PromptResponse, the router will use this generator to stream the
    response back to the client.

    :param return_nodes: Bool
    :param request: PromptRequest
    :param index: VectorStoreIndex
    :return: AsyncGenerator[str, None]
    """

    llm_response: Any = await orchestrate_response(
        request=request, index=index, return_nodes=return_nodes
    )
    try:
        async for chunk in iterate_in_threadpool(llm_response.response_gen):
            yield chunk

    except Exception as e:
        logger.error(f"Error streaming response: {e}")
        raise e
