from typing import Literal

import structlog
from instructor import AsyncInstructor, Mode, from_groq, from_openai
from ragas.llms import InstructorLLM

logger = structlog.get_logger(__name__)


class LlmWrapper:
    """
    Builds the RAGAS-compatible 'InstructorLLM' for a given provider.

    This class centralizes the provider-specific logic (Groq, OpenAI) needed
    to patch each SDK client with 'instructor' and wrap it into the
    'InstructorLLM' RAGAS uses as its judge LLM, this is needed because
    'llama_index''s own LLM classes are not compatible with RAGAS.
    """

    def __init__(self):
        """
        Initializes the wrapper with no provider selected.
        """

        self._client: Literal["openai", "groq"] | None = None

    @property
    def client(self):
        """
        Returns the currently selected provider.

        :return: 'openai', 'groq', or None if no provider has been set yet.
        """

        return self._client

    @client.setter
    def client(self, value: Literal["openai", "groq"]):
        """
        Sets the provider used by 'get_wrapper' to build the LLM wrapper.

        :param value: The provider name, either 'openai' or 'groq'.
        :raises ValueError: If 'value' is not 'openai' or 'groq'.
        """

        if value not in ["openai", "groq"]:
            logger.error("client was not provided or is invalid.", client=value)
            raise ValueError("There is only support for 'openai' and 'groq' clients.")
        self._client: Literal["openai", "groq"] = value

    def get_wrapper(
        self, client: Literal["openai", "groq"] | None, api_key: str, **kwargs
    ) -> InstructorLLM:
        """
        Builds the 'InstructorLLM' wrapper for the selected provider.

        This sets 'self.client' when 'client' is provided, then dispatches to
        the matching provider-specific builder ('_build_groq_llm_wrapper' or
        '_build_openai_llm_wrapper') based on the resolved provider.

        :param client: The provider to use ('openai' or 'groq'). Pass None to
            reuse whatever provider was already set on 'self.client'.
        :param api_key: API key for the selected provider's SDK client.
        :param kwargs: Extra arguments forwarded down to 'InstructorLLM'
            (e.g. 'mode', 'model', 'provider', 'model_args', 'reasoning_effort').
        :return: InstructorLLM
        :raises ValueError: If no valid provider was set or passed.
        """

        if client is not None:
            try:
                self.client: Literal["openai", "groq"] = client
            except ValueError:
                logger.error("client was not provided or is invalid.", client=client)

        match self._client:
            case "groq":
                return self._build_groq_llm_wrapper(api_key=api_key, **kwargs)
            case "openai":
                return self._build_openai_llm_wrapper(api_key=api_key, **kwargs)
            case _:
                raise ValueError(
                    "No client specified. Please set the client to either 'openai' or 'groq'."
                )

    def _build_openai_llm_wrapper(
        self, api_key: str, mode: Mode, **kwargs
    ) -> InstructorLLM:
        """
        Builds the 'InstructorLLM' wrapper patched for OpenAI.

        This creates an async OpenAI SDK client, patches it with 'instructor'
        using the given 'mode', and wraps the patched client into an
        'InstructorLLM'.

        :param api_key: OpenAI API key.
        :param mode: Instructor 'Mode' used to patch the client (e.g. JSON_SCHEMA).
        :param kwargs: Extra arguments forwarded to 'InstructorLLM'.
        :return: InstructorLLM
        """

        from openai import AsyncOpenAI as OpenAISDKClient

        openai_client: OpenAISDKClient = OpenAISDKClient(api_key=api_key)
        patched_client: AsyncInstructor = from_openai(openai_client, mode=mode)

        return self._build_instructor_llm_wrapper(
            client=patched_client,
            **kwargs,
        )

    def _build_groq_llm_wrapper(
        self, api_key: str, mode: Mode, **kwargs
    ) -> InstructorLLM:
        """
        Builds the 'InstructorLLM' wrapper patched for Groq.

        This creates an async Groq SDK client, patches it with 'instructor'
        using the given 'mode', and wraps the patched client into an
        'InstructorLLM'.

        :param api_key: Groq API key.
        :param mode: Instructor 'Mode' used to patch the client (e.g. JSON_SCHEMA).
        :param kwargs: Extra arguments forwarded to 'InstructorLLM'.
        :return: InstructorLLM
        """

        from groq import AsyncGroq as GroqSDKClient

        groq_client: GroqSDKClient = GroqSDKClient(api_key=api_key)
        patched_client: AsyncInstructor = from_groq(groq_client, mode=mode)

        return self._build_instructor_llm_wrapper(
            client=patched_client,
            **kwargs,
        )

    @staticmethod
    def _build_instructor_llm_wrapper(
        client: AsyncInstructor, **kwargs
    ) -> InstructorLLM:
        """
        Wraps an already-patched Instructor client into an 'InstructorLLM'.

        :param client: An 'AsyncInstructor' client already patched for a
            specific provider (via 'from_groq'/'from_openai').
        :param kwargs: Extra arguments forwarded to 'InstructorLLM' (e.g.
            'model', 'provider', 'model_args', 'reasoning_effort').
        :return: InstructorLLM
        """

        return InstructorLLM(client=client, **kwargs)
