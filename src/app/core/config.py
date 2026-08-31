from pydantic_settings import BaseSettings, SettingsConfigDict
from app.core.utils import ENV_PATH


class _ProjectConfig(BaseSettings):
    # LLM
    LLM_KEY: str | None = None
    LLM_MODEL: str | None = None
    LLM_CONTEXT_WINDOW: int = 4096
    LLM_REQUEST_TIMEOUT: float | None = 360.0

    # Embeddings
    EMBEDDING_MODEL: str | None = None

    # Properties
    """
    This function must be removed when LLM local inference is supported.
    """
    @property
    def llm_model(self) -> object:
        from llama_index.llms.groq import Groq
        if self.LLM_MODEL is None:
            raise ValueError("LLM_MODEL is not set in the environment variables.")
        return Groq(model=self.LLM_MODEL,
                    api_key=self.LLM_KEY,
                    context_window=self.LLM_CONTEXT_WINDOW,
                    request_timeout=self.LLM_REQUEST_TIMEOUT)

    @property
    def embedding_model(self) -> object:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        if self.EMBEDDING_MODEL is None:
            raise ValueError("EMBEDDING_MODEL is not set in the environment variables.")
        return HuggingFaceEmbedding(model_name=self.EMBEDDING_MODEL)

    @staticmethod
    def basic_text_splitter(chunk_size:int, chunk_overlap:int) -> object:
        from llama_index.core.node_parser import SentenceSplitter
        return SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    model_config = SettingsConfigDict(env_file=ENV_PATH,
                                      env_file_encoding="utf-8",
                                      extra="allow")



ProjectConfig = _ProjectConfig()  # type: ignore