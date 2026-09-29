from functools import cached_property
from typing import Any

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from pydantic_settings import BaseSettings, SettingsConfigDict
from structlog import get_logger

from app.core.utils import ENV_PATH, MODELS_PATH

logger: Any = get_logger()


class _ProjectConfig(BaseSettings):
    # APP
    DEBUG_MODE: bool = False
    ALLOWED_ORIGINS: str = "http://localhost:8080"
    ENVIRONMENT: str = "dev"

    # LLM
    LLM_KEY: str | None = None
    LLM_MODEL: str | None = None
    LLM_CONTEXT_WINDOW: int = 4096
    LLM_REQUEST_TIMEOUT: float | None = 360.0

    # Embeddings
    EMBEDDING_MODEL: str | None = None

    # PG vector
    PGVECTOR_DATABASE: str
    PGVECTOR_USER: str
    PGVECTOR_PASSWORD: str
    PGVECTOR_HOST: str
    PGVECTOR_PORT: str
    PGVECTOR_TABLE_NAME: str
    PGVECTOR_SCHEMA: str

    # Properties
    """
    This function must be removed when LLM local inference is supported.
    """

    @cached_property
    def llm_model(self) -> Groq:
        if self.LLM_MODEL is None:
            raise ValueError("LLM_MODEL is not set in the environment variables.")
        return Groq(
            model=self.LLM_MODEL,
            api_key=self.LLM_KEY,
            context_window=self.LLM_CONTEXT_WINDOW,
            request_timeout=self.LLM_REQUEST_TIMEOUT,
        )

    @cached_property
    def embedding_model(self) -> HuggingFaceEmbedding:
        if self.EMBEDDING_MODEL is None:
            raise ValueError("EMBEDDING_MODEL is not set in the environment variables.")
        logger.info(
            "Trying to load the model from local path", model_path=str(MODELS_PATH)
        )
        try:
            model = HuggingFaceEmbedding(model_name=str(MODELS_PATH))
            logger.info("Model loaded successfully from local!", model=model)
            return model
        except ValueError:
            logger.error("embedding_model_not_found", model_path=MODELS_PATH)
        logger.info("Trying to load the model from HuggingFace...")
        return HuggingFaceEmbedding(model_name=self.EMBEDDING_MODEL)

    @staticmethod
    def basic_text_splitter(chunk_size: int, chunk_overlap: int) -> object:
        from llama_index.core.node_parser import SentenceSplitter

        return SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @cached_property
    def allowed_origin(self) -> str | list[str]:
        if self.ENVIRONMENT == "dev":
            return [self.ALLOWED_ORIGINS, "http://localhost:5173"]
        return self.ALLOWED_ORIGINS

    model_config = SettingsConfigDict(
        env_file=ENV_PATH, env_file_encoding="utf-8", extra="allow"
    )

    def __repr__(self) -> str:
        return (
            f"<ProjectConfig: {self.DEBUG_MODE}\n"
            f"LLM_MODEL={self.LLM_MODEL}>\n"
            f"LLM_KEY={self.LLM_KEY}>\n"
            f"EMBEDDING_MODEL={self.EMBEDDING_MODEL}>\n"
            f"LLM_CONTEXT_WINDOW={self.LLM_CONTEXT_WINDOW}>\n"
            f"LLM_REQUEST_TIMEOUT={self.LLM_REQUEST_TIMEOUT}>\n"
            f"PG_DATABASE={self.PGVECTOR_DATABASE}>\n"
            f"PG_TABLE_NAME={self.PGVECTOR_TABLE_NAME}>\n"
            f"PG_SCHEMA={self.PGVECTOR_SCHEMA}>\n"
            f"PG_USER={self.PGVECTOR_USER}>\n"
            f"PG_HOST={self.PGVECTOR_HOST}>\n"
            f"PG_PORT={self.PGVECTOR_PORT}>\n"
            f"TABLE_NAME={self.PGVECTOR_TABLE_NAME}>\n>"
            f"DEBUG_MODE={self.DEBUG_MODE}>\n"
        )


class BaseModelConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", case_sensitive=False)


ProjectConfig = _ProjectConfig()  # type: ignore
