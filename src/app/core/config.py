from functools import cached_property, lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from app.core.utils import ENV_PATH


class _ProjectConfig(BaseSettings):
    """
    Do NOT use the _ProjectConfig class to create instances of it,
    please use the method 'get_config'.
    This approach should mitigate the duplicated objects in memory.
    """

    # APP
    DEBUG_MODE: bool = False
    ALLOWED_ORIGINS: str = "http://localhost:8080"
    ENVIRONMENT: str = "dev"
    # Publishes /api/v1/openapi.json and /api/v1/docs
    ENABLE_API_DOCS: bool = True
    # Shared key of the operators console. The protected routes stay closed without it.
    OPS_API_KEY: str | None = None

    # LLM
    LLM_KEY: str
    LLM_MODEL: str
    LLM_CONTEXT_WINDOW: int = 4096
    LLM_REQUEST_TIMEOUT: float | None = 360.0

    # Embeddings
    EMBEDDING_MODEL: str

    # Reranker (semantic narrowing stage, runs locally, no LLM/API calls)
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_TOP_N: int = 3
    RERANK_SIMILARITY_CUTOFF: float | None = None

    # PG vector
    PGVECTOR_DATABASE: str
    PGVECTOR_USER: str
    PGVECTOR_PASSWORD: str
    PGVECTOR_HOST: str
    PGVECTOR_PORT: int | None
    PGVECTOR_TABLE_NAME: str
    PGVECTOR_SCHEMA: str

    # Relevance Judge
    MIN_COVERAGE: float = 0.5

    @cached_property
    def allowed_origin(self) -> str | list[str]:
        if self.ENVIRONMENT == "dev":
            return [self.ALLOWED_ORIGINS, "http://localhost:5173"]
        return self.ALLOWED_ORIGINS

    @cached_property
    def build_async_database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.PGVECTOR_USER,
            password=self.PGVECTOR_PASSWORD,
            host=self.PGVECTOR_HOST,
            port=self.PGVECTOR_PORT,
            database=self.PGVECTOR_DATABASE,
        )

    model_config = SettingsConfigDict(
        env_file=ENV_PATH, env_file_encoding="utf-8", extra="allow"
    )


class BaseModelConfig(BaseSettings):
    model_config = SettingsConfigDict(
        extra="forbid", case_sensitive=False, from_attributes=True
    )


@lru_cache
def get_config():
    return _ProjectConfig()  # type: ignore
