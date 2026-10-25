from groq import AsyncGroq
from sentence_transformers import CrossEncoder
from sentence_transformers.sentence_transformer import SentenceTransformer

from app.core.config import _ProjectConfig


def build_embedding_model(config: _ProjectConfig, logger) -> SentenceTransformer:
    """Loads the embedding model, preferring the local copy over HuggingFace.

    Args:
        config: Project configuration holding the model name.
        logger: Logger used to report where the model was loaded from.

    Returns:
        The loaded embedding model.
    """
    from pathlib import Path

    from app.core.utils import MODELS_PATH

    def _is_model_local() -> bool:
        path = str(MODELS_PATH)
        if Path.exists(MODELS_PATH) and Path.is_dir(MODELS_PATH):
            logger.info(f"Embedding model found on {path!s}", models_path=path)
            return True
        logger.error(f"Embedding model did not found on {path!s}", models_path=path)
        return False

    if _is_model_local():
        logger.info("Loading model from local")
        model = SentenceTransformer(model_name_or_path=str(MODELS_PATH))
        logger.info("Model loaded successfully from local!", model=model)
        return model

    logger.info("Loading model from HuggingFace")
    return SentenceTransformer(model_name_or_path=config.EMBEDDING_MODEL)


def build_reranker_model(config: _ProjectConfig) -> CrossEncoder:
    """Builds the local cross-encoder used as the semantic-narrowing stage.

    It scores (query, passage) pairs locally, so it never calls the Groq LLM
    and only spends local compute, which matters since the LLM call is
    rate-limited on the free tier. Keeping the top 'RERANKER_TOP_N' is the
    caller's job (see 'rerank_nodes').

    Args:
        config: Project configuration holding the reranker model name.

    Returns:
        The loaded cross-encoder.
    """
    return CrossEncoder(config.RERANKER_MODEL)


def build_llm_model(config: _ProjectConfig) -> AsyncGroq:
    """Builds the Groq client used to synthesize answers.

    Args:
        config: Project configuration holding the API key and timeout.

    Returns:
        An asynchronous Groq client.
    """
    return AsyncGroq(
        api_key=config.LLM_KEY,
        timeout=config.LLM_REQUEST_TIMEOUT,
    )
