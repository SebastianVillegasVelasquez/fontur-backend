from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from app.core.config import _ProjectConfig


def build_embedding_model(config: _ProjectConfig, logger) -> HuggingFaceEmbedding:
    from pathlib import Path

    from app.core.utils import MODELS_PATH

    def _is_model_local():
        path = str(MODELS_PATH)
        if Path.exists(MODELS_PATH) and Path.is_dir(MODELS_PATH):
            logger.info(f"Embedding model found on {path!s}", models_path=path)
            return True
        logger.error(f"Embedding model did not found on {path!s}", models_path=path)
        return False

    if _is_model_local():
        logger.info("Loading model from local")
        model = HuggingFaceEmbedding(model_name=str(MODELS_PATH))
        logger.info("Model loaded successfully from local!", model=model)
        return model
    else:
        logger.info("Loading model from HuggingFace")
        return HuggingFaceEmbedding(model_name=config.EMBEDDING_MODEL)


def build_reranker_model(config: _ProjectConfig) -> SentenceTransformerRerank:
    """
    Local cross-encoder reranker used as the semantic-narrowing stage.

    Unlike 'LLMRerank', this scores candidates with a local
    sentence-transformers cross-encoder, so it never calls the Groq
    LLM — it only spends local compute, which matters since the LLM
    call is rate-limited on the free tier.
    """

    return SentenceTransformerRerank(
        top_n=config.RERANKER_TOP_N, model=config.RERANKER_MODEL
    )


def build_llm_model(config: _ProjectConfig) -> Groq:
    return Groq(
        model=config.LLM_MODEL,
        api_key=config.LLM_KEY,
        context_window=config.LLM_CONTEXT_WINDOW,
        request_timeout=config.LLM_REQUEST_TIMEOUT,
    )
