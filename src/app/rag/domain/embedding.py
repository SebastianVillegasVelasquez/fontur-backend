from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


def embed_passages(
    embedding_model: SentenceTransformer,
    texts: Sequence[str],
    batch_size: int,
) -> list[list[float]]:
    """Embeds document passages for indexing.

    E5 models were trained with a role marker in front of every text, so the
    passage prefix is added here, only to the text sent to the model. The
    stored chunk content stays untouched.

    Args:
        embedding_model: Loaded E5 model.
        texts: Raw passage texts, without any prefix.
        batch_size: Number of texts the model processes per forward pass.

    Returns:
        One L2-normalized vector per input text, in the same order.
    """
    prefixed_texts = [f"{PASSAGE_PREFIX}{text}" for text in texts]
    embeddings = embedding_model.encode(
        inputs=prefixed_texts,
        normalize_embeddings=True,
        batch_size=batch_size,
    )
    return embeddings.tolist()


def embed_query(embedding_model: SentenceTransformer, query: str) -> list[float]:
    """Embeds a user query for retrieval.

    Must be paired with 'embed_passages': both sides of the comparison have
    to use the prefixes the model was trained with.

    Args:
        embedding_model: Loaded E5 model.
        query: Raw user query, without any prefix.

    Returns:
        The L2-normalized query vector.
    """
    embedding = embedding_model.encode(
        inputs=f"{QUERY_PREFIX}{query}",
        normalize_embeddings=True,
    )
    return embedding.tolist()
