import asyncio

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.schema import TransformComponent
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.utils import DATA_DIR


# TODO: This function needs document transformations
async def run_ingestion(
    vector_store: PGVectorStore,
    embedding_model: HuggingFaceEmbedding,
    transformations: list[TransformComponent] | None = None,
) -> None:
    """
    Runs the ingestion pipeline.

    This functions it's called manually whenever the data needs to be refreshed.

    :param vector_store: PGVectorStore
    :param embedding_model: Embedding model used to vectorize the documents.
    :param transformations: Optional node parsers (e.g. a chunking strategy);
        None keeps LlamaIndex's default splitter.
    :return: None
    """

    documents: list[Document] = read_and_transform_documents()
    vector_store: PGVectorStore = vector_store
    storage_context: StorageContext = StorageContext.from_defaults(
        vector_store=vector_store
    )  # This injects the PGvector instead of JSON default behavior
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embedding_model,
        transformations=transformations,
        show_progress=True,
    )


def read_and_transform_documents() -> list[Document]:
    """
    Reads the documents folder and transform the text.

    :return: List of Document objects.
    """
    from llama_index.core import SimpleDirectoryReader

    def filename_metadata(filename):
        return {"filename": filename}

    documents = SimpleDirectoryReader(
        DATA_DIR, file_metadata=filename_metadata
    ).load_data()

    for doc in documents:
        clean_data = clean_text(doc.text)
        doc.set_content(clean_data)
    return documents


def clean_text(text: str) -> str:
    """
    Cleans the text by removing null bytes and other control characters.

    Some documents may contain null bytes, which can cause issues when indexing.
    It's necessary to remove them before indexing to avoid errors in production.

    :param text: The text to clean.
    :return: The cleaned text.
    """
    import re

    pattern = r"[\x00-\x08\x0B\x0C\x0E-\x1F]"
    return re.sub(pattern, "", text)


async def main():
    import structlog

    from app.core.config import get_config
    from app.core.database import build_pgvector_store
    from app.core.models import build_embedding_model

    config = get_config()
    vector_store = await build_pgvector_store(config=config)
    embedding_model = build_embedding_model(
        config=config, logger=structlog.get_logger()
    )
    await run_ingestion(vector_store=vector_store, embedding_model=embedding_model)


if __name__ == "__main__":
    asyncio.run(main())
