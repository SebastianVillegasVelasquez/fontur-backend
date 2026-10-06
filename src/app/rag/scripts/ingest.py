import argparse
import asyncio

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.schema import TransformComponent
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import ProjectConfig
from app.core.utils import DATA_DIR


async def run_ingestion(
    transformation: TransformComponent, vector_store: PGVectorStore
) -> None:
    """
    Runs the ingestion pipeline.

    This functions it's called manually whenever the data needs to be refreshed.

    :param vector_store: PGVectorStore
    :param transformation: TransformComponent to be applied to the data.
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
        embed_model=ProjectConfig.embedding_model,
        transformations=[transformation],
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


def build_transformations(args: argparse.Namespace) -> TransformComponent:
    """
    Create a transformation based on the chunking strategy.

    :param args: Argparse.Namespace containing the chunking strategy.
    :return: TransformComponent
    """

    from llama_index.core.node_parser import SentenceSplitter

    transformation = {"sentence": SentenceSplitter(chunk_size=args.chunk_size)}

    return transformation[args.strategy]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Ingest data using different chunking strategies."
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="sentence",
        help="Chunking strategy to use for data ingestion. "
        "Options: 'sentence', 'basic', 'recursive'."
        "Default: 'sentence'.",
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=256,
        help="Chunk size for the chunking strategy. Default: 256.",
    )
    return parser


async def main():
    from app.rag.domain.services import build_vector_store

    parser = build_parser()
    args = parser.parse_args()
    transformation = build_transformations(args)
    vector_store = await build_vector_store()
    await run_ingestion(transformation=transformation, vector_store=vector_store)


if __name__ == "__main__":
    asyncio.run(main())
