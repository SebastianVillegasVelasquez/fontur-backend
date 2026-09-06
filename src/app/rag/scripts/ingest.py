import argparse
from typing import List

from llama_index.core import StorageContext, VectorStoreIndex, Document
from llama_index.core.schema import TransformComponent

from app.core.config import ProjectConfig
from app.core.utils import DATA_DIR


def run_ingestion(transformation: TransformComponent) -> None:
    """
    Runs the ingestion pipeline.

    This functions it's called manually whenever the data needs to be refreshed.

    :param transformation: TransformComponent to be applied to the data.
    :return: None
    """

    from app.rag.service import build_vector_store

    documents = read_and_transform_documents()
    vector_store = build_vector_store()
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store)  # This injects the PGvector instead of JSON default behavior
    VectorStoreIndex.from_documents(documents,
                                    storage_context=storage_context,
                                    embed_model=ProjectConfig.embedding_model,
                                    transformations=[transformation],
                                    show_progress=True)

def read_and_transform_documents() -> List[Document]:
    """
    Reads the documents folder and transform the text.

    :return: List of Document objects.
    """
    from llama_index.core import SimpleDirectoryReader
    documents = SimpleDirectoryReader(DATA_DIR).load_data()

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

    transformation = {
        "sentence": SentenceSplitter(chunk_size=args.chunk_size)
    }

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
        help="Chunk size for the chunking strategy. "
             "Default: 256.",
    )
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    transformations = build_transformations(args)
    run_ingestion(transformations)
