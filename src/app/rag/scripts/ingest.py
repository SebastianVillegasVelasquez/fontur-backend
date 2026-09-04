import argparse

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TransformComponent

from app.core.config import ProjectConfig


def run_ingestion(transformation: TransformComponent) -> None:
    """
    Runs the ingestion pipeline.

    This functions it's called manually whenever the data needs to be refreshed.

    :param transformation: TransformComponent to be applied to the data.
    :return: None
    """
    from llama_index.core import SimpleDirectoryReader
    from app.rag.service import build_vector_store

    documents = SimpleDirectoryReader("data/").load_data()
    vector_store = build_vector_store()
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store)  # This injects the PGvector instead of JSON default behavior
    print(f"Ejecutando ingestion usando la estrategia: {transformations}" )
    VectorStoreIndex.from_documents(documents,
                                    storage_context=storage_context,
                                    embed_model=ProjectConfig.EMBEDDING_MODEL,
                                    transformations=[transformation],
                                    show_progress=True)


def build_transformations(args: argparse.Namespace) -> TransformComponent:
    """
    Create a transformation based on the chunking strategy.

    :param args: Argparse.Namespace containing the chunking strategy.
    :return: TransformComponent
    """

    from llama_index.core.node_parser import SentenceSplitter

    transformation = {
        "sentence": SentenceSplitter()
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
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    transformations = build_transformations(args)
    run_ingestion(transformations)
