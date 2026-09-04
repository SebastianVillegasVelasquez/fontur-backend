import os

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings as LlamaIndexSettings
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from app.core.config import ProjectConfig


async def ingest_data():
    """
    Ingest data into the vector store.

    Performs data loading, transformation, and indexing.

    :return:
    """
    pass


LlamaIndexSettings.llm_model = Groq(model=ProjectConfig.LLM_MODEL,
                                    api_key=ProjectConfig.LLM_KEY,
                                    context_window=ProjectConfig.LLM_CONTEXT_WINDOW,
                                    request_timeout=ProjectConfig.LLM_REQUEST_TIMEOUT)

LlamaIndexSettings.embedding_model = HuggingFaceEmbedding(model_name=ProjectConfig.EMBEDDING_MODEL)
LlamaIndexSettings.text_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=25)

if not os.path.exists("./data/rag_index"):
    documents = SimpleDirectoryReader("./data").load_data()

    vector_index = VectorStoreIndex.from_documents(documents,
                                                   embed_model=LlamaIndexSettings.embedding_model,
                                                   transformations=[LlamaIndexSettings.text_splitter],
                                                   show_progress=True)

    vector_index.storage_context.persist(persist_dir="./data/rag_index")

else:

    storage_context = StorageContext.from_defaults(persist_dir="./data/rag_index")

    vector_index = load_index_from_storage(storage_context=storage_context,
                                           embed_model=LlamaIndexSettings.embedding_model)

query_engine = vector_index.as_query_engine(llm=LlamaIndexSettings.llm_model)
print(query_engine.query("What is the document about?"))
