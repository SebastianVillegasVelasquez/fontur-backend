class RagException(Exception):
    """Base class for RAG components"""


class RetrievalError(RagException):
    """Error during retrieval (ej. DB, index, embedding_model)"""


class NoRelevantContextError(RagException):
    """Retriever not found any relevant context"""


class GenerationError(RagException):
    """The LLM model fails at generating a response to the user query"""


class UnknownChunkingStrategyError(RagException):
    """Requested chunking strategy name is not in the 'strategies' mapping"""


class IngestionException(Exception):
    """Base class for ingestion components"""


class DirectoryNotExists(IngestionException):
    """Directory does not exist during the loop"""


class UnreadableDocumentError(IngestionException):
    """The file is corrupt or is not what its extension says"""


class DocumentWithoutTextError(IngestionException):
    """The file has no text, for example a scanned PDF"""


class IngestionAlreadyRunningError(IngestionException):
    """Another ingestion run currently holds the ingestion lock"""
