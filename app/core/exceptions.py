"""
Custom exception classes used throughout the RAG pipeline for
document ingestion, processing, embedding generation, and vector storage operations.
"""


class DocumentLoadingError(Exception):
    pass


class DocumentProcessingError(Exception):
    pass


class EmbeddingGenerationError(Exception):
    pass


class VectorStoreError(Exception):
    pass
