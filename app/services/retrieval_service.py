from typing import List
from langchain_core.documents import Document

from app.utils.embeddings import EmbeddingService
from app.repositories.local_repository import LocalRepository
from app.core.logger import get_logger

logger = get_logger(__name__)


class RetrievalService:
    def __init__(
        self,
        top_k: int = 5,
    ):
        self.embedding_service = EmbeddingService()
        self.local_repository = LocalRepository()
        self.top_k = top_k

    def retrieve(
        self, query: str, document_id: str
    ) -> List[Document]:
        """
        Retrieve relevant documents scoped to a specific document_id from the local FAISS index.
        """
        if not document_id:
            raise ValueError(
                "document_id must be provided to isolate retrieval context"
            )

        logger.info(
            "Performing dense vector retrieval for document '%s' for query: '%s'",
            document_id,
            query,
        )

        try:
            faiss_index = self.local_repository.load_faiss_index(
                document_id, self.embedding_service
            )
            logger.info("Querying local FAISS index for k=%d", self.top_k)
            dense_docs = faiss_index.similarity_search(query, k=self.top_k)
            return dense_docs
        except Exception as e:
            logger.error("FAISS retrieval failed: %s", e)
            raise

