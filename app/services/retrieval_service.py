from typing import List, Any
from langchain_core.documents import Document

from app.utils.embeddings import EmbeddingService, SparseEmbeddingService
from app.repositories.pinecone_repository import PineconeRepository
from app.core.logger import get_logger

logger = get_logger(__name__)


class RetrievalService:
    def __init__(
        self,
        documents: List[Document] = None,
        top_k: int = 5,
        dense_weight: float = 0.7,
        encoder_path: str = None,
    ):
        self.embedding_service = EmbeddingService()
        self.sparse_embedding_service = SparseEmbeddingService()
        self.pinecone_repository = PineconeRepository()
        self.top_k = top_k
        self.dense_weight = dense_weight

    def retrieve(
        self, query: str, document_id: str, mode: str = "hybrid"
    ) -> List[Document]:
        """
        Retrieve relevant documents scoped to a specific document_id (Pinecone namespace).
        """
        if not document_id:
            raise ValueError(
                "document_id must be provided to isolate retrieval context"
            )

        mode = mode.lower()
        logger.info(
            "Performing retrieval for document '%s' with mode '%s' for query: '%s'",
            document_id,
            mode,
            query,
        )

        dense_vector = None
        sparse_vector = None

        # 1. Generate dense vector if needed
        if mode in ("dense", "hybrid"):
            logger.info("Generating query embedding")
            dense_vector = self.embedding_service.embed_query(query)
        elif mode == "sparse":
            # Pinecone requires a dense vector even for sparse-only queries on a dense index.
            # Generate a dummy zero vector of the correct dimension to satisfy the requirement
            # without affecting the ranking (since dot product score will be 0.0).
            dimension = 512
            try:
                dimension = len(self.embedding_service.embed_query("dimension_check"))
            except Exception:
                pass
            dense_vector = [0.0] * dimension

        # 2. Generate sparse vector if needed
        if mode in ("sparse", "hybrid"):
            logger.info("Generating query sparse vector")
            sparse_vector = self.sparse_embedding_service.embed_query(query)

        # 3. Scale vectors if hybrid (applying alpha parameter scaling)
        if mode == "hybrid" and dense_vector is not None and sparse_vector is not None:
            alpha = self.dense_weight
            dense_vector = [v * alpha for v in dense_vector]
            sparse_vector = {
                "indices": sparse_vector["indices"],
                "values": [v * (1.0 - alpha) for v in sparse_vector["values"]],
            }

        # 4. Query Pinecone namespace
        response = self.pinecone_repository.query_vectors(
            vector=dense_vector,
            sparse_vector=sparse_vector,
            top_k=self.top_k,
            namespace=document_id,
        )

        docs = []
        for match in response.get("matches", []):
            metadata = match.get("metadata", {})
            text = metadata.pop("text", "")
            docs.append(Document(page_content=text, metadata=metadata))
        return docs
