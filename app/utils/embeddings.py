from sentence_transformers import SentenceTransformer
from typing import List
from app.core.logger import get_logger
from app.core.exceptions import EmbeddingGenerationError

logger = get_logger(__name__)


class EmbeddingService:
    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query.
        """
        try:
            logger.info("Generating embedding for query")
            embedding = self._model.encode(text, normalize_embeddings=True)
            return embedding.tolist()
        except Exception as e:
            logger.exception("Embedding generation failed")
            raise EmbeddingGenerationError(str(e)) from e

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        """
        try:
            logger.info("Generating embeddings for %d chunks", len(documents))
            embeddings = self._model.encode(documents, normalize_embeddings=True)
            return embeddings.tolist()
        except Exception as e:
            logger.exception("Embedding generation failed")
            raise EmbeddingGenerationError(str(e)) from e


class SparseEmbeddingService:
    def __init__(
        self, model_name: str = "pinecone-sparse-english-v0"
    ) -> None:
        self.model_name = model_name

    def embed_query(self, text: str) -> dict:
        """
        Generate sparse embedding for a query using Pinecone's hosted inference API.
        """
        try:
            logger.info("Generating sparse embedding for query")
            from app.database.pinecone import pc
            res = pc.inference.embed(
                model=self.model_name,
                inputs=[text],
                parameters={"input_type": "query"}
            )
            return {
                "indices": res[0].sparse_indices,
                "values": res[0].sparse_values
            }
        except Exception as e:
            logger.exception("Sparse embedding query generation failed")
            raise EmbeddingGenerationError(str(e)) from e

    def embed_documents(self, documents: List[str]) -> List[dict]:
        """
        Generate sparse embeddings for multiple documents in batches using Pinecone's hosted inference API.
        """
        try:
            logger.info("Generating sparse embeddings for %d documents", len(documents))
            from app.database.pinecone import pc
            
            # Batch calls to pinecone inference (e.g. batch size of 96)
            batch_size = 96
            sparse_vectors = []
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                res = pc.inference.embed(
                    model=self.model_name,
                    inputs=batch_docs,
                    parameters={"input_type": "passage"}
                )
                for item in res:
                    sparse_vectors.append({
                        "indices": item.sparse_indices,
                        "values": item.sparse_values
                    })
            return sparse_vectors
        except Exception as e:
            logger.exception("Sparse embedding documents generation failed")
            raise EmbeddingGenerationError(str(e)) from e


