from sentence_transformers import SentenceTransformer
from typing import List
from langchain_core.embeddings import Embeddings
from app.core.logger import get_logger
from app.core.exceptions import EmbeddingGenerationError

logger = get_logger(__name__)


class EmbeddingService(Embeddings):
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
